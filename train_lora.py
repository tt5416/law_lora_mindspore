# =============================================
# LoRA 微调与推理脚本（MindSpore + MindNLP）
# 作用：训练 LoRA、保存 Adapter、可选合并为全量模型、推理流式输出
# 快速上手：
#  - 训练：`python train_lora.py --do_train --merge_and_save`
#  - 推理：`python train_lora.py --do_infer`
# 运行环境：Ascend/NPU；需安装 MindSpore、mindnlp.transformers、mindnlp.peft
# =============================================
import os
 # 必须在导入其他库之前禁用 Tokenizers 并行，防止死锁
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
import json
import math
import gc  # 引入垃圾回收模块
import mindspore as ms
from mindspore import context
from mindnlp.transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments, TrainerCallback, TextIteratorStreamer
from tqdm.auto import tqdm
from mindnlp.peft import LoraConfig, get_peft_model, TaskType, PeftModel
from threading import Thread

# 设置上下文
context.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend", device_id=0)

def build_prompt(tokenizer, instruction, user_input):
    """构造推理/训练时的提示词
    - 优先使用 `tokenizer.apply_chat_template` 以适配聊天模型格式
    - 无聊天模板时，退化为简单的指令-用户-助手三段式
    参数：
      tokenizer: 分词器对象
      instruction: 指令（必填）
      user_input: 额外输入（可选）
    """
    system = "你是严谨的中文法律助手。"
    if hasattr(tokenizer, "apply_chat_template"):
        content = instruction + ("\n" + user_input if user_input else "")
        messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
        return tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    prefix = "系统：你是严谨的中文法律助手。\n用户："
    if user_input:
        return f"{prefix}{instruction}\n{user_input}\n助手："
    return f"{prefix}{instruction}\n助手："

def load_raw_dataset(json_path):
    """加载 JSON 数据集
    - 优先使用 `datasets.load_dataset` 以支持大文件与切分
    - 失败时退回到原生 `json.load`
    返回：list[dict]，每条包含 instruction/input/output
    """
    try:
        from datasets import load_dataset
        ds = load_dataset("json", data_files=json_path, split="train")
        return [dict(x) for x in ds]
    except Exception:
        with open(json_path, "r", encoding="utf-8") as f:
            return json.load(f)

def tokenize_examples(examples, tokenizer, max_length):
    """将每条样本转为 token 序列并构造 label
    - 拼接：prompt + output + eos
    - 对 prompt 段落的 label 置为 -100 以忽略 loss
    - 支持按 `max_length` 截断
    返回：[{input_ids, labels}]
    """
    tokenized = []
    for ex in examples:
        inst = ex.get("instruction", "")
        inp = ex.get("input", "")
        out = ex.get("output", "")
        prompt = build_prompt(tokenizer, inst, inp)
        full_text = prompt + out + tokenizer.eos_token
        
        # 分词
        full_ids = tokenizer(full_text, max_length=max_length, truncation=True, padding=False)["input_ids"]
        prompt_ids = tokenizer(prompt, max_length=max_length, truncation=True, padding=False)["input_ids"]
        
        # 制作 Label Mask
        labels = full_ids.copy()
        # 将 prompt 部分的 label 设为 -100 (不计算 loss)
        prompt_len = len(prompt_ids)
        if prompt_len < len(labels):
            for i in range(prompt_len):
                labels[i] = -100
        else:
            # 异常情况保护：如果截断后全是 prompt
            for i in range(len(labels)):
                labels[i] = -100
                
        tokenized.append({"input_ids": full_ids, "labels": labels})
    return tokenized

def make_collate_fn(tokenizer):
    """构造动态 padding 的 `data_collator`
    - 以 batch 内最大长度对齐
    - `input_ids`/`attention_mask`/`labels` 均返回 MindSpore Tensor
    - 张量移动到 `npu:0`
    """
    pad_id = tokenizer.pad_token_id
    def collate_fn(batch):
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids = []
        labels = []
        attention_mask = []
        for x in batch:
            ids = x["input_ids"]
            lbs = x["labels"]
            pad_len = max_len - len(ids)
            input_ids.append(ids + [pad_id] * pad_len)
            attention_mask.append([1] * len(ids) + [0] * pad_len)
            labels.append(lbs + [-100] * pad_len)
        
        return {
            "input_ids": ms.Tensor(input_ids, dtype=ms.int64).to("npu:0"),
            "attention_mask": ms.Tensor(attention_mask, dtype=ms.int64).to("npu:0"),
            "labels": ms.Tensor(labels, dtype=ms.int64).to("npu:0"),
        }
    return collate_fn

class ListDataset:
    """最小化的数据集封装，适配 `Trainer`"""
    def __init__(self, data):
        self.data = data
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        return self.data[idx]

class TqdmProgress(TrainerCallback):
    """使用 tqdm 展示训练进度的回调"""
    def __init__(self):
        self.bar = None
    def on_train_begin(self, args, state, control, **kwargs):
        total = args.max_steps if getattr(args, "max_steps", 0) else None
        self.bar = tqdm(total=total, desc="Training")
    def on_step_end(self, args, state, control, **kwargs):
        if self.bar is not None:
            self.bar.update(1)
    def on_train_end(self, args, state, control, **kwargs):
        if self.bar is not None:
            self.bar.close()

def merge_weights(args):
    """独立的合并逻辑，防止显存溢出"""
    print(f"\n[Merge] Starting merge process...")
    print(f"[Merge] Loading base model from: {args.model_path}")
    
    # 重新加载纯净的底座模型
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_path, 
        ms_dtype=ms.float16,
        low_cpu_mem_usage=True
    )
    
    print(f"[Merge] Loading adapter from: {args.adapter_dir}")
    peft_model = PeftModel.from_pretrained(base_model, args.adapter_dir)
    
    print("[Merge] Merging weights (merge_and_unload)...")
    # 真正合并权重
    merged_model = peft_model.merge_and_unload()
    merged_model.set_train(False)
    
    print(f"[Merge] Saving full model to: {args.merged_dir}")
    merged_model.save_pretrained(args.merged_dir)
    
    # 同时保存 tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    tokenizer.save_pretrained(args.merged_dir)
    print("[Merge] Done successfully!")

def train(args):
    """主训练流程
    - 加载 tokenizer/底座模型并应用 LoRA
    - 构造数据与 `Trainer`
    - 断点续训与保存 Adapter
    - 可选：释放显存后进行权重合并并保存全量模型
    """
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
        
    base_model = AutoModelForCausalLM.from_pretrained(args.model_path, ms_dtype=ms.float16)
    
    peft_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=args.target_modules.split(","),
    )
    
    model = get_peft_model(base_model, peft_cfg)
    model = model.to("npu:0")
    try:
        model.print_trainable_parameters()
    except Exception:
        pass

    raw = load_raw_dataset(args.dataset_json)
    tok = tokenize_examples(raw, tokenizer, args.max_seq_length)
    collate_fn = make_collate_fn(tokenizer)
    
    steps = args.max_steps if args.max_steps > 0 else math.ceil(len(tok) * args.num_train_epochs / (args.per_device_train_batch_size * args.gradient_accumulation_steps))
    
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        fp16=False,
        save_total_limit=args.save_total_limit,
        max_steps=steps,
        disable_tqdm=False,
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ListDataset(tok),
        data_collator=collate_fn,
        tokenizer=tokenizer,
        callbacks=[TqdmProgress()],
    )
    
    resume_path = None
    if args.resume_from_checkpoint:
        resume_path = args.resume_from_checkpoint
    elif args.resume_auto:
        try:
            ckpts = [d for d in os.listdir(args.output_dir) if d.startswith("checkpoint-")]
            if ckpts:
                last = sorted(ckpts, key=lambda x: int(x.split("-")[-1]))[-1]
                resume_path = os.path.join(args.output_dir, last)
        except Exception:
            resume_path = None
    trainer.train(resume_from_checkpoint=resume_path)
    
    # 保存 Adapter
    print(f"Saving LoRA adapter to {args.adapter_dir}")
    model.save_pretrained(args.adapter_dir)
    
    # 如果需要合并，先进行显存清理
    if args.merge_and_save:
        print("Cleaning memory for merge step...")
        del model
        del base_model
        del trainer
        gc.collect() # 强制回收内存
        
        # 调用合并函数
        merge_weights(args)

def infer(args):
    """推理流程
    - 优先加载已合并的全量模型；否则加载底座+Adapter
    - 构造提示词与采样参数
    - 采用 `TextIteratorStreamer` 流式输出生成文本
    """
    use_merged = os.path.isdir(args.merged_dir) and bool(os.listdir(args.merged_dir)) if os.path.exists(args.merged_dir) else False
    if use_merged:
        print(f"Loading model for inference from: {args.merged_dir}")
        tokenizer = AutoTokenizer.from_pretrained(args.merged_dir)
        model = AutoModelForCausalLM.from_pretrained(args.merged_dir, ms_dtype=ms.float16)
    else:
        print(f"Loading model for inference from: {args.model_path} with adapter {args.adapter_dir}")
        tokenizer = AutoTokenizer.from_pretrained(args.model_path)
        base = AutoModelForCausalLM.from_pretrained(args.model_path, ms_dtype=ms.float16)
        model = PeftModel.from_pretrained(base, args.adapter_dir)
    model = model.to("npu:0")
    model.set_train(False)

    prompt = build_prompt(tokenizer, args.infer_instruction, args.infer_input)
    inputs = tokenizer(prompt, return_tensors="ms")
    inputs = {k: v.to("npu:0") for k, v in inputs.items()}

    print("-" * 20)
    print(f"Question: {args.infer_instruction}")
    print("Answer: ", end="", flush=True)

    # 生成配置
    generate_kwargs = dict(
        input_ids=inputs["input_ids"],
        max_new_tokens=args.max_new_tokens,
        do_sample=args.do_sample,
        top_p=args.top_p,
        top_k=getattr(args, "top_k", 50),
        temperature=args.temperature,
        repetition_penalty=args.repetition_penalty,
        no_repeat_ngram_size=args.no_repeat_ngram_size,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id
    )

    # 流式输出
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    generate_kwargs["streamer"] = streamer

    thread = Thread(target=model.generate, kwargs=generate_kwargs)
    thread.start()

    for new_text in streamer:
        print(new_text, end="", flush=True)
    print("\n" + "-" * 20)

def parse_args():
    """命令行参数定义
    - 路径/训练/LoRA/控制/推理参数分组
    - `no_stream`/`no_prewarm` 等参数为预留，当前未使用
    """
    p = argparse.ArgumentParser()
    # 路径参数
    p.add_argument("--model_path", type=str, default="/home/ma-user/work/pretrained/Qwen/Qwen2.5-7B-Instruct", help="底座模型路径")
    p.add_argument("--dataset_json", type=str, default="/home/ma-user/work/data/chinese_law_ft_dataset/chinese_law_ft_dataset_8k_seq.json")
    p.add_argument("--output_dir", type=str, default="./output_lora_checkpoints", help="训练过程Checkpoints")
    p.add_argument("--adapter_dir", type=str, default="./final_lora_output", help="LoRA权重保存路径")
    p.add_argument("--merged_dir", type=str, default="./merged_model", help="合并后全量模型保存路径")
    
    # 训练参数
    p.add_argument("--max_seq_length", type=int, default=2048)
    p.add_argument("--per_device_train_batch_size", type=int, default=2)
    p.add_argument("--gradient_accumulation_steps", type=int, default=4)
    p.add_argument("--num_train_epochs", type=float, default=3.0)
    p.add_argument("--learning_rate", type=float, default=2e-4)
    p.add_argument("--logging_steps", type=int, default=10)
    p.add_argument("--save_steps", type=int, default=500)
    p.add_argument("--save_total_limit", type=int, default=2)
    
    # LoRA 参数
    p.add_argument("--lora_r", type=int, default=32, help="LoRA秩，建议8, 16, 32")
    p.add_argument("--lora_alpha", type=int, default=64)
    p.add_argument("--lora_dropout", type=float, default=0.1)
    p.add_argument("--target_modules", type=str, default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    
    # 控制参数
    p.add_argument("--max_steps", type=int, default=0)
    p.add_argument("--merge_and_save", action="store_true", help="训练完是否合并权重")
    p.add_argument("--resume_from_checkpoint", type=str, default="")
    p.add_argument("--resume_auto", action="store_true")
    p.add_argument("--do_train", action="store_true")
    p.add_argument("--do_infer", action="store_true")
    
    # 推理参数
    p.add_argument("--infer_instruction", type=str, default="某人在交通事故中受到了腹壁穿透创伤，该如何鉴定他的人体损伤程度？")
    p.add_argument("--infer_input", type=str, default="")
    p.add_argument("--max_new_tokens", type=int, default=1024)
    p.add_argument("--do_sample", action="store_true")
    p.add_argument("--top_p", type=float, default=0.9)
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--repetition_penalty", type=float, default=1.1)
    p.add_argument("--no_repeat_ngram_size", type=int, default=0)
    p.add_argument("--no_stream", action="store_true")
    p.add_argument("--no_prewarm", action="store_true")
    p.add_argument("--warmup_tokens", type=int, default=1)
    
    return p.parse_args()

# 入口：根据命令行开关执行训练与推理
# - `--do_train`：执行训练并保存 Adapter（可选合并）
# - `--do_infer`：加载模型并进行流式推理
if __name__ == "__main__":
    args = parse_args()
    
    if args.do_train:
        os.makedirs(args.output_dir, exist_ok=True)
        os.makedirs(args.adapter_dir, exist_ok=True)
        if args.merge_and_save:
            os.makedirs(args.merged_dir, exist_ok=True)
        train(args)
        
    if args.do_infer:
        infer(args)
