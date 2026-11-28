"""sarashina2.2-0.5B に LoRA を付けて、教師の回答で学習する（回答蒸留）。

LoRA: rank 16 / alpha 32 / 全線形層（q,k,v,o,gate,up,down）
  -> 学習パラメータ 10,076,160 個、fp32 で保存して約 40MB

例:
  python train_lora.py --data_dir .../data --out_dir .../lora
"""
import argparse
import json
import math
import os
import time

import torch
from torch.utils.data import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments,
                          set_seed)
from peft import LoraConfig, get_peft_model

DEFAULT_BASE = "sbintuitions/sarashina2.2-0.5b-instruct-v0.1"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def build_prompt(tok, messages):
    """最後の assistant 発話の手前までをプロンプトにする（推論時と同じ形）。"""
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


class SFTDataset(Dataset):
    """プロンプト部分のラベルを -100 にして、回答部分だけで損失を取る。"""

    def __init__(self, rows, tok, max_len):
        self.items = []
        skipped = 0
        for r in rows:
            msgs = r["messages"]
            prompt = build_prompt(tok, msgs[:-1])
            answer = msgs[-1]["content"] + tok.eos_token
            p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
            a_ids = tok(answer, add_special_tokens=False)["input_ids"]
            ids = (p_ids + a_ids)[:max_len]
            labels = ([-100] * len(p_ids) + a_ids)[:max_len]
            if all(l == -100 for l in labels):
                skipped += 1
                continue
            self.items.append({"input_ids": ids, "labels": labels})
        if skipped:
            print(f"[data] skipped {skipped} examples (prompt too long)")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def make_collator(pad_id):
    def collate(batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), n), -100, dtype=torch.long)
        attn = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            L = len(b["input_ids"])
            ids[i, :L] = torch.tensor(b["input_ids"])
            labels[i, :L] = torch.tensor(b["labels"])
            attn[i, :L] = 1
        return {"input_ids": ids, "labels": labels, "attention_mask": attn}
    return collate


@torch.no_grad()
def generate(model, tok, question, max_new_tokens=400):
    prompt = build_prompt(tok, [{"role": "user", "content": question}])
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.05,
                         pad_token_id=tok.pad_token_id)
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def load_model(name, dtype):
    try:
        return AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--base_model", default=DEFAULT_BASE)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--max_len", type=int, default=2048)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n_samples", type=int, default=5, help="学習後に比較生成するテスト問題数")
    args = p.parse_args()
    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    # T4（compute capability 7.5）は bf16 を高速に扱えない -> fp32 重み + fp16 混合精度
    bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    fp16 = torch.cuda.is_available() and not bf16
    print(f"[env] gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'} bf16={bf16} fp16={fp16}")

    tok = AutoTokenizer.from_pretrained(args.base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = load_model(args.base_model, torch.bfloat16 if bf16 else torch.float32)
    if torch.cuda.is_available():
        model.to("cuda")
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.config.use_cache = False

    lcfg = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout, bias="none",
                      target_modules=TARGETS, task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    train = SFTDataset(read_jsonl(os.path.join(args.data_dir, "train.jsonl")), tok, args.max_len)
    val = SFTDataset(read_jsonl(os.path.join(args.data_dir, "val.jsonl")), tok, args.max_len)
    print(f"[data] train={len(train)} val={len(val)}")
    steps_per_epoch = math.ceil(len(train) / (args.batch_size * args.grad_accum))

    total_steps = math.ceil(steps_per_epoch * args.epochs)
    targ_kwargs = dict(
        output_dir=os.path.join(args.out_dir, "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, round(total_steps * 0.03)),
        weight_decay=0.0,
        logging_steps=max(1, steps_per_epoch // 10),
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        bf16=bf16,
        fp16=fp16,
        gradient_checkpointing=True,
        group_by_length=True,
        report_to="none",
        seed=args.seed,
        remove_unused_columns=False,
    )
    # transformers のバージョン差を吸収（存在しない引数は落とす）
    import inspect
    accepted = set(inspect.signature(TrainingArguments.__init__).parameters)
    if "eval_strategy" not in accepted and "evaluation_strategy" in accepted:
        targ_kwargs["evaluation_strategy"] = targ_kwargs.pop("eval_strategy")
    dropped = [k for k in targ_kwargs if k not in accepted]
    if dropped:
        print(f"[train] unsupported TrainingArguments ignored: {dropped}")
    targs = TrainingArguments(**{k: v for k, v in targ_kwargs.items() if k in accepted})
    trainer = Trainer(model=model, args=targs, train_dataset=train, eval_dataset=val,
                      data_collator=make_collator(tok.pad_token_id))

    # Drive に途中のチェックポイントがあれば再開
    ckpt_dir = targs.output_dir
    resume = None
    if os.path.isdir(ckpt_dir) and any(d.startswith("checkpoint-") for d in os.listdir(ckpt_dir)):
        resume = True
        print("[train] resuming from checkpoint")
    t0 = time.time()
    trainer.train(resume_from_checkpoint=resume)
    train_min = (time.time() - t0) / 60

    adapter_dir = os.path.join(args.out_dir, "adapter")
    model.save_pretrained(adapter_dir)
    tok.save_pretrained(adapter_dir)
    size_mb = sum(os.path.getsize(os.path.join(adapter_dir, f)) for f in os.listdir(adapter_dir)
                  if f.startswith("adapter_model")) / 1e6
    eval_metrics = trainer.evaluate()

    # ベースと LoRA の回答を比較
    model.config.use_cache = True
    model.eval()
    samples = []
    test_path = os.path.join(args.data_dir, "test.jsonl")
    if os.path.exists(test_path):
        for r in read_jsonl(test_path)[: args.n_samples]:
            q = r["messages"][0]["content"]
            with model.disable_adapter():
                base_ans = generate(model, tok, q)
            lora_ans = generate(model, tok, q)
            samples.append({"question": q, "teacher": r["messages"][1]["content"], "base": base_ans, "lora": lora_ans})
    with open(os.path.join(args.out_dir, "samples.json"), "w", encoding="utf-8") as f:
        json.dump(samples, f, ensure_ascii=False, indent=2)

    summary = {"base_model": args.base_model, "rank": args.rank, "alpha": args.alpha, "targets": TARGETS,
               "trainable_params": n_trainable, "adapter_size_mb": round(size_mb, 1),
               "train_examples": len(train), "val_examples": len(val), "epochs": args.epochs,
               "train_minutes": round(train_min, 1), "eval_loss": eval_metrics.get("eval_loss"),
               "log_history": trainer.state.log_history}
    with open(os.path.join(args.out_dir, "train_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "log_history"}, ensure_ascii=False, indent=2))
    for s in samples[:2]:
        print("\n=== Q:", s["question"][:200], "\n--- base:", s["base"][:300], "\n--- lora:", s["lora"][:300])


if __name__ == "__main__":
    main()
