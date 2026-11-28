"""IgakuQA（医師国家試験 2018〜2022）でベースと LoRA の正答率を比べる。

画像なし・正答1つ・5択の問題だけを使い、「正解は」の直後に来る記号 a〜e の
対数尤度が最も高いものを予測とする（生成なしで速く、表記ゆれの影響を受けない）。

例:
  python eval_igakuqa.py --igakuqa_dir IgakuQA/data --adapter .../lora/adapter --out .../eval.json
"""
import argparse
import glob
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_BASE = "sbintuitions/sarashina2.2-0.5b-instruct-v0.1"
LETTERS = ["a", "b", "c", "d", "e"]


def load_questions(root, max_q):
    qs = []
    for f in sorted(glob.glob(os.path.join(root, "*", "*.jsonl"))):
        name = os.path.basename(f)
        if name.endswith("_metadata.jsonl") or name.endswith("_translate.jsonl"):
            continue
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("text_only") and len(r.get("answer", [])) == 1 and len(r.get("choices", [])) == 5:
                    qs.append(r)
    if max_q:
        qs = qs[:max_q]
    return qs


def make_prompt(tok, r):
    choices = "\n".join(f"{l}. {c}" for l, c in zip(LETTERS, r["choices"]))
    user = f"次の医師国家試験の問題に答えてください。正解の記号を1つ選んでください。\n\n{r['problem_text']}\n\n{choices}"
    prompt = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)
    return prompt + "正解: "


@torch.no_grad()
def accuracy(model, tok, qs, letter_ids, batch_size=8):
    correct = 0
    for i in range(0, len(qs), batch_size):
        batch = qs[i:i + batch_size]
        prompts = [make_prompt(tok, r) for r in batch]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        logits = model(**enc).logits[:, -1, :]  # 左詰めパディングなので最後が次トークン
        pred = logits[:, letter_ids].argmax(-1).tolist()
        for r, k in zip(batch, pred):
            correct += int(LETTERS[k] == r["answer"][0])
    return correct / len(qs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--igakuqa_dir", required=True)
    p.add_argument("--base_model", default=DEFAULT_BASE)
    p.add_argument("--adapter", default="")
    p.add_argument("--max_questions", type=int, default=0)
    p.add_argument("--out", default="")
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(args.base_model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    try:
        model = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=dtype)
    model = model.to("cuda" if torch.cuda.is_available() else "cpu").eval()

    # 各記号を1トークンで表せるか確認
    letter_ids = []
    for l in LETTERS:
        ids = tok(l, add_special_tokens=False)["input_ids"]
        letter_ids.append(ids[-1])
    qs = load_questions(args.igakuqa_dir, args.max_questions)
    print(f"[igakuqa] {len(qs)} questions (text only, single answer)")

    result = {"n_questions": len(qs), "chance": 0.2}
    result["base_acc"] = accuracy(model, tok, qs, letter_ids)
    print(f"[igakuqa] base acc = {result['base_acc']:.3f}")
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).eval()
        result["lora_acc"] = accuracy(model, tok, qs, letter_ids)
        print(f"[igakuqa] lora acc = {result['lora_acc']:.3f}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
