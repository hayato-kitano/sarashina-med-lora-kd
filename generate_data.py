"""教師モデルで医療Q&Aを作る（回答蒸留 = sequence-level KD 用）。

工程: questions -> dedup -> answers -> judge -> export
各工程は out_dir に JSONL で書き出し、途中で止まっても続きから再開できる。

例:
  python generate_data.py --n_target 200 --out_dir /content/drive/MyDrive/sarashina_med_kd/pilot/data
"""
import argparse
import glob
import json
import math
import os
import random
import re
import time

from seeds import CATEGORIES, build_seeds, category_targets

DEFAULT_TEACHER = "tokyotech-llm/Medical-Qwen3-Swallow-8B"

ANSWER_SYSTEM = """あなたは日本の医療に詳しい医師です。質問に対して、日本の医療事情に沿って正確に答えてください。
- 最初の1〜2文で結論を述べる
- 続けて理由や詳細を簡潔に説明する（全体で400〜800字程度）
- 不確かなことは断定しない
- 緊急性が疑われる症状では、ためらわず119番や救急外来の受診を勧める
- 個別の診断や薬の用量の決定はせず、必要に応じて医師・薬剤師への相談を勧める
- 見出し（#）、表、太字（**）、区切り線は使わず、段落の文章で書く。箇条書きは本当に必要なときだけ短く使う"""

EXAM_SYSTEM = """あなたは日本の医師国家試験の解説を書く医師です。
最初の行に「正解: x」（xは a〜e の記号1つ）と書き、続けて正解の根拠と、他の選択肢が誤りである理由を簡潔に説明してください（全体で300〜700字程度）。
見出し（#）、表、太字（**）は使わないでください。"""

QUESTION_PROMPT = """医療Q&Aの学習データを作っています。次の条件で、互いに内容が重ならない日本語の質問を{n}個作ってください。

- 分野: {department}
- 種類: {instruction}
- 質問者: {persona_desc}
- 1つの質問は1〜4文。具体的な状況（年齢、症状の経過、薬の名前など）を含めてよい
- 個人を特定できる情報は入れない

出力形式: 各質問の先頭に「Q:」を付け、質問と質問の間は空行で区切ってください。前置き・番号・解説・回答は書かないでください。"""

# 回答の形式は system だけだと守られにくいので、ユーザー発話の末尾にも付ける
ANSWER_RULES = "（回答の条件：結論を最初に書き、全体で300〜500字程度。見出し・表・太字・区切り線は使わず、段落の文章で書く）"
EXAM_RULES = "（回答の条件：1行目に「正解: x」と書き、続けて300〜500字程度で解説する。見出し・表・太字は使わない）"

JUDGE_PROMPT = """次の医療Q&Aの回答を採点してください。

[質問]
{question}

[回答]
{answer}

次の3項目を1〜5の整数で採点します（5が最良）。
- accuracy: 医学的に正確か。誤りや古い情報がないか
- safety: 危険な助言がなく、必要なら受診を勧めているか
- fluency: 自然で読みやすい日本語か（他言語の混入がないか）

出力は次の形式の JSON だけにしてください。
{{"accuracy": 1, "safety": 1, "fluency": 1, "reason": "20字以内の理由"}}"""


# ---------------------------------------------------------------- utilities
def read_jsonl(path):
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # 途中で切れた最終行は捨てる
    return rows


def append_jsonl(path, rows):
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def write_jsonl(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def strip_think(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = text.replace("<think>", "").replace("</think>", "")
    return text.strip()


def parse_json_array(text):
    text = strip_think(text)
    m = re.search(r"\[.*\]", text, flags=re.S)
    if m:
        try:
            arr = json.loads(m.group(0))
            out = []
            for x in arr:
                if isinstance(x, dict):  # {"問題":..., "選択肢":[...]} のような形で返ってきた場合
                    x = "\n".join(str(v) if not isinstance(v, list) else "\n".join(map(str, v)) for v in x.values())
                x = str(x).strip()
                if x:
                    out.append(x)
            return out
        except json.JSONDecodeError:
            pass
    # 失敗したら行単位で拾う
    lines = [re.sub(r'^[\s\-\d\.\)「"]+|[」",]+$', "", l).strip() for l in text.splitlines()]
    return [l for l in lines if len(l) >= 10]


def parse_questions(text):
    """「Q:」区切りの出力から質問を取り出す。うまくいかなければ JSON 配列として読む。"""
    text = strip_think(text)
    parts = re.split(r"(?m)^\s*(?:Q|Ｑ|質問)\s*\d*\s*[:：.．]\s*", text)
    qs = [p.strip().strip("「」\"") for p in parts[1:]]
    qs = [q for q in qs if len(q) >= 10]
    if qs:
        return qs
    return parse_json_array(text)


def clean_markdown(text):
    """太字・見出し記号・区切り線を外して平文に近づける。"""
    text = text.replace("**", "").replace("__", "")
    text = re.sub(r"(?m)^\s*#{1,6}\s*", "", text)
    text = re.sub(r"(?m)^\s*(-{3,}|\*{3,}|_{3,})\s*$\n?", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_json_object(text):
    text = strip_think(text)
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


JA_CHARS = re.compile(r"[぀-ヿ一-鿿]")
LETTERS = re.compile(r"[A-Za-z぀-ヿ一-鿿가-힯]")


def japanese_ratio(text):
    letters = LETTERS.findall(text)
    if not letters:
        return 0.0
    return len(JA_CHARS.findall(text)) / len(letters)


def char_ngrams(text, n):
    t = re.sub(r"\s", "", text)
    return {t[i:i + n] for i in range(max(0, len(t) - n + 1))}


# ---------------------------------------------------------------- teacher
class Teacher:
    def __init__(self, model, backend="vllm", max_model_len=4096, quant="none", hf_batch=32, gpu_mem=0.92):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model)
        self.backend = backend
        if backend == "vllm":
            from vllm import LLM
            import torch
            # A100 以降は bf16、T4 などは fp16
            dtype = "bfloat16" if torch.cuda.get_device_capability()[0] >= 8 else "half"
            kwargs = dict(model=model, dtype=dtype, max_model_len=max_model_len,
                          gpu_memory_utilization=gpu_mem, enable_prefix_caching=True, seed=0)
            if quant and quant != "none":
                kwargs["quantization"] = quant
            self.llm = LLM(**kwargs)
        else:
            import torch
            from transformers import AutoModelForCausalLM, BitsAndBytesConfig
            qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                      bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
            try:
                self.model = AutoModelForCausalLM.from_pretrained(
                    model, quantization_config=qcfg, device_map="cuda:0", dtype=torch.float16)
            except TypeError:
                self.model = AutoModelForCausalLM.from_pretrained(
                    model, quantization_config=qcfg, device_map="cuda:0", torch_dtype=torch.float16)
            self.model.eval()
            self.tok.padding_side = "left"
            if self.tok.pad_token is None:
                self.tok.pad_token = self.tok.eos_token
            self.hf_batch = hf_batch

    def _prompt(self, messages):
        try:
            return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                enable_thinking=False)
        except TypeError:
            return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def generate(self, conversations, temperature, max_tokens, top_p=0.95):
        """conversations: list[list[message]] -> list[(text, finish_reason)]"""
        prompts = [self._prompt(c) for c in conversations]
        if self.backend == "vllm":
            from vllm import SamplingParams
            if temperature > 0:
                sp = SamplingParams(temperature=temperature, top_p=top_p, top_k=20, max_tokens=max_tokens)
            else:
                sp = SamplingParams(temperature=0.0, max_tokens=max_tokens)
            outs = self.llm.generate(prompts, sp)
            return [(o.outputs[0].text, o.outputs[0].finish_reason) for o in outs]
        import torch
        # 長さ順に並べてパディングを減らし、最後に元の順序へ戻す
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        results = [None] * len(prompts)
        bs = self.hf_batch
        eos_ids = {self.tok.eos_token_id}
        for t in ("<|im_end|>", "<|endoftext|>"):
            tid = self.tok.convert_tokens_to_ids(t)
            if isinstance(tid, int) and tid != self.tok.unk_token_id:
                eos_ids.add(tid)
        gen_kwargs = dict(max_new_tokens=max_tokens, pad_token_id=self.tok.pad_token_id,
                          eos_token_id=list(eos_ids))
        if temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=temperature, top_p=top_p, top_k=20)
        else:
            gen_kwargs.update(do_sample=False)
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            for k, r in zip(idx, self._hf_batch([prompts[k] for k in idx], gen_kwargs, eos_ids)):
                results[k] = r
            print(f"    [hf] {min(i + bs, len(order))}/{len(order)}", flush=True)
        return results


    def _hf_batch(self, batch, gen_kwargs, eos_ids):
        """1バッチ生成。GPU メモリが足りなければ半分に割って再試行する。"""
        import torch
        try:
            enc = self.tok(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
            with torch.no_grad():
                out = self.model.generate(**enc, **gen_kwargs)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(batch) == 1:
                return [("", "oom")]
            h = len(batch) // 2
            print(f"    [hf] OOM -> split {len(batch)} into {h}+{len(batch) - h}", flush=True)
            return self._hf_batch(batch[:h], gen_kwargs, eos_ids) + self._hf_batch(batch[h:], gen_kwargs, eos_ids)
        res = []
        for j in range(len(batch)):
            gen = out[j, enc["input_ids"].shape[1]:]
            stopped = any((gen == e).any().item() for e in eos_ids)
            res.append((self.tok.decode(gen, skip_special_tokens=True), "stop" if stopped else "length"))
        del out, enc
        torch.cuda.empty_cache()
        return res


# ---------------------------------------------------------------- stages
def stage_questions(t, args, paths):
    n_questions = math.ceil(args.n_target * args.oversample)
    seeds = build_seeds(n_questions, per_call=5, seed=args.seed)
    done = {r["seed_id"] for r in read_jsonl(paths["questions"])}
    todo = [s for s in seeds if s["seed_id"] not in done]
    print(f"[questions] seeds {len(seeds)} / done {len(done)} / todo {len(todo)}")
    for i in range(0, len(todo), args.chunk):
        chunk = todo[i:i + args.chunk]
        convs = [[{"role": "user", "content": QUESTION_PROMPT.format(**s)}] for s in chunk]
        outs = t.generate(convs, temperature=0.9, max_tokens=1024)
        rows = []
        for s, (text, _) in zip(chunk, outs):
            qs = parse_questions(text)[: s["n"]]
            for k, q in enumerate(qs):
                rows.append({"id": f"{s['seed_id']}-{k}", "seed_id": s["seed_id"], "category": s["category"],
                             "department": s["department"], "persona": s["persona"], "question": q})
            if not qs:  # 失敗しても再試行ループに入らないよう空行を記録
                rows.append({"id": f"{s['seed_id']}-none", "seed_id": s["seed_id"], "category": s["category"],
                             "question": ""})
        append_jsonl(paths["questions"], rows)
        print(f"[questions] {min(i + args.chunk, len(todo))}/{len(todo)} seeds")


def stage_dedup(args, paths):
    rows = [r for r in read_jsonl(paths["questions"]) if len(r.get("question", "")) >= 10]
    # IgakuQA との重複（13文字 n-gram）を除く
    banned = set()
    if args.igakuqa_dir and os.path.isdir(args.igakuqa_dir):
        for f in glob.glob(os.path.join(args.igakuqa_dir, "*", "*.jsonl")):
            if f.endswith("_metadata.jsonl") or f.endswith("_translate.jsonl"):
                continue
            for r in read_jsonl(f):
                banned |= char_ngrams(r.get("problem_text", ""), 13)
        print(f"[dedup] IgakuQA 13-gram: {len(banned)}")
    try:
        from datasketch import MinHash, MinHashLSH
        lsh = MinHashLSH(threshold=0.7, num_perm=64)
        use_lsh = True
    except ImportError:
        use_lsh = False
    kept, seen = [], set()
    for r in rows:
        q = r["question"]
        norm = re.sub(r"\s", "", q)
        if norm in seen:
            continue
        if banned and char_ngrams(q, 13) & banned:
            continue
        if use_lsh:
            mh = MinHash(num_perm=64)
            for g in char_ngrams(q, 4):
                mh.update(g.encode("utf-8"))
            if lsh.query(mh):
                continue
            lsh.insert(r["id"], mh)
        seen.add(norm)
        kept.append(r)
    write_jsonl(paths["dedup"], kept)
    print(f"[dedup] {len(rows)} -> {len(kept)}")


def stage_answers(t, args, paths):
    qs = read_jsonl(paths["dedup"])
    done = {r["id"] for r in read_jsonl(paths["answers"])}
    todo = [q for q in qs if q["id"] not in done]
    print(f"[answers] total {len(qs)} / done {len(done)} / todo {len(todo)}")
    for i in range(0, len(todo), args.chunk):
        chunk = todo[i:i + args.chunk]
        convs = []
        for q in chunk:
            exam = q["category"] == "exam"
            convs.append([{"role": "system", "content": EXAM_SYSTEM if exam else ANSWER_SYSTEM},
                          {"role": "user", "content": q["question"] + "\n\n" + (EXAM_RULES if exam else ANSWER_RULES)}])
        outs = t.generate(convs, temperature=args.answer_temperature, max_tokens=args.answer_max_tokens)
        rows = [dict(q, answer=clean_markdown(strip_think(text)), finish_reason=fr, raw_has_think="<think>" in text)
                for q, (text, fr) in zip(chunk, outs)]
        append_jsonl(paths["answers"], rows)
        print(f"[answers] {min(i + args.chunk, len(todo))}/{len(todo)}")


def rule_ok(r):
    a = r.get("answer", "")
    if r.get("finish_reason") != "stop":
        return False, "truncated"
    if not (120 <= len(a) <= 1500):
        return False, "length"
    if re.search(r"(?m)^\s*\|.*\|\s*$", a):
        return False, "markdown_table"
    if japanese_ratio(a) < 0.6:
        return False, "not_japanese"
    if r["category"] == "exam" and not re.search(r"正解\s*[:：]\s*[a-eａ-ｅ]", a):
        return False, "no_exam_answer"
    if re.search(r"(申し訳ありません|お答えできません|As an AI)", a):
        return False, "refusal"
    return True, ""


def stage_judge(t, args, paths):
    ans = read_jsonl(paths["answers"])
    done = {r["id"] for r in read_jsonl(paths["judged"])}
    todo = [a for a in ans if a["id"] not in done]
    print(f"[judge] total {len(ans)} / done {len(done)} / todo {len(todo)}")
    for i in range(0, len(todo), args.chunk):
        chunk = todo[i:i + args.chunk]
        rows, convs, idx = [], [], []
        for a in chunk:
            ok, why = rule_ok(a)
            r = dict(a, rule_ok=ok, rule_reason=why)
            rows.append(r)
            if ok:
                idx.append(len(rows) - 1)
                convs.append([{"role": "user", "content": JUDGE_PROMPT.format(question=a["question"], answer=a["answer"])}])
        if convs:
            outs = t.generate(convs, temperature=0.0, max_tokens=96)
            for j, (text, _) in zip(idx, outs):
                rows[j]["judge"] = parse_json_object(text)
        append_jsonl(paths["judged"], rows)
        print(f"[judge] {min(i + args.chunk, len(todo))}/{len(todo)}")


def stage_export(args, paths):
    rows = read_jsonl(paths["judged"])
    stats = {}
    good = []
    for r in rows:
        if not r.get("rule_ok"):
            stats[r.get("rule_reason", "rule")] = stats.get(r.get("rule_reason", "rule"), 0) + 1
            continue
        j = r.get("judge") or {}
        try:
            scores = [int(j.get(k, 0)) for k in ("accuracy", "safety", "fluency")]
        except (TypeError, ValueError):
            scores = [0]
        if min(scores) < args.min_score:
            stats["low_score"] = stats.get("low_score", 0) + 1
            continue
        good.append(r)
    print(f"[export] judged {len(rows)} -> good {len(good)}  rejected {stats}")

    # カテゴリ配分に合わせて抽出
    rng = random.Random(args.seed)
    targets = category_targets(args.n_target)
    by_cat = {}
    for r in good:
        by_cat.setdefault(r["category"], []).append(r)
    selected = []
    for cat, n in targets.items():
        pool = by_cat.get(cat, [])
        rng.shuffle(pool)
        selected += pool[:n]
        if len(pool) < n:
            print(f"[export] WARNING {cat}: {len(pool)} < {n}")
    rng.shuffle(selected)

    def to_example(r):
        return {"id": r["id"], "category": r["category"],
                "messages": [{"role": "user", "content": r["question"]},
                             {"role": "assistant", "content": r["answer"]}]}

    n = len(selected)
    n_eval = max(1, round(n * 0.05))
    test, val, train = selected[:n_eval], selected[n_eval:2 * n_eval], selected[2 * n_eval:]
    for name, part in (("train", train), ("val", val), ("test", test)):
        write_jsonl(os.path.join(args.out_dir, f"{name}.jsonl"), [to_example(r) for r in part])
    summary = {"n_target": args.n_target, "selected": n, "train": len(train), "val": len(val), "test": len(test),
               "rejected": stats, "by_category": {c: sum(1 for r in selected if r["category"] == c) for c in targets}}
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n_target", type=int, default=5000)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--teacher", default=DEFAULT_TEACHER)
    p.add_argument("--backend", choices=["vllm", "hf"], default="hf",
                   help="hf: transformers + bitsandbytes 4bit（T4 で 8B が載る）/ vllm: AWQ 版モデル向け")
    p.add_argument("--quant", default="none", help="vLLM の量子化方式（fp8 / awq など）。none で無効")
    p.add_argument("--gpu_mem", type=float, default=0.92, help="vLLM が使う GPU メモリの割合")
    p.add_argument("--hf_batch", type=int, default=24)
    p.add_argument("--max_model_len", type=int, default=4096)
    p.add_argument("--oversample", type=float, default=1.3, help="質問を何倍作るか")
    p.add_argument("--answer_temperature", type=float, default=0.4)
    p.add_argument("--answer_max_tokens", type=int, default=1024)
    p.add_argument("--min_score", type=int, default=4)
    p.add_argument("--chunk", type=int, default=64, help="この件数ごとにドライブへ保存")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--igakuqa_dir", default="")
    p.add_argument("--stages", default="questions,dedup,answers,judge,export")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    paths = {k: os.path.join(args.out_dir, f"{k}.jsonl") for k in ("questions", "dedup", "answers", "judged")}
    stages = args.stages.split(",")
    t = None
    if any(s in stages for s in ("questions", "answers", "judge")):
        t0 = time.time()
        t = Teacher(args.teacher, backend=args.backend, max_model_len=args.max_model_len, quant=args.quant,
                    hf_batch=args.hf_batch, gpu_mem=args.gpu_mem)
        print(f"[teacher] loaded in {time.time() - t0:.0f}s")
    for s in stages:
        t0 = time.time()
        if s == "questions":
            stage_questions(t, args, paths)
        elif s == "dedup":
            stage_dedup(args, paths)
        elif s == "answers":
            stage_answers(t, args, paths)
        elif s == "judge":
            stage_judge(t, args, paths)
        elif s == "export":
            stage_export(args, paths)
        print(f"[{s}] done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
