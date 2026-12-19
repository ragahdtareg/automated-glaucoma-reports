import argparse
import base64
import csv
import io
import os
import re
import sys
import time

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
LETTERS = "ABCDE"
INSTRUCTION = "Answer with the option's letter from the given choices directly."
FIELDS = ["index", "category", "answer", "raw_reply", "pred", "correct", "max_num", "n_tiles", "seconds"]


def get_options(row):
    """Non-empty options of a row, as {letter: text}."""
    return {c: str(row[c]).strip() for c in LETTERS if str(row[c]).strip() != ""}


def build_prompt(row):
    opts = "\n".join(f"{c}. {t}" for c, t in get_options(row).items())
    return f"<image>\n{row['question']}\n{opts}\n{INSTRUCTION}"


def extract_letter(reply, options):
    text = reply.strip()
    m = re.match(r"^\(?([A-E])\)?(?:[\s.:,)]|$)", text)
    if m and m.group(1) in options:
        return m.group(1)
    m = re.search(r"answer(?:\s+is)?\s*:?\s*\(?([A-E])\)?(?:[\s.:,)]|$)", text, flags=re.I)
    if m and m.group(1).upper() in options:
        return m.group(1).upper()
    norm = text.lower().strip(" .\n\t\"'")
    exact = [c for c, t in options.items() if t.lower() == norm]
    if len(exact) == 1:
        return exact[0]
    inside = [c for c, t in options.items() if t.lower() in norm]
    if len(inside) == 1:
        return inside[0]
    return ""


def summarize(out_path, df):
    res = pd.read_csv(out_path, keep_default_na=False, dtype=str)
    res["correct"] = res["correct"].astype(int)
    n = len(res)
    print(f"\n===== {os.path.basename(out_path)}: {n}/{len(df)} rows =====")
    if n == 0:
        return
    print(f"overall accuracy: {res['correct'].sum()}/{n} = {100 * res['correct'].mean():.2f}%")
    print(f"unparsed replies: {(res['pred'] == '').sum()}")
    order = list(dict.fromkeys(df["category"]))
    per = res.groupby("category")["correct"].agg(["sum", "count"])
    print("per category:")
    for cat in order:
        if cat in per.index:
            s, c = per.loc[cat]
            print(f"  {cat:<48s} {s:>2d}/{c:<2d} = {100 * s / c:5.1f}%")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=os.path.join(HERE, "weights", "FundusExpert"))
    p.add_argument("--tsv", default=os.path.join(HERE, "data", "Fundus-MMBench", "Fundus_mm_bench_VAL.tsv"))
    p.add_argument("--out", default=os.path.join(HERE, "results_simple.csv"))
    p.add_argument("--max-num", type=int, default=12, help="maximum number of image tiles")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--limit", type=int, default=None, help="only evaluate the first N rows (for testing)")
    p.add_argument("--summary-only", action="store_true")
    args = p.parse_args()

    df = pd.read_csv(args.tsv, sep="\t", keep_default_na=False, dtype=str)
    if args.limit:
        df = df.iloc[: args.limit]

    if args.summary_only:
        summarize(args.out, df)
        return

    done = set()
    if os.path.exists(args.out):
        prev = pd.read_csv(args.out, keep_default_na=False, dtype=str)
        other = set(prev["max_num"]) - {str(args.max_num)}
        if other:
            sys.exit(f"{args.out} holds results for max_num={other}; use a different --out")
        done = set(prev["index"])
    todo = df[~df["index"].isin(done)]
    print(f"{len(done)} rows already done, {len(todo)} to go", flush=True)

    if len(todo):
        import torch
        from transformers import AutoModel, AutoTokenizer

        sys.path.insert(0, os.path.join(HERE, "FundusExpert", "src"))
        from quick_start import load_image

        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        dtype = getattr(torch, args.dtype)
        print(f"device={device} dtype={args.dtype} max_num={args.max_num}", flush=True)

        model = AutoModel.from_pretrained(
            args.model, torch_dtype=dtype, low_cpu_mem_usage=True, trust_remote_code=True
        ).eval().to(device)
        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, use_fast=False)
        gen = dict(max_new_tokens=args.max_new_tokens, do_sample=False)

        new_file = not os.path.exists(args.out)
        with open(args.out, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new_file:
                w.writeheader()
            t_start = time.time()
            for i, (_, row) in enumerate(todo.iterrows(), 1):
                t0 = time.time()
                image = io.BytesIO(base64.b64decode(row["image_path"]))
                pixel_values = load_image(image, max_num=args.max_num).to(dtype).to(device)
                with torch.no_grad():
                    reply = model.chat(tokenizer, pixel_values, build_prompt(row), gen)
                pred = extract_letter(reply, get_options(row))
                w.writerow({
                    "index": row["index"], "category": row["category"], "answer": row["answer"],
                    "raw_reply": reply, "pred": pred, "correct": int(pred == row["answer"]),
                    "max_num": args.max_num, "n_tiles": pixel_values.shape[0],
                    "seconds": f"{time.time() - t0:.1f}",
                })
                f.flush()
                os.fsync(f.fileno())
                if i % 20 == 0 or i == len(todo):
                    el = time.time() - t_start
                    print(f"{i}/{len(todo)}  {el / 60:.1f} min elapsed, "
                          f"~{el / i * (len(todo) - i) / 60:.0f} min left", flush=True)

    summarize(args.out, df)


if __name__ == "__main__":
    main()
