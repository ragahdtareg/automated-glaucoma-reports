import argparse
import base64
import io
import os
import sys
import time

import pandas as pd
import torch
from PIL import Image
from transformers import AutoModel, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "FundusExpert", "src"))
from quick_start import load_image

p = argparse.ArgumentParser()
p.add_argument("--model", default=os.path.join(HERE, "weights", "FundusExpert"))
p.add_argument("--tsv", default=os.path.join(HERE, "data", "Fundus-MMBench", "Fundus_mm_bench_VAL.tsv"))
p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
p.add_argument("--row", type=int, default=0)
args = p.parse_args()

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
dtype = getattr(torch, args.dtype)
print(f"device={device} dtype={args.dtype} torch={torch.__version__}")

df = pd.read_csv(args.tsv, sep="\t")
row = df.iloc[args.row]
png = os.path.join(HERE, f"sanity_row{args.row}.png")
Image.open(io.BytesIO(base64.b64decode(row["image_path"]))).save(png)
print(f"saved {png}; category={row['category']!r} answer={row['answer']}")

t0 = time.time()
model = AutoModel.from_pretrained(
    args.model, torch_dtype=dtype, low_cpu_mem_usage=True, trust_remote_code=True
).eval().to(device)
tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, use_fast=False)
print(f"model loaded in {time.time() - t0:.1f}s")

pixel_values = load_image(png, max_num=12).to(dtype).to(device)
print("tiles:", pixel_values.shape[0])

gen = dict(max_new_tokens=1024, do_sample=False)
prompt = "Please describe the fundus image in detail and give a preliminary diagnostic conclusion of the fundus image."
t0 = time.time()
with torch.no_grad():
    out = model.chat(tokenizer, pixel_values, "<image>\n" + prompt, gen)
print(f"\n--- description ({time.time() - t0:.1f}s) ---\n{out}")

opts = "\n".join(f"{c}. {row[c]}" for c in "ABCDE" if pd.notna(row[c]) and str(row[c]).strip())
q = f"<image>\n{row['question']}\n{opts}\nAnswer with the option's letter from the given choices directly."
t0 = time.time()
with torch.no_grad():
    out = model.chat(tokenizer, pixel_values, q, dict(max_new_tokens=64, do_sample=False))
dt = time.time() - t0
print(f"\n--- benchmark question ---\n{q}\n--- reply ({dt:.1f}s) ---\n{out}")
print(f"\nestimate for 620 questions at this speed: {620 * dt / 60:.0f} min")
if device == "mps":
    print(f"mps memory: {torch.mps.driver_allocated_memory() / 2**30:.1f} GB")
