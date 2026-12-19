import csv
import os
import sys
import time

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
DATA = os.path.join(HERE, "data")
W = os.path.join(ROOT, "weights", "FundusExpert-mini")
GAIN = 0.40
SIZE = (512, 664)


def preprocess(slo):
    img = Image.fromarray(slo, mode="L").resize(SIZE, Image.BILINEAR)
    a = np.clip(np.round(np.asarray(img, dtype=np.float32) * GAIN), 0, 255).astype(np.uint8)
    return a


def brightness(a):
    a = a.astype(np.float32)
    return np.array([a.mean(), a.std(), *np.percentile(a, [5, 50, 95])], dtype=np.float32)


def subset():
    with open(os.path.join(HERE, "subset.csv")) as f:
        return list(csv.DictReader(f))


def load(r):
    with np.load(os.path.join(DATA, "fairseg", r["path"])) as z:
        return z["slo_fundus"]


def check():
    fv_dir = os.path.join(ROOT, "fairvlmed_finetune", "data", "Validation")
    fv = sorted(f for f in os.listdir(fv_dir) if f.endswith(".npz"))
    rng = np.random.default_rng(1)
    fs = [r for r in subset() if r["split"] == "training"]
    a = [preprocess(load(fs[i])) for i in rng.choice(len(fs), 3, replace=False)]
    b = []
    for i in rng.choice(len(fv), 3, replace=False):
        with np.load(os.path.join(fv_dir, fv[i])) as z:
            b.append(z["slo_fundus"])
    gap = 20
    canvas = np.full((2 * 664 + 3 * gap, 3 * 512 + 4 * gap), 255, np.uint8)
    for i, row in enumerate((a, b)):
        for j, im in enumerate(row):
            y, x = gap + i * (664 + gap), gap + j * (512 + gap)
            canvas[y:y + 664, x:x + 512] = im
    Image.fromarray(canvas).save(os.path.join(DATA, "preproc_check.png"))
    print("top: preprocessed FairSeg, bottom: FairVLMed Validation (unchanged); same pixel scale")


def model_and_tf():
    import torch
    from transformers import AutoModel
    sys.path.insert(0, os.path.join(ROOT, "FundusExpert", "src"))
    from quick_start import build_transform, dynamic_preprocess
    model = AutoModel.from_pretrained(W, torch_dtype=torch.float32, low_cpu_mem_usage=True, trust_remote_code=True)
    return model.eval().to("mps"), build_transform(448), dynamic_preprocess


def features(model, tf, dynamic_preprocess, a):
    import torch
    img = Image.fromarray(a, mode="L").convert("RGB")
    tiles = dynamic_preprocess(img, image_size=448, use_thumbnail=True, max_num=6)
    pv = torch.stack([tf(t) for t in tiles]).to("mps")
    with torch.no_grad():
        h = model.vision_model(pixel_values=pv, output_hidden_states=False, return_dict=True).last_hidden_state
        patches = h[:, 1:, :]
        s = int(patches.shape[1] ** 0.5)
        x = model.pixel_shuffle(patches.reshape(patches.shape[0], s, s, -1), scale_factor=model.downsample_ratio)
        conn = model.mlp1(x.reshape(x.shape[0], -1, x.shape[-1]))
    out = patches.mean(1).mean(0).cpu().numpy(), conn.mean(1).mean(0).cpu().numpy(), pv.shape[0]
    torch.mps.empty_cache()
    return out


def run(limit=None):
    model, tf, dp = model_and_tf()
    rows_all = subset()
    if limit:
        t = []
        for r in rows_all[:limit]:
            t0 = time.time()
            _, _, nt = features(model, tf, dp, preprocess(load(r)))
            t.append(time.time() - t0)
        print(f"tiles per image {nt}; s/image (excluding first): mean {np.mean(t[1:]):.2f}, first {t[0]:.2f}; "
              f"projected 2,500 images: {np.mean(t[1:]) * 2500 / 60:.0f} min")
        return
    for split in ("training", "test"):
        path = os.path.join(DATA, f"features_{split}.npz")
        have = dict(np.load(path)) if os.path.exists(path) else {}
        keys = ("filename", "vit_mean", "conn_mean", "bright")
        rows = {k: list(have.get(k, [])) for k in keys}
        done = set(rows["filename"])
        todo = [r for r in rows_all if r["split"] == split and r["filename"] not in done]
        t0 = time.time()
        for n, r in enumerate(todo, 1):
            a = preprocess(load(r))
            v, c, _ = features(model, tf, dp, a)
            rows["filename"].append(r["filename"]); rows["vit_mean"].append(v)
            rows["conn_mean"].append(c); rows["bright"].append(brightness(a))
            if n % 100 == 0 or n == len(todo):
                np.savez(path, **{k: np.array(v) for k, v in rows.items()})
                print(f"{split}: {len(rows['filename'])} done ({(time.time() - t0) / n:.2f} s/image)", flush=True)
        print(f"{split}: complete, {len(rows['filename'])} images", flush=True)


if __name__ == "__main__":
    {"check": check, "time": lambda: run(10), "run": run}[sys.argv[1]]()
