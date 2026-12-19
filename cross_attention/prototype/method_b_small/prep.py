import json
import os
import pickle
import re
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
FV = os.path.join(ROOT, "fairvlmed_finetune")
OUT = os.path.join(HERE, "data")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, os.path.join(ROOT, "harvard_reports"))
sys.path.insert(0, os.path.join(ROOT, "finding_heads"))
from run_pipeline import _vocab, clean_note, is_word

N = {"training": 300, "validation": 50}
SPLIT_DIR = {"training": "Training", "validation": "Validation"}

COMBINED = r"(?:assessment|impressions?)\s*(?:and|&|/)\s*plan|a\s*/\s*p|a\s*&\s*p"
SINGLE = r"assessment|impressions?|imp|diagnos[ie]s|dx"
HEAD = re.compile(rf"(?<!my )(?<!diagnostic )(?<!overall )\b(?P<h>{COMBINED})\b(?!\s+(?:of care|in detail))\s*[:\-#]?"
                  rf"|\b(?P<s>{SINGLE})\b\s*[:\-#]", re.I)
BANDS = ["small cup", "moderate cup", "large cup"]


def rare_filter(t):
    v = _vocab()["free"]
    n = 0

    def rep(m):
        nonlocal n
        w = m.group(0).lower()
        if is_word(w) or v[w] >= 3:
            return m.group(0)
        n += 1
        return ""
    t = re.sub(r"(?<![\w/])[a-z][a-z'\-]{2,}(?![\w/])", rep, t, flags=re.I)
    t = re.sub(r"\(\s*\)", " ", t)
    t = re.sub(r"[ \t]+([,.;:)])", r"\1", t)
    return re.sub(r"[ \t]{2,}", " ", t).strip(), n


def clean(t):
    t, st = clean_note(t)
    t, n = rare_filter(t)
    return t, dict(st, rare_words_removed=n)


def cd_line(head, iso, v):
    r = float(iso.predict(np.clip(head.predict(v[None]), 0, 1))[0])
    b = 0 if r < 0.5 else (1 if r <= 0.7 else 2)
    c = float(np.clip(round(r * 20) / 20, *[(0, 0.45), (0.5, 0.7), (0.75, 1)][b]))
    return f"{BANDS[b]}, vertical C/D about {c:.2f} (automated estimate)", r


def select():
    d = pd.read_csv(os.path.join(FV, "data", "hf", "ReadMe", "data_summary.csv"), usecols=["filename", "note", "use"])
    d = d[d.use.isin(["training", "validation"])].reset_index(drop=True)
    rng = np.random.default_rng(0)
    rows = []
    for split in ("training", "validation"):
        s = d[d.use == split]
        s = s[[bool(HEAD.search(str(n))) for n in s.note]]
        pick = sorted(rng.choice(s.filename.to_numpy(), N[split], replace=False))
        for fn in pick:
            note = str(s.set_index("filename").loc[fn, "note"])
            m = HEAD.search(note)
            a, sa = clean(note[:m.start()])
            b, sb = clean(note[m.start():])
            rows.append(dict(filename=fn, split=split, input=a, target=b,
                             clean_input=sa, clean_target=sb))
        print(f"{split}: {len(s)} notes with a heading, {N[split]} picked", flush=True)
    return rows


def main():
    rows = select()
    import torch
    from extract import model_and_tf
    from PIL import Image
    model, tf, dp = model_and_tf()
    hd = pickle.load(open(os.path.join(ROOT, "finding_heads", "data", "vcdr_head.pkl"), "rb"))
    probe = {s: np.load(os.path.join(FV, "outputs", f"probe_features_{s}.npz"), allow_pickle=True)
             for s in ("Training", "Validation")}
    probe = {s: dict(zip(f["filename"], f["vit_mean"])) for s, f in probe.items()}
    feats = {"training": [], "validation": []}
    diffs, t0 = [], time.time()
    for i, r in enumerate(rows, 1):
        sd = SPLIT_DIR[r["split"]]
        with np.load(os.path.join(FV, "data", sd, r["filename"])) as z:
            img = Image.fromarray(z["slo_fundus"], mode="L").convert("RGB")
        tiles = dp(img, image_size=448, use_thumbnail=True, max_num=6)
        pv = torch.stack([tf(t) for t in tiles]).to("mps")
        with torch.no_grad():
            h = model.vision_model(pixel_values=pv, output_hidden_states=False, return_dict=True).last_hidden_state
            p = h[:, 1:, :]
            vm = p.mean(1).mean(0).cpu().numpy()
            g = p.reshape(p.shape[0], 32, 32, -1).permute(0, 3, 1, 2)
            g = torch.nn.functional.avg_pool2d(g, 4).flatten(2).transpose(1, 2)
        torch.mps.empty_cache()
        if pv.shape[0] != 7:
            raise SystemExit(f"{r['filename']}: {pv.shape[0]} tiles, expected 7")
        feats[r["split"]].append(g.reshape(-1, g.shape[-1]).cpu().numpy().astype(np.float16))
        if r["filename"] in probe[sd]:
            diffs.append(float(np.abs(probe[sd][r["filename"]] - vm).max()))
        r["cd_line"], r["cd_recal"] = cd_line(hd["head"], hd["isotonic"], vm)
        if i % 25 == 0 or i == len(rows):
            print(f"{i}/{len(rows)} images ({(time.time() - t0) / i:.2f} s/image)", flush=True)
    for s in feats:
        np.savez(os.path.join(OUT, f"patch_feats_{s}.npz"), feats=np.stack(feats[s]),
                 filename=np.array([r["filename"] for r in rows if r["split"] == s]))
        with open(os.path.join(OUT, f"{s}.jsonl"), "w") as f:
            for r in rows:
                if r["split"] == s:
                    f.write(json.dumps(r) + "\n")
    print(f"vit_mean vs saved probe features: {len(diffs)} images compared, max |diff| "
          f"{max(diffs) if diffs else float('nan'):.2e}")
    tot = lambda k: sum(r["clean_input"][k] + r["clean_target"][k] for r in rows)
    print("cleaning totals:", {k: tot(k) for k in ("tokens_removed", "dr_names_removed", "bare_names_removed",
                                                    "rare_words_removed")})


if __name__ == "__main__":
    main()
