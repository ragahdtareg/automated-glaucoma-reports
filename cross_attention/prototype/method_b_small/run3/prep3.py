import json
import os
import pickle
import shutil
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MB = os.path.join(HERE, "..")
sys.path.insert(0, MB)
import prep

OUT = os.path.join(HERE, "data")
os.makedirs(OUT, exist_ok=True)


def main():
    for f in ("validation.jsonl", "patch_feats_validation.npz"):
        shutil.copy(os.path.join(MB, "data", f), os.path.join(OUT, f))
    d = pd.read_csv(os.path.join(prep.FV, "data", "hf", "ReadMe", "data_summary.csv"), usecols=["filename", "note", "use"])
    d = d[d.use == "training"]
    d = d[[bool(prep.HEAD.search(str(n))) for n in d.note]].sort_values("filename")
    print(f"Training notes with a heading: {len(d)}", flush=True)
    old_rows = {json.loads(l)["filename"]: json.loads(l) for l in open(os.path.join(MB, "data", "training.jsonl"))}
    f_old = np.load(os.path.join(MB, "data", "patch_feats_training.npz"))
    old_feat = dict(zip(f_old["filename"], f_old["feats"]))

    import torch
    from extract import model_and_tf
    from PIL import Image
    model, tf, dp = model_and_tf()
    hd = pickle.load(open(os.path.join(prep.ROOT, "finding_heads", "data", "vcdr_head.pkl"), "rb"))
    rows, feats, t0, n_new = [], np.zeros((len(d), 448, 1024), np.float16), time.time(), 0
    for i, (fn, note) in enumerate(zip(d.filename, d.note.astype(str))):
        if fn in old_rows:
            r, feats[i] = old_rows[fn], old_feat[fn]
        else:
            m = prep.HEAD.search(note)
            a, sa = prep.clean(note[:m.start()])
            b, sb = prep.clean(note[m.start():])
            with np.load(os.path.join(prep.FV, "data", "Training", fn)) as z:
                img = Image.fromarray(z["slo_fundus"], mode="L").convert("RGB")
            tiles = dp(img, image_size=448, use_thumbnail=True, max_num=6)
            pv = torch.stack([tf(t) for t in tiles]).to("mps")
            if pv.shape[0] != 7:
                raise SystemExit(f"{fn}: {pv.shape[0]} tiles")
            with torch.no_grad():
                p = model.vision_model(pixel_values=pv, return_dict=True).last_hidden_state[:, 1:, :]
                vm = p.mean(1).mean(0).cpu().numpy()
                g = torch.nn.functional.avg_pool2d(p.reshape(7, 32, 32, -1).permute(0, 3, 1, 2), 4).flatten(2).transpose(1, 2)
            torch.mps.empty_cache()
            feats[i] = g.reshape(-1, g.shape[-1]).cpu().numpy().astype(np.float16)
            cl, rc = prep.cd_line(hd["head"], hd["isotonic"], vm)
            r = dict(filename=fn, split="training", input=a, target=b, clean_input=sa, clean_target=sb, cd_line=cl, cd_recal=rc)
            n_new += 1
            if n_new % 100 == 0:
                print(f"{n_new} new images ({(time.time() - t0) / n_new:.2f} s/image), row {i + 1}/{len(d)}", flush=True)
        rows.append(r)
    np.savez(os.path.join(OUT, "patch_feats_training.npz"), feats=feats, filename=np.array([r["filename"] for r in rows]))
    with open(os.path.join(OUT, "training.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tot = lambda k: sum(r["clean_input"][k] + r["clean_target"][k] for r in rows)
    print(f"done: {len(rows)} Training notes ({n_new} newly extracted, {len(rows) - n_new} reused); cleaning totals "
          f"{ {k: tot(k) for k in ('tokens_removed', 'dr_names_removed', 'bare_names_removed', 'rare_words_removed')} }")


if __name__ == "__main__":
    main()
