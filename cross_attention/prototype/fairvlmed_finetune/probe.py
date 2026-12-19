import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
OUT = os.path.join(HERE, "outputs")
W = os.path.join(ROOT, "weights", "FundusExpert-mini")
FEATS = ["vit_mean", "vit_thumb", "vit_cls", "conn_mean"]


def image_lists():
    tr = pd.read_csv(os.path.join(OUT, "train_data_all.csv"))
    tr = tr[tr.disc_text.notna()][["filename", "label"]]
    va = pd.read_csv(os.path.join(OUT, "val_targets.csv"))[["filename", "label"]]
    return {"Training": tr.sort_values("filename").reset_index(drop=True),
            "Validation": va.sort_values("filename").reset_index(drop=True)}


def extract():
    import torch
    from PIL import Image
    from transformers import AutoModel
    sys.path.insert(0, os.path.join(ROOT, "FundusExpert", "src"))
    from quick_start import build_transform, dynamic_preprocess
    model = AutoModel.from_pretrained(W, torch_dtype=torch.float32, low_cpu_mem_usage=True, trust_remote_code=True)
    model = model.eval().to("mps")
    tf = build_transform(448)
    for split, df in image_lists().items():
        path = os.path.join(OUT, f"probe_features_{split}.npz")
        have = dict(np.load(path, allow_pickle=True)) if os.path.exists(path) else {}
        done = set(have.get("filename", []))
        rows = {k: list(have.get(k, [])) for k in ["filename", "label"] + FEATS}
        t0, n = time.time(), 0
        for r in df.itertuples():
            if r.filename in done:
                continue
            with np.load(os.path.join(HERE, "data", split, r.filename)) as z:
                img = Image.fromarray(z["slo_fundus"], mode="L").convert("RGB")
            tiles = dynamic_preprocess(img, image_size=448, use_thumbnail=True, max_num=6)
            pv = torch.stack([tf(t) for t in tiles]).to("mps")
            with torch.no_grad():
                h = model.vision_model(pixel_values=pv, output_hidden_states=False, return_dict=True).last_hidden_state
                patches = h[:, 1:, :]
                s = int(patches.shape[1] ** 0.5)
                x = model.pixel_shuffle(patches.reshape(patches.shape[0], s, s, -1), scale_factor=model.downsample_ratio)
                conn = model.mlp1(x.reshape(x.shape[0], -1, x.shape[-1]))
            rows["filename"].append(r.filename)
            rows["label"].append(int(r.label))
            rows["vit_mean"].append(patches.mean(1).mean(0).cpu().numpy())
            rows["vit_thumb"].append(patches[-1].mean(0).cpu().numpy())
            rows["vit_cls"].append(h[:, 0, :].mean(0).cpu().numpy())
            rows["conn_mean"].append(conn.mean(1).mean(0).cpu().numpy())
            n += 1
            if n % 100 == 0:
                np.savez(path, **{k: np.array(v) for k, v in rows.items()})
                print(f"{split}: {len(rows['filename'])}/{len(df)} ({(time.time() - t0) / n:.2f} s/image)", flush=True)
            torch.mps.empty_cache()
        np.savez(path, **{k: np.array(v) for k, v in rows.items()})
        print(f"{split}: done, {len(rows['filename'])} images, tiles per image {pv.shape[0]}", flush=True)


def fit():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    tr = np.load(os.path.join(OUT, "probe_features_Training.npz"), allow_pickle=True)
    va = np.load(os.path.join(OUT, "probe_features_Validation.npz"), allow_pickle=True)
    ytr, yva = tr["label"].astype(int), va["label"].astype(int)
    res = dict(n_train=int(len(ytr)), train_glaucoma=int(ytr.sum()), n_val=int(len(yva)), val_glaucoma=int(yva.sum()),
               primary="vit_mean", features={})
    rng = np.random.default_rng(0)
    boot = [rng.integers(0, len(yva), len(yva)) for _ in range(2000)]
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    for f in FEATS:
        Xtr, Xva = tr[f], va[f]
        cv_auc = {}
        for C in (0.001, 0.01, 0.1, 1, 10):
            pipe = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))
            cv_auc[C] = float(np.mean(cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="roc_auc")))
        C = max(cv_auc, key=cv_auc.get)
        pipe = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000)).fit(Xtr, ytr)
        p = pipe.predict_proba(Xva)[:, 1]
        auc = roc_auc_score(yva, p)
        bs = [roc_auc_score(yva[i], p[i]) for i in boot if 0 < yva[i].sum() < len(i)]
        acc = float(((p >= 0.5) == yva).mean())
        res["features"][f] = dict(dim=int(Xtr.shape[1]), cv_auc_by_C={str(k): round(v, 4) for k, v in cv_auc.items()},
                                  chosen_C=C, train_cv_auc=round(cv_auc[C], 4), val_auc=round(auc, 4),
                                  val_auc_95ci=[round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
                                  val_accuracy_at_0_5=round(acc, 4))
    json.dump(res, open(os.path.join(OUT, "probe_results.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    extract() if sys.argv[1] == "extract" else fit()
