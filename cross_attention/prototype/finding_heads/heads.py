import json
import os

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
FV = os.path.join(HERE, "..", "fairvlmed_finetune")
TARGETS = ["vcdr", "area_ratio", "rim_sup", "rim_inf"]
FEATS = ["vit_mean", "conn_mean", "bright"]
ALPHAS = np.logspace(-2, 5, 15)
RNG = np.random.default_rng(0)


def load_fairseg(split):
    f = np.load(os.path.join(DATA, f"features_{split}.npz"))
    m = pd.read_csv(os.path.join(DATA, "measurements.csv")).set_index("filename")
    names = f["filename"]
    return {k: f[k] for k in FEATS}, m.loc[names, TARGETS].to_numpy(float), names


def fit_head(X, y):
    pipe = make_pipeline(StandardScaler(), Ridge())
    gs = GridSearchCV(pipe, {"ridge__alpha": ALPHAS}, cv=KFold(5, shuffle=True, random_state=0),
                      scoring="neg_mean_absolute_error").fit(X, y)
    return gs.best_estimator_, float(gs.best_params_["ridge__alpha"]), float(-gs.best_score_)


def boot_ci(fn, *arrs, n=2000):
    idx = [RNG.integers(0, len(arrs[0]), len(arrs[0])) for _ in range(n)]
    v = [fn(*(a[i] for a in arrs)) for i in idx]
    return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]


def mae(a, b):
    return float(np.mean(np.abs(a - b)))


def rho(a, b):
    return float(spearmanr(a, b).statistic)


def step4():
    Xtr, Ytr, _ = load_fairseg("training")
    Xte, Yte, _ = load_fairseg("test")
    print(f"STEP 4  FairSeg train {len(Ytr)}, test {len(Yte)}")
    res, heads = {}, {}
    for j, t in enumerate(TARGETS):
        ytr, yte = Ytr[:, j], Yte[:, j]
        r = {"test_sd": round(float(yte.std()), 4)}
        p = np.full_like(yte, ytr.mean())
        r["mean_baseline"] = {"mae": round(mae(p, yte), 4), "mae_ci": boot_ci(mae, p, yte)}
        for f in FEATS:
            model, alpha, cv_mae = fit_head(Xtr[f], ytr)
            p = np.clip(model.predict(Xte[f]), 0, 1)
            r[f] = {"alpha": alpha, "cv_mae": round(cv_mae, 4), "mae": round(mae(p, yte), 4),
                    "mae_ci": boot_ci(mae, p, yte), "spearman": round(rho(p, yte), 4),
                    "spearman_ci": boot_ci(rho, p, yte)}
            heads[(t, f)] = model
        res[t] = r
        print(f"\n  {t}  (test sd {r['test_sd']:.3f})")
        print(f"    {'training mean':14s} MAE {r['mean_baseline']['mae']:.4f} {r['mean_baseline']['mae_ci']}")
        for f in FEATS:
            q = r[f]
            print(f"    {f:14s} MAE {q['mae']:.4f} {q['mae_ci']}  Spearman {q['spearman']:.3f} {q['spearman_ci']}"
                  f"  (alpha {q['alpha']:.3g}, CV MAE {q['cv_mae']:.4f})")
    return res, heads


def fairvlmed(heads):
    va_t = pd.read_csv(os.path.join(FV, "outputs", "val_targets.csv")).set_index("filename")
    tr_t = pd.read_csv(os.path.join(FV, "outputs", "train_data_all.csv")).set_index("filename")
    out = {}
    for split, tgt in (("Validation", va_t), ("Training", tr_t)):
        f = np.load(os.path.join(FV, "outputs", f"probe_features_{split}.npz"), allow_pickle=True)
        names = f["filename"]
        pred = {t: np.clip(heads[(t, "vit_mean")].predict(f["vit_mean"]), 0, 1) for t in TARGETS}
        pred["vcdr_conn"] = np.clip(heads[("vcdr", "conn_mean")].predict(f["conn_mean"]), 0, 1)
        df = pd.DataFrame({"filename": names, "label": f["label"].astype(int), **pred}).set_index("filename")
        df["note_cd"] = tgt.reindex(df.index)["cd"]
        df["disc_text"] = tgt.reindex(df.index)["disc_text"]
        out[split] = df
    return out


def step5(fv, res4):
    print("\nSTEP 5  vcdr head on FairVLMed (features saved by probe.py)")
    res = {}
    va = fv["Validation"]
    res["pred_distribution_validation"] = {k: round(float(v), 4) for k, v in
                                           zip(["mean", "sd", "p5", "p50", "p95"],
                                               [va.vcdr.mean(), va.vcdr.std(), *np.percentile(va.vcdr, [5, 50, 95])])}
    print(f"  predicted vcdr on all 1000 Validation images: {res['pred_distribution_validation']}")
    for split in ("Validation", "Training"):
        d = fv[split].dropna(subset=["note_cd"])
        y = d.note_cd.to_numpy(float)
        r = {"n": int(len(d))}
        for col in ("vcdr", "vcdr_conn"):
            p = d[col].to_numpy()
            r[col] = {"spearman": round(rho(p, y), 4), "spearman_ci": boot_ci(rho, p, y),
                      "pearson": round(float(pearsonr(p, y).statistic), 4),
                      "mae": round(mae(p, y), 4), "mae_ci": boot_ci(mae, p, y),
                      "mean_pred_minus_note": round(float((p - y).mean()), 4)}
        r["mae_fairseg_train_mean"] = round(mae(np.full_like(y, fv["_fs_mean"]), y), 4)
        r["mae_note_mean_oracle"] = round(mae(np.full_like(y, y.mean()), y), 4)
        res[split] = r
        print(f"\n  {split}: images with a C/D in the note n={r['n']}  (note C/D mean {y.mean():.3f}, sd {y.std():.3f})")
        for col, lab in (("vcdr", "vit_mean head"), ("vcdr_conn", "conn_mean head")):
            q = r[col]
            print(f"    {lab:15s} Spearman {q['spearman']:.3f} {q['spearman_ci']}  Pearson {q['pearson']:.3f}  "
                  f"MAE {q['mae']:.3f} {q['mae_ci']}  bias (pred-note) {q['mean_pred_minus_note']:+.3f}")
        print(f"    reference MAE: constant FairSeg-train mean {r['mae_fairseg_train_mean']:.3f}; "
              f"constant mean of these notes (oracle) {r['mae_note_mean_oracle']:.3f}")
        if split == "Validation":
            for fn, row in d.iterrows():
                print(f"      {fn}  note {row.note_cd:.2f}  pred {row.vcdr:.2f}")
    res["check_glaucoma_auc_validation"] = round(float(roc_auc_score(va.label, va.vcdr)), 4)
    res["check_glaucoma_auc_validation_ci"] = boot_ci(lambda l, p: roc_auc_score(l, p) if 0 < l.sum() < len(l) else np.nan,
                                                      va.label.to_numpy(), va.vcdr.to_numpy())
    print(f"\n  check only: AUC of predicted vcdr for the glaucoma label, Validation n=1000: "
          f"{res['check_glaucoma_auc_validation']:.3f} {res['check_glaucoma_auc_validation_ci']}  "
          f"(mean pred: glaucoma {va[va.label == 1].vcdr.mean():.3f}, no glaucoma {va[va.label == 0].vcdr.mean():.3f})")
    return res


def step6(fv):
    va = fv["Validation"]
    notes = pd.read_csv(os.path.join(FV, "data", "hf", "ReadMe", "data_summary.csv"), usecols=["filename", "note", "use"])
    notes = notes[notes.use == "validation"].set_index("filename")
    cand = va[va.disc_text.notna()]
    pick = sorted(RNG.choice(cand.index.to_numpy(), 10, replace=False))
    lines = ["# Step 6: findings line from the heads vs the clinical note (FairVLMed Validation)\n"]
    print("\nSTEP 6  10 Validation images with optic-disc text in the note (seed 0)")
    for fn in pick:
        r = va.loc[fn]
        c = round(r.vcdr * 20) / 20
        line = f"vertical C/D about {c:.2f} (automated estimate)"
        note = str(notes.loc[fn, "note"]).strip()
        lines += [f"## {fn}", f"**Findings line:** {line}  ",
                  f"_secondary heads: superior rim {r.rim_sup:.2f}, inferior rim {r.rim_inf:.2f} of disc height; "
                  f"note C/D: {'—' if pd.isna(r.note_cd) else f'{r.note_cd:.2f}'}_\n",
                  f"**Disc text in note:** {r.disc_text}\n", f"**Full note:** {note}\n"]
        print(f"\n  {fn}\n    line: {line}\n    note disc text: {r.disc_text}")
    with open(os.path.join(DATA, "step6_examples.md"), "w") as f:
        f.write("\n".join(lines))
    return [str(x) for x in pick]


def main():
    res4, heads = step4()
    Ytr = load_fairseg("training")[1]
    fv = fairvlmed(heads)
    fv["_fs_mean"] = float(Ytr[:, 0].mean())
    res5 = step5(fv, res4)
    pick = step6(fv)
    json.dump({"step4": res4, "step5": res5, "step6_files": pick},
              open(os.path.join(DATA, "heads_results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
