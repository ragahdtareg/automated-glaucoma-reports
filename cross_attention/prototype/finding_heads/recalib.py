import json
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

import heads

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
BANDS = ["small cup", "moderate cup", "large cup"]
RNG = np.random.default_rng(0)


def band(x):
    return np.where(x < 0.5, 0, np.where(x <= 0.7, 1, 2))


def metrics(p, y):
    r = {"n": int(len(y)), "mae": round(heads.mae(p, y), 4), "spearman": round(heads.rho(p, y), 4),
         "bias": round(float((p - y).mean()), 4)}
    r["mae_ci"] = heads.boot_ci(heads.mae, p, y)
    r["spearman_ci"] = heads.boot_ci(lambda a, b: heads.rho(a, b) if np.ptp(a) > 0 and np.ptp(b) > 0 else np.nan, p, y)
    return r


def main():
    Xtr, Ytr, _ = heads.load_fairseg("training")
    model, alpha, _ = heads.fit_head(Xtr["vit_mean"], Ytr[:, 0])
    pred = {}
    for split, tfile in (("Training", "train_data_all.csv"), ("Validation", "val_targets.csv")):
        f = np.load(os.path.join(heads.FV, "outputs", f"probe_features_{split}.npz"), allow_pickle=True)
        t = pd.read_csv(os.path.join(heads.FV, "outputs", tfile)).set_index("filename")
        d = pd.DataFrame({"filename": f["filename"], "head": np.clip(model.predict(f["vit_mean"]), 0, 1)})
        d = d.set_index("filename")
        d["note_cd"] = t.reindex(d.index)["cd"]
        d["disc_text"] = t.reindex(d.index)["disc_text"]
        pred[split] = d
    tr = pred["Training"].dropna(subset=["note_cd"])
    va_all = pred["Validation"]
    va = va_all.dropna(subset=["note_cd"]).copy()
    print(f"head alpha {alpha:g}; isotonic fit on Training notes n={len(tr)}, evaluated on Validation notes n={len(va)}")

    iso = IsotonicRegression(increasing=True, out_of_bounds="clip", y_min=0, y_max=1).fit(tr["head"], tr["note_cd"])
    va["recal"] = iso.predict(va["head"])
    va_all["recal"] = iso.predict(va_all["head"])
    with open(os.path.join(DATA, "vcdr_head.pkl"), "wb") as fh:
        pickle.dump({"head": model, "isotonic": iso, "alpha": alpha, "feature": "vit_mean",
                     "check": {k: float(v) for k, v in va["head"].items()}}, fh)
    knots = sorted(set(zip(np.round(iso.X_thresholds_, 3), np.round(iso.y_thresholds_, 3))))
    print(f"isotonic output levels: {sorted(set(np.round(iso.y_thresholds_, 3)))}")

    res = {"head_alpha": alpha, "n_train_notes": int(len(tr)), "isotonic_knots": [list(map(float, k)) for k in knots],
           "validation": {}}
    print("\nValidation notes        n   MAE [95% CI]            Spearman [95% CI]        bias (pred-note)")
    for subset, d in (("all", va),):
        y = d["note_cd"].to_numpy(float)
        r = {"before": metrics(d["head"].to_numpy(), y), "after": metrics(d["recal"].to_numpy(), y)}
        res["validation"][subset] = r
        for k in ("before", "after"):
            q = r[k]
            print(f"  {subset:28s} {k:6s} n={q['n']}  MAE {q['mae']:.3f} {q['mae_ci']}  "
                  f"Spearman {q['spearman']:.3f} {q['spearman_ci']}  bias {q['bias']:+.3f}")

    yb, pb, hb = band(va["note_cd"].to_numpy(float)), band(va["recal"].to_numpy()), band(va["head"].to_numpy())
    common = int(np.bincount(band(tr["note_cd"].to_numpy(float)), minlength=3).argmax())
    conf = pd.crosstab(pd.Series([BANDS[i] for i in yb], name="note band"),
                       pd.Series([BANDS[i] for i in pb], name="predicted band (recalibrated)"))
    res["bands"] = {"agreement_recalibrated": f"{int((yb == pb).sum())}/{len(yb)}",
                    "agreement_head_before_recalibration": f"{int((yb == hb).sum())}/{len(yb)}",
                    "agreement_always_most_common_training_band": f"{int((yb == common).sum())}/{len(yb)} ({BANDS[common]})",
                    "note_band_counts_validation": {BANDS[i]: int((yb == i).sum()) for i in range(3)},
                    "note_band_counts_training": {BANDS[i]: int((band(tr['note_cd'].to_numpy(float)) == i).sum()) for i in range(3)},
                    "confusion": conf.to_dict()}
    print(f"\nband agreement on Validation notes: recalibrated {res['bands']['agreement_recalibrated']}; "
          f"head before recalibration {res['bands']['agreement_head_before_recalibration']}; "
          f"always '{BANDS[common]}' {res['bands']['agreement_always_most_common_training_band']}")
    print(conf)
    print("\nper image:  note  head  recal  note band -> predicted band")
    for fn, r in va.iterrows():
        print(f"  {fn}  {r.note_cd:.2f}  {r['head']:.2f}  {r.recal:.2f}  {BANDS[band(np.array([r.note_cd]))[0]]:13s} -> "
              f"{BANDS[band(np.array([r.recal]))[0]]}")
    res["validation_per_image"] = va[["note_cd", "head", "recal"]].round(4).reset_index().to_dict("records")
    res["recalibrated_distribution_all_1000_validation"] = {
        BANDS[i]: int((band(va_all["recal"].to_numpy()) == i).sum()) for i in range(3)}
    print("recalibrated bands over all 1000 Validation images:", res["recalibrated_distribution_all_1000_validation"])

    picks = json.load(open(os.path.join(DATA, "heads_results.json")))["step6_files"]
    notes = pd.read_csv(os.path.join(heads.FV, "data", "hf", "ReadMe", "data_summary.csv"),
                        usecols=["filename", "note", "use"])
    notes = notes[notes.use == "validation"].set_index("filename")
    rows, md = [], ["# Step 6 redone with recalibrated value and bands (FairVLMed Validation)\n"]
    for fn in picks:
        r = va_all.loc[fn]
        b = band(np.array([r.recal]))[0]
        v = float(np.clip(round(r.recal * 20) / 20, *[(0, 0.45), (0.5, 0.7), (0.75, 1)][b]))
        line = f"{BANDS[b]}, vertical C/D about {v:.2f} (automated estimate)"
        rows.append({"filename": fn, "head": round(float(r["head"]), 3), "recal": round(float(r.recal), 3), "line": line,
                     "disc_text": r.disc_text})
        md += [f"## {fn}", f"**Findings line:** {line}  ", f"_head {r['head']:.2f} -> recalibrated {r.recal:.2f}_\n",
               f"**Disc text in note:** {r.disc_text}\n", f"**Full note:** {str(notes.loc[fn, 'note']).strip()}\n"]
        print(f"  {fn}  head {r['head']:.2f} -> {r.recal:.2f}  | {line}  | note: {r.disc_text}")
    res["step6"] = rows
    open(os.path.join(DATA, "step6_bands.md"), "w").write("\n".join(md))
    json.dump(res, open(os.path.join(DATA, "recalib_results.json"), "w"), indent=1, default=str)
    plot(tr, va, iso)


def plot(tr, va, iso):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, orange, ink, ink2, grid = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
    for ax, col, title in ((axes[0], "head", "Before: head prediction"), (axes[1], "recal", "After: isotonic recalibration")):
        ax.plot([0, 1], [0, 1], color=ink2, lw=1, ls="--", zorder=1)
        for b in (0.5, 0.7):
            ax.axhline(b, color=grid, lw=1, zorder=0); ax.axvline(b, color=grid, lw=1, zorder=0)
        if col == "head":
            ax.scatter(tr["head"], tr["note_cd"], s=40, facecolor="none", edgecolor=orange, lw=1.5, zorder=2,
                       label=f"Training notes (fit), n={len(tr)}")
            xs = np.linspace(0, 1, 400)
            ax.plot(xs, iso.predict(xs), color=ink, lw=2, zorder=3, label="isotonic mapping")
        ax.scatter(va[col], va["note_cd"], s=64, color=blue, edgecolor="white", lw=2, zorder=4,
                   label=f"Validation notes (unseen), n={len(va)}")
        ax.set_xlim(0, 1); ax.set_ylim(-0.03, 1.03); ax.set_aspect("equal")
        ax.set_xlabel("predicted vertical C/D" if col == "head" else "recalibrated vertical C/D", color=ink)
        ax.set_title(title, color=ink, fontsize=11, loc="left")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(ink2)
        ax.tick_params(colors=ink2)
    axes[0].set_ylabel("C/D in the clinical note", color=ink)
    axes[0].legend(loc="upper left", fontsize=8, frameon=False)
    axes[1].legend(loc="upper left", fontsize=8, frameon=False)
    fig.text(0.5, -0.01, "dashed: perfect agreement; grey lines: band edges 0.5 and 0.7", ha="center", fontsize=8, color=ink2)
    fig.tight_layout()
    fig.savefig(os.path.join(DATA, "recalib_plot.png"), dpi=110, bbox_inches="tight")


if __name__ == "__main__":
    main()
