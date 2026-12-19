import csv
import os
import sys

import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
ROOT = os.path.join(DATA, "fairseg")


def largest(mask):
    lab, n = ndimage.label(mask)
    if n <= 1:
        return mask, n
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    return lab == (1 + int(np.argmax(sizes))), n


def measure(m):
    disc, n_disc = largest(m != 0)
    cup, n_cup = largest((m == -2) & disc)
    out = {"n_disc_comp": n_disc, "n_cup_comp": n_cup}

    raw_cup = m == -2
    edge = raw_cup & ~ndimage.binary_erosion(raw_cup)
    touch_bg = ndimage.binary_dilation(m == 0) & edge
    out["cup_edge_touch_bg"] = float(touch_bg.sum() / max(edge.sum(), 1))

    dr = np.where(disc.any(1))[0]
    d_top, d_bot = dr[0], dr[-1]
    d_h = d_bot - d_top + 1
    out["disc_area"] = int(disc.sum())
    out["cup_area"] = int(cup.sum())
    out["disc_height"] = int(d_h)
    out["area_ratio"] = cup.sum() / disc.sum()
    if not cup.any():
        out.update(vcdr=0.0, rim_sup=0.5, rim_inf=0.5, no_cup=1)
        return out
    cr = np.where(cup.any(1))[0]
    out["vcdr"] = (cr[-1] - cr[0] + 1) / d_h
    cx = int(round(np.where(cup)[1].mean()))
    sup, inf = [], []
    for c in range(cx - 2, cx + 3):
        dcol, ccol = np.where(disc[:, c])[0], np.where(cup[:, c])[0]
        if len(dcol) and len(ccol):
            sup.append(ccol[0] - dcol[0])
            inf.append(dcol[-1] - ccol[-1])
    if sup:
        out["rim_sup"] = float(np.median(sup)) / d_h
        out["rim_inf"] = float(np.median(inf)) / d_h
    else:
        out["rim_sup"] = (cr[0] - d_top) / d_h
        out["rim_inf"] = (d_bot - cr[-1]) / d_h
    out["no_cup"] = 0
    return out


def overlays(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    for j, r in enumerate(rows):
        z = np.load(os.path.join(ROOT, r["path"]))
        img, m = z["slo_fundus"], z["disc_cup_mask"]
        rgb = np.stack([img] * 3, -1).astype(float) / 255
        ov = rgb.copy()
        ov[m == -1] = 0.5 * ov[m == -1] + 0.5 * np.array([0, 1, 0])
        ov[m == -2] = 0.5 * ov[m == -2] + 0.5 * np.array([1, 0, 1])
        ys, xs = np.where(m != 0)
        y0, y1 = max(ys.min() - 60, 0), ys.max() + 60
        x0, x1 = max(xs.min() - 60, 0), xs.max() + 60
        axes[0, j].imshow(ov)
        axes[0, j].set_title(f"{r['filename']}\nvCDR {r['vcdr']:.2f}  area {r['area_ratio']:.2f}", fontsize=10)
        axes[1, j].imshow(ov[y0:y1, x0:x1])
        axes[1, j].set_title(f"rim sup {r['rim_sup']:.2f}  inf {r['rim_inf']:.2f}", fontsize=10)
        for a in axes[:, j]:
            a.axis("off")
    fig.suptitle("Harvard-FairSeg: green = mask -1 (rim), magenta = mask -2 (cup); bottom row = disc crop")
    fig.tight_layout()
    fig.savefig(path, dpi=80)


def main():
    with open(os.path.join(HERE, "subset.csv")) as f:
        subset = list(csv.DictReader(f))
    rows, values = [], {}
    for i, s in enumerate(subset):
        p = os.path.join(ROOT, s["path"])
        if not os.path.exists(p):
            continue
        z = np.load(p)
        img, m = z["slo_fundus"], z["disc_cup_mask"]
        for v in np.unique(m).tolist():
            values[v] = values.get(v, 0) + 1
        r = {"filename": s["filename"], "split": s["split"], "path": s["path"],
             "img_h": img.shape[0], "img_w": img.shape[1], **measure(m)}
        rows.append(r)
        if (i + 1) % 500 == 0:
            print(f"{i + 1}/{len(subset)}", flush=True)
    print(f"measured {len(rows)} of {len(subset)} subset files")

    keys = list(rows[0].keys())
    with open(os.path.join(DATA, "measurements.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)

    print("mask values -> number of images containing them:", values)
    print("image sizes:", sorted({(r["img_h"], r["img_w"]) for r in rows}))
    touch = np.array([r["cup_edge_touch_bg"] for r in rows])
    print(f"cup edge touching background: median {np.median(touch):.4f}, 99th pct {np.percentile(touch, 99):.4f}, "
          f"images > 5%: {(touch > 0.05).sum()}")
    print("images with >1 disc component:", sum(r["n_disc_comp"] > 1 for r in rows),
          "| >1 cup component:", sum(r["n_cup_comp"] > 1 for r in rows),
          "| no cup:", sum(r["no_cup"] for r in rows))
    for split in ("training", "test"):
        sub = [r for r in rows if r["split"] == split]
        if not sub:
            continue
        print(f"\n{split} (n={len(sub)})        mean    sd     min    p25    median p75    max")
        for k in ("vcdr", "area_ratio", "rim_sup", "rim_inf"):
            a = np.array([r[k] for r in sub])
            q = np.percentile(a, [0, 25, 50, 75, 100])
            print(f"  {k:12s} {a.mean():6.3f} {a.std():6.3f} " + " ".join(f"{x:6.3f}" for x in q))
    tr = [r for r in rows if r["split"] == "training"]
    a = np.array([[r[k] for k in ("vcdr", "area_ratio", "rim_sup", "rim_inf")] for r in tr])
    print("\nSpearman between measurements (training):")
    from scipy.stats import spearmanr
    print(np.round(spearmanr(a).statistic, 2), "(order: vcdr, area_ratio, rim_sup, rim_inf)")

    rng = np.random.default_rng(0)
    pick = [tr[i] for i in sorted(rng.choice(len(tr), 5, replace=False))]
    overlays(pick, os.path.join(DATA, "overlays.png"))
    print("\noverlay images:", [r["filename"] for r in pick])


if __name__ == "__main__":
    sys.exit(main())
