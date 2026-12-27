"""Build the paper's tables and figure from finished runs.

Usage: python analyze.py --index index.csv --runs runs --out results
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score

PLANES = {"ax": "Axial", "co": "Coronal", "sa": "Sagittal"}
TYPES = {0: "Glioma", 1: "Meningioma", 2: "Pituitary"}


def load(runs, task, where, aug):
    """Test results of all seeds for one configuration."""
    files = sorted(Path(runs).glob(f"{task}_{where}_{aug}_s*/test.csv"))
    if not files:
        raise SystemExit(f"Missing runs: {task}_{where}_{aug}_s*")
    return [pd.read_csv(f) for f in files]


def mean_dice(frames, plane):
    """Per-image Dice on one plane, averaged over seeds."""
    d = pd.concat(frames)
    d = d[(d.plane == plane) & d.dice.notna()]
    return d.groupby("id").agg(dice=("dice", "mean"), group=("group", "first"),
                               label=("label", "first"), area=("area", "first"))


def boot_ci(values, groups, n=5000, seed=0):
    """95% CI of the mean, resampling near-duplicate groups."""
    g = pd.DataFrame(dict(v=values, g=groups)).groupby("g").v.agg(["sum", "count"])
    s, c = g["sum"].to_numpy(), g["count"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(g), (n, len(g)))
    return np.percentile(s[idx].sum(1) / c[idx].sum(1), [2.5, 97.5])


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty_like(p)
    out[order] = np.minimum(adj, 1)
    return out


def table2(runs):
    rows = []
    for task, name in (("seg", "Segmentation only"), ("cls", "Classification only"),
                       ("joint", "Joint")):
        files = sorted(Path(runs).glob(f"{task}_all_basic_s*/summary.json"))
        if not files:
            raise SystemExit(f"Missing runs: {task}_all_basic_s*")
        s = pd.DataFrame([json.loads(f.read_text()) for f in files])
        row = {"model": name}
        for m in ("dice", "iou", "hd95", "macro_f1", "balanced_accuracy",
                  "no_tumour_false_positive_rate"):
            if m in s and s[m].notna().any():
                sd = s[m].std() if len(s) > 1 else 0.0
                row[m] = f"{s[m].mean():.4f} ± {sd:.4f}"
            else:
                row[m] = "-"
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="index.csv")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)

    table2(a.runs).to_csv(out / "table2_ablation.csv", index=False)

    t3, t4, pooled, sub = [], [], {}, []
    for plane, pname in PLANES.items():
        for aug in ("basic", "strong"):
            ref = load(a.runs, "joint", f"match-{plane}", aug)
            uns = load(a.runs, "joint", f"hold-{plane}", aug)
            r, u = mean_dice(ref, plane), mean_dice(uns, plane)
            diff = u.dice - r.dice.loc[u.index]
            lo, hi = boot_ci(diff.values, u.group.values)
            p = wilcoxon(diff).pvalue if (diff != 0).any() else 1.0
            t3.append(dict(plane=pname, augmentation=aug, n=len(diff),
                           reference=r.dice.mean(), unseen=u.dice.mean(),
                           difference=diff.mean(), ci_low=lo, ci_high=hi, p=p))
            pooled.setdefault(aug, []).append(pd.DataFrame(dict(d=diff, g=u.group)))

            def f1(frames):
                return np.mean([f1_score(x.label[x.plane == plane], x.pred[x.plane == plane],
                                         average="macro") for x in frames])

            t4.append(dict(plane=pname, augmentation=aug, reference=f1(ref), unseen=f1(uns)))
            u = u.assign(reference=r.dice.loc[u.index], plane=pname, augmentation=aug)
            sub.append(u)

    t3 = pd.DataFrame(t3)
    t3["p_holm"] = holm(t3.p)
    t3.to_csv(out / "table3_dice_unseen_plane.csv", index=False)
    t4 = pd.DataFrame(t4)
    t4.to_csv(out / "table4_macro_f1.csv", index=False)

    # Subgroups: tumour type and size on unseen planes.
    idx = pd.read_csv(a.index)
    areas = idx[(idx.split == "train") & (idx.area > 0)].area
    cuts = areas.quantile([1 / 3, 2 / 3]).to_numpy()
    s = pd.concat(sub)
    s["type"] = s.label.map(TYPES)
    s["size"] = np.array(["small", "medium", "large"])[np.searchsorted(cuts, s.area)]
    s.groupby(["augmentation", "plane", "type", "size"])[["reference", "dice"]] \
        .agg(["mean", "count"]).to_csv(out / "table5_subgroups.csv")

    # Headline numbers for the abstract.
    head = {}
    for aug, parts in pooled.items():
        d = pd.concat(parts)
        head[aug] = dict(mean_dice_change=float(d.d.mean()),
                         ci95=boot_ci(d.d.values, d.g.values).tolist(),
                         mean_macro_f1_change=float(
                             (t4.unseen - t4.reference)[t4.augmentation == aug].mean()))
    # Does strong augmentation shrink the gap? Paired by image.
    basic, strong = pd.concat(pooled["basic"]), pd.concat(pooled["strong"])
    delta = strong.d - basic.d.loc[strong.index]
    head["strong_minus_basic_gap"] = dict(mean=float(delta.mean()),
                                          ci95=boot_ci(delta.values, strong.g.values).tolist())
    (out / "headline.json").write_text(json.dumps(head, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    x = np.arange(3)
    for ax, aug in zip(axes, ("basic", "strong")):
        t = t3[t3.augmentation == aug]
        ax.bar(x - 0.2, t.reference, 0.4, label="Reference (all planes)", color="#4C72B0")
        ax.bar(x + 0.2, t.unseen, 0.4, label="Unseen plane", color="#DD8452")
        ax.set_xticks(x, t.plane)
        ax.set_title(f"{aug.capitalize()} augmentation")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("Mean Dice")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out / "fig1_plane_gap.png", dpi=300)

    print(t3.to_string(index=False))
    print(t4.to_string(index=False))
    print(json.dumps(head, indent=2))


if __name__ == "__main__":
    main()
