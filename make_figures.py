"""Make the image figures for the paper.

Usage: python make_figures.py --index index.csv --runs runs --out results

Writes
  fig_dataset.png   one test slice per plane and class, tumour outlined
  fig_examples.png  randomly chosen tumour slices per plane: ground truth,
                    all-planes reference, unseen-plane model (basic and strong)
Examples are drawn at random with a fixed seed, not picked by hand.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

from train import MultiTaskUNet, Slices, overlap

PLANES = {"ax": "Axial", "co": "Coronal", "sa": "Sagittal"}
CLASSES = ["Glioma", "Meningioma", "Pituitary", "No tumour"]
SIZE = 256


def raw(row):
    return np.array(Image.open(row.image).convert("L").resize((SIZE, SIZE), Image.BILINEAR))


def gt_mask(row):
    if isinstance(row["mask"], str) and row["mask"]:
        m = Image.open(row["mask"]).convert("L").resize((SIZE, SIZE), Image.NEAREST)
        return np.array(m) > 127
    return np.zeros((SIZE, SIZE), bool)


def outline(ax, mask, color):
    if mask.any():
        ax.contour(mask.astype(float), levels=[0.5], colors=[color], linewidths=1.2)


def load_model(path, device):
    model = MultiTaskUNet(pretrained=False).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    return model.eval()


@torch.no_grad()
def predict(model, ds, i, device):
    img = ds[i][0][None].to(device)
    seg, _ = model(img)
    return (torch.sigmoid(seg)[0, 0] > 0.5).cpu().numpy()


def dataset_figure(test, rng, out):
    fig, axes = plt.subplots(3, 4, figsize=(8, 6))
    for r, (p, pname) in enumerate(PLANES.items()):
        for c, cname in enumerate(CLASSES):
            ax = axes[r, c]
            pool = test[(test.plane == p) & (test.label == c)]
            ax.axis("off")
            if pool.empty:
                continue
            row = pool.iloc[int(rng.integers(len(pool)))]
            ax.imshow(raw(row), cmap="gray")
            outline(ax, gt_mask(row), "#2ca02c")
            if r == 0:
                ax.set_title(cname, fontsize=11)
            if c == 0:
                ax.text(-0.08, 0.5, pname, transform=ax.transAxes, rotation=90,
                        va="center", ha="right", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig_dataset.png", dpi=300)
    plt.close(fig)


def example_figure(test, runs, rng, out, device):
    cols = [("Reference", "joint_match-{p}_basic_s0"),
            ("Unseen plane, basic", "joint_hold-{p}_basic_s0"),
            ("Unseen plane, strong", "joint_hold-{p}_strong_s0")]
    rows = []
    for p in PLANES:
        pool = test[(test.plane == p) & (test.label != 3) & (test.has_mask > 0)]
        for k in rng.choice(len(pool), 2, replace=False):
            rows.append((p, pool.iloc[int(k)]))
    fig, axes = plt.subplots(len(rows), 4, figsize=(8, 2 * len(rows)))
    models = {}
    for r, (p, row) in enumerate(rows):
        ds = Slices(pd.DataFrame([row]), SIZE)
        image, gt = raw(row), gt_mask(row)
        axes[r, 0].imshow(image, cmap="gray")
        outline(axes[r, 0], gt, "#2ca02c")
        axes[r, 0].text(-0.08, 0.5, PLANES[p], transform=axes[r, 0].transAxes,
                        rotation=90, va="center", ha="right", fontsize=10)
        if r == 0:
            axes[r, 0].set_title("Ground truth", fontsize=10)
        for c, (title, pattern) in enumerate(cols, start=1):
            ax = axes[r, c]
            ax.imshow(image, cmap="gray")
            path = Path(runs) / pattern.format(p=p) / "best.pt"
            if path not in models:
                models[path] = load_model(path, device)
            pred = predict(models[path], ds, 0, device)
            outline(ax, gt, "#2ca02c")
            outline(ax, pred, "#d62728")
            ax.set_xlabel(f"Dice {overlap(pred, gt)[0]:.2f}", fontsize=9)
            if r == 0:
                ax.set_title(title, fontsize=10)
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "fig_examples.png", dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="index.csv")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = pd.read_csv(a.index)
    test = df[df.split == "test"]
    rng = np.random.default_rng(a.seed)
    dataset_figure(test, rng, out)
    example_figure(test, a.runs, rng, out, device)
    print("Wrote", out / "fig_dataset.png", "and", out / "fig_examples.png")


if __name__ == "__main__":
    main()
