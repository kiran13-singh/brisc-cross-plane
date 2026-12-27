"""Train and test one configuration.

Example (sagittal held out, strong augmentation):
  python train.py --index index.csv --holdout sa --aug strong --seed 0
Size-matched reference for the same held-out plane:
  python train.py --index index.csv --match sa --aug strong --seed 0
"""
import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms.functional as TF
from PIL import Image
from scipy.ndimage import binary_erosion, distance_transform_edt
from sklearn.metrics import balanced_accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class Slices(Dataset):
    def __init__(self, df, size, aug=None):
        self.df, self.size, self.aug = df.reset_index(drop=True), size, aug

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        s = self.size
        img = TF.to_tensor(Image.open(r.image).convert("L").resize((s, s), Image.BILINEAR))
        if isinstance(r["mask"], str) and r["mask"]:
            m = Image.open(r["mask"]).convert("L").resize((s, s), Image.NEAREST)
            mask = (TF.to_tensor(m) > 0.5).float()
        else:
            mask = torch.zeros(1, s, s)
        if self.aug:
            img, mask = self.augment(img, mask)
        img = TF.normalize(img.repeat(3, 1, 1), MEAN, STD)
        return img, mask, int(r.label), float(r.has_mask), i

    def augment(self, img, mask):
        if random.random() < 0.5:
            img, mask = TF.hflip(img), TF.hflip(mask)
        if self.aug == "strong":
            if random.random() < 0.5:
                img, mask = TF.vflip(img), TF.vflip(mask)
            shift = int(0.1 * self.size)
            params = dict(angle=random.uniform(-180, 180),
                          translate=[random.randint(-shift, shift),
                                     random.randint(-shift, shift)],
                          scale=random.uniform(0.75, 1.25), shear=[0.0, 0.0])
            img = TF.affine(img, interpolation=TF.InterpolationMode.BILINEAR, **params)
            mask = TF.affine(mask, interpolation=TF.InterpolationMode.NEAREST, **params)
            img = img.clamp(0, 1) ** random.uniform(0.7, 1.5)
        return img, mask


def up_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True))


class MultiTaskUNet(nn.Module):
    """ResNet-34 encoder, U-Net decoder, linear classification head."""

    def __init__(self, pretrained=True):
        super().__init__()
        weights = torchvision.models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        r = torchvision.models.resnet34(weights=weights)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)
        self.pool = r.maxpool
        self.e1, self.e2, self.e3, self.e4 = r.layer1, r.layer2, r.layer3, r.layer4
        self.d4 = up_block(512 + 256, 256)
        self.d3 = up_block(256 + 128, 128)
        self.d2 = up_block(128 + 64, 64)
        self.d1 = up_block(64 + 64, 32)
        self.seg = nn.Conv2d(32, 1, 1)
        self.cls = nn.Sequential(nn.Dropout(0.2), nn.Linear(512, 4))

    @staticmethod
    def up(x, skip, block):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return block(torch.cat([x, skip], 1))

    def forward(self, x):
        s0 = self.stem(x)
        s1 = self.e1(self.pool(s0))
        s2 = self.e2(s1)
        s3 = self.e3(s2)
        s4 = self.e4(s3)
        d = self.up(s4, s3, self.d4)
        d = self.up(d, s2, self.d3)
        d = self.up(d, s1, self.d2)
        d = self.up(d, s0, self.d1)
        seg = F.interpolate(self.seg(d), size=x.shape[-2:], mode="bilinear",
                            align_corners=False)
        return seg, self.cls(s4.mean((2, 3)))


def loss_fn(seg, logits, mask, label, has_mask, task):
    loss = 0.0
    if task in ("seg", "joint"):
        w = has_mask.view(-1)
        bce = F.binary_cross_entropy_with_logits(seg, mask, reduction="none").mean((1, 2, 3))
        p = torch.sigmoid(seg)
        inter = (p * mask).sum((1, 2, 3))
        dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + mask.sum((1, 2, 3)) + 1)
        loss = ((bce + dice) * w).sum() / w.sum().clamp(min=1)
    if task == "cls":
        loss = F.cross_entropy(logits, label)
    elif task == "joint":
        loss = loss + 0.5 * F.cross_entropy(logits, label)
    return loss


def overlap(pred, gt):
    inter = np.logical_and(pred, gt).sum()
    total = pred.sum() + gt.sum()
    union = total - inter
    return (2 * inter / total if total else 1.0), (inter / union if union else 1.0)


def hd95(pred, gt):
    """95th percentile symmetric surface distance in pixels."""
    if not pred.any() or not gt.any():
        return math.hypot(*gt.shape)  # penalty: image diagonal
    sp = pred ^ binary_erosion(pred)
    sg = gt ^ binary_erosion(gt)
    d = np.concatenate([distance_transform_edt(~sg)[sp], distance_transform_edt(~sp)[sg]])
    return float(np.percentile(d, 95))


@torch.no_grad()
def predict(model, loader, device, full=False):
    """One row per image with segmentation and class results."""
    model.eval()
    rows = []
    for img, mask, label, has_mask, idx in loader:
        seg, logits = model(img.to(device))
        preds = (torch.sigmoid(seg) > 0.5).cpu().numpy()[:, 0]
        gts = mask.numpy()[:, 0] > 0.5
        cls = logits.argmax(1).cpu().numpy()
        for k, i in enumerate(idx.tolist()):
            r = loader.dataset.df.iloc[i]
            row = dict(id=r.id, group=r.group, plane=r.plane, label=int(label[k]),
                       area=r.area, pred=int(cls[k]), dice=np.nan, iou=np.nan,
                       hd95=np.nan, false_positive=np.nan)
            if has_mask[k] > 0 and label[k] != 3:
                row["dice"], row["iou"] = overlap(preds[k], gts[k])
                if full:
                    row["hd95"] = hd95(preds[k], gts[k])
            elif label[k] == 3:
                row["false_positive"] = float(preds[k].any())
            rows.append(row)
    return pd.DataFrame(rows)


def score(res, task):
    parts = []
    if task in ("seg", "joint"):
        parts.append(res.dice.mean())
    if task in ("cls", "joint"):
        parts.append(f1_score(res.label, res.pred, average="macro"))
    return float(np.mean(parts))


def split_data(df, holdout, match, seed):
    """Return train, validation and test frames for one run."""
    pool = df[(df.split == "train") & (~df["drop"].astype(bool))]
    groups = sorted(pool.group.unique())
    random.Random(seed).shuffle(groups)
    val_groups = set(groups[:int(0.15 * len(groups))])
    val = pool[pool.group.isin(val_groups)]
    train = pool[~pool.group.isin(val_groups)]
    if holdout:
        train, val = train[train.plane != holdout], val[val.plane != holdout]
    if match:
        # Same number of images per class as the run that holds out `match`.
        target = train[train.plane != match].label.value_counts()
        train = pd.concat([train[train.label == c].sample(n, random_state=seed)
                           for c, n in target.sort_index().items()])
    return train, val, df[df.split == "test"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="index.csv")
    ap.add_argument("--task", choices=["joint", "seg", "cls"], default="joint")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--holdout", choices=["ax", "co", "sa"])
    group.add_argument("--match", choices=["ax", "co", "sa"])
    ap.add_argument("--aug", choices=["basic", "strong"], default="basic")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-pretrained", action="store_true", help="for offline tests only")
    ap.add_argument("--out", default="runs")
    a = ap.parse_args()

    where = f"hold-{a.holdout}" if a.holdout else f"match-{a.match}" if a.match else "all"
    name = f"{a.task}_{where}_{a.aug}_s{a.seed}"
    out = Path(a.out) / name
    if (out / "test.csv").exists():
        print(f"{name}: already done")
        return
    out.mkdir(parents=True, exist_ok=True)

    seed_all(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = pd.read_csv(a.index)
    train, val, test = split_data(df, a.holdout, a.match, a.seed)
    print(f"{name}: train {len(train)}, val {len(val)}, test {len(test)}")

    kw = dict(batch_size=a.batch, num_workers=a.workers, pin_memory=device == "cuda")
    tl = DataLoader(Slices(train, a.size, a.aug), shuffle=True, drop_last=True, **kw)
    vl = DataLoader(Slices(val, a.size), **kw)
    sl = DataLoader(Slices(test, a.size), **kw)

    model = MultiTaskUNet(not a.no_pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs * len(tl))
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")

    best, history = -1.0, []
    for epoch in range(a.epochs):
        model.train()
        total = 0.0
        for img, mask, label, has_mask, _ in tl:
            img, mask = img.to(device), mask.to(device)
            label, has_mask = label.to(device), has_mask.float().to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device, enabled=device == "cuda"):
                seg, logits = model(img)
            loss = loss_fn(seg.float(), logits.float(), mask, label, has_mask, a.task)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sch.step()
            total += loss.item()
        s = score(predict(model, vl, device), a.task)
        history.append(dict(epoch=epoch, loss=total / len(tl), val=s))
        print(f"epoch {epoch + 1}/{a.epochs} loss {total / len(tl):.4f} val {s:.4f}")
        if s > best:
            best = s
            torch.save(model.state_dict(), out / "best.pt")

    model.load_state_dict(torch.load(out / "best.pt", map_location=device))
    res = predict(model, sl, device, full=True)
    if a.task == "cls":
        res[["dice", "iou", "hd95", "false_positive"]] = np.nan
    if a.task == "seg":
        res["pred"] = np.nan
    res.to_csv(out / "test.csv", index=False)

    summary = dict(vars(a), train=len(train), val=len(val), best_val=best,
                   dice=res.dice.mean(), iou=res.iou.mean(), hd95=res.hd95.mean(),
                   no_tumour_false_positive_rate=res.false_positive.mean())
    if a.task != "seg":
        summary["macro_f1"] = f1_score(res.label, res.pred, average="macro")
        summary["balanced_accuracy"] = balanced_accuracy_score(res.label, res.pred)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
