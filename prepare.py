"""Index BRISC 2025, screen near-duplicates, write index.csv.

Usage: python prepare.py --data /path/to/brisc2025 --out index.csv
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.fft import dctn

# brisc2025_<split>_<index>_<tumour>_<plane>_<sequence>
NAME = re.compile(r"brisc2025_(train|test)_(\d+)_([a-z]+)_(ax|co|sa)_", re.I)
CLASSES = {'no': 3, "gl": 0, "me": 1, "pi": 2, "nt": 3}


def phash(img):
    """64-bit perceptual hash of a greyscale image."""
    g = np.asarray(img.resize((32, 32), Image.BILINEAR), dtype=float)
    low = dctn(g, norm="ortho")[:8, :8].ravel()
    return (low > np.median(low[1:])).astype(np.uint8)


def digest(path):
    with Image.open(path) as im:
        g = im.convert("L")
        return hashlib.md5(str(g.size).encode() + g.tobytes()).hexdigest()


def find(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def union(parent, i, j):
    x, y = find(parent, i), find(parent, j)
    if x != y:
        parent[y] = x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="index.csv")
    ap.add_argument("--max-hamming", type=int, default=6)
    a = ap.parse_args()

    root = Path(a.data).resolve()
    images, masks, conflicts = {}, {}, []
    for p in sorted(root.rglob("*")):
        if not NAME.match(p.name):
            continue
        if p.suffix.lower() in (".jpg", ".jpeg"):
            # The same image can sit in both task folders: keep one copy,
            # but stop if two files share a name and differ in content.
            if p.stem in images and digest(images[p.stem]) != digest(p):
                conflicts.append(p.stem)
            images.setdefault(p.stem, p)
        elif p.suffix.lower() == ".png":
            masks[p.stem] = p
    if not images:
        raise SystemExit(f"No BRISC images found under {root}")
    if conflicts:
        raise SystemExit(f"{len(conflicts)} file names refer to different images, "
                         f"e.g. {conflicts[:3]}. Check the folder layout.")

    rows, bits, digests = [], [], []
    for stem, p in images.items():
        split, _, code, plane = NAME.match(p.name).groups()
        code = code.lower()
        if code not in CLASSES:
            raise SystemExit(f"Unknown class code '{code}' in {p.name}; edit CLASSES")
        label = CLASSES[code]
        with Image.open(p) as im:
            bits.append(phash(im.convert("L")))
        digests.append(digest(p))
        mask = str(masks[stem]) if stem in masks and label != 3 else ""
        area = 0.0
        if mask:
            area = float((np.asarray(Image.open(mask).convert("L")) > 127).mean())
        rows.append(dict(id=stem, image=str(p), mask=mask, split=split.lower(),
                         label=label, plane=plane.lower(), area=area,
                         has_mask=bool(mask) or label == 3))
    df = pd.DataFrame(rows)

    # Link near and exact duplicates into groups (union-find).
    B = np.stack(bits).astype(np.float32)
    n = len(df)
    parent = list(range(n))
    for start in range(0, n, 500):
        block = B[start:start + 500]
        dist = block @ (1 - B.T) + (1 - block) @ B.T
        for i, j in zip(*np.nonzero(dist <= a.max_hamming)):
            union(parent, start + int(i), int(j))
    first = {}
    for i, d in enumerate(digests):
        union(parent, first.setdefault(d, i), i)
    df["group"] = [find(parent, i) for i in range(n)]

    test_groups = set(df.loc[df.split == "test", "group"])
    df["drop"] = (df.split == "train") & df.group.isin(test_groups)
    df.to_csv(a.out, index=False)

    sizes = df.group.value_counts()
    stats = dict(
        images=n,
        max_hamming=a.max_hamming,
        duplicate_groups=int((sizes > 1).sum()),
        largest_group=int(sizes.max()),
        training_images_removed=int(df["drop"].sum()),
        tumour_images_without_mask=int(((~df.has_mask) & (df.label != 3)).sum()),
    )
    Path(a.out).with_name("table1_screening.json").write_text(json.dumps(stats, indent=2))
    print(df.groupby(["split", "plane"]).size().unstack())
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
