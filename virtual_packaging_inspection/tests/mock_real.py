"""Builders of tiny MOCK datasets in the real layouts (Roboflow YOLO export, MVTec-AD style).

They exist only to test the real-data tooling without internet access. The pictures are artificial
patterns, NOT photos of jars - never use them to judge model quality.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import yaml


def _pattern(kind: int, rng: np.random.Generator, size: int = 120) -> np.ndarray:
    """A distinct but RANDOMISED pattern per class (stripes / disc / plain / checker): no two images are alike."""
    img = np.full((size, size, 3), rng.integers(170, 230), np.uint8)
    if kind == 0:                                   # plain with a few random specks
        for _ in range(int(rng.integers(2, 6))):
            cv2.circle(img, (int(rng.integers(0, size)), int(rng.integers(0, size))), int(rng.integers(2, 6)), (150, 150, 150), -1)
    elif kind == 1:                                 # diagonal stripes, random phase / spacing
        step, phase = int(rng.integers(10, 20)), int(rng.integers(0, 20))
        for k in range(-size, size, step):
            cv2.line(img, (k + phase, 0), (k + phase + size, size), (40, 40, 40), int(rng.integers(3, 6)))
    elif kind == 2:                                 # dark disc, random position / size
        cv2.circle(img, (int(rng.integers(size // 3, 2 * size // 3)), int(rng.integers(size // 3, 2 * size // 3))),
                   int(rng.integers(size // 5, size // 3)), (30, 60, 200), -1)
    else:                                           # checker, random cell size / offset
        cell, off = int(rng.integers(12, 28)), int(rng.integers(0, 12))
        for i in range(-off, size, cell):
            for j in range(-off, size, cell):
                if ((i + off) // cell + (j + off) // cell) % 2:
                    img[max(i, 0):max(i + cell, 0), max(j, 0):max(j + cell, 0)] = (60, 160, 60)
    noise = rng.normal(0, 6, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def make_yolo_dataset(root: Path, names: list[str], per_class: dict | None = None, seed: int = 0,
                      duplicate_train_into_test: bool = False) -> Path:
    """Roboflow-style YOLO export. Every image has ONE box of a class on a grey background."""
    rng = np.random.default_rng(seed)
    root = Path(root)
    per_class = per_class or {"train": 24, "valid": 8, "test": 8}
    (root).mkdir(parents=True, exist_ok=True)
    with open(root / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump({"names": names, "nc": len(names)}, f)
    first_train_img = None
    for split, n in per_class.items():
        (root / split / "images").mkdir(parents=True, exist_ok=True)
        (root / split / "labels").mkdir(parents=True, exist_ok=True)
        for ci, cname in enumerate(names):
            for k in range(n):
                canvas = np.full((300, 400, 3), 120, np.uint8)
                patch = _pattern(ci % 4, rng)
                x0, y0 = int(rng.integers(20, 250)), int(rng.integers(20, 150))
                canvas[y0:y0 + 120, x0:x0 + 120] = patch
                stem = f"{split}_{ci}_{k}"
                cv2.imwrite(str(root / split / "images" / f"{stem}.jpg"), canvas)
                xc, yc = (x0 + 60) / 400, (y0 + 60) / 300
                (root / split / "labels" / f"{stem}.txt").write_text(f"{ci} {xc:.5f} {yc:.5f} {120 / 400:.5f} {120 / 300:.5f}\n")
                if first_train_img is None and split == "train":
                    first_train_img = (canvas, ci, xc, yc)
    if duplicate_train_into_test and first_train_img is not None:
        canvas, ci, xc, yc = first_train_img
        cv2.imwrite(str(root / "test" / "images" / "dup_of_train.jpg"), canvas)
        (root / "test" / "labels" / "dup_of_train.txt").write_text(f"{ci} {xc:.5f} {yc:.5f} {120 / 400:.5f} {120 / 300:.5f}\n")
    return root


def make_mvtec_dataset(root: Path, category: str = "drink_bottle", defects=("cap_open", "scratch"), n: int = 12, seed: int = 1) -> Path:
    """MVTec-AD / PKU-GoodsAD style: <category>/train/good, <category>/test/good, <category>/test/<defect>."""
    rng = np.random.default_rng(seed)
    root = Path(root)
    spec = [("train/good", 0, n), ("test/good", 0, n // 2)] + [(f"test/{d}", i + 1, n // 2) for i, d in enumerate(defects)]
    for rel, kind, count in spec:
        d = root / category / rel
        d.mkdir(parents=True, exist_ok=True)
        for k in range(count):
            cv2.imwrite(str(d / f"{k:03d}.jpg"), _pattern(kind, rng, size=200))
    return root
