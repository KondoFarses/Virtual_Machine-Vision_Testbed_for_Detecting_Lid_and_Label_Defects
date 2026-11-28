"""Evaluate the detectors / the NN on REAL photographs (domain-gap check, ТЗ section 17).

labels.csv columns (UTF-8, header required):
    file, view, lid_absent, lid_off_center, label_absent, label_skew
* file : image path relative to --images-dir
* view : "top" (checks the two lid targets) or "side" (checks the two label targets)
* the four target columns: 1 = defect present, 0 = no defect, empty = unknown / not applicable (skipped)
Images are resized to the configured frame size (image.width x image.height) before processing.
"""
from __future__ import annotations

import csv
import logging
from pathlib import Path

import cv2

from .detectors import inspect_side_view, inspect_top_view
from .evaluation import NAN, _div

log = logging.getLogger(__name__)
TARGETS = {"top": ("lid_absent", "lid_off_center"), "side": ("label_absent", "label_skew")}


def _classical(view: str, img, dcfg) -> dict:
    if view == "top":
        c = inspect_top_view(img, dcfg)
        return {"lid_absent": c["lid_presence"]["status"] == "FAIL", "lid_off_center": c["lid_centering"]["status"] == "FAIL"}
    c = inspect_side_view(img, dcfg)
    return {"label_absent": c["label_presence"]["status"] == "FAIL", "label_skew": c["label_skew"]["status"] == "FAIL"}


def _parse(v: str):
    v = (v or "").strip().lower()
    if v == "":
        return None
    if v in ("1", "true", "yes"):
        return True
    if v in ("0", "false", "no"):
        return False
    raise ValueError(f"Bad label value '{v}' (use 1, 0 or empty)")


def evaluate_real(cfg: dict, labels_csv: Path, images_dir: Path, model=None) -> dict[str, list[dict]]:
    if not Path(labels_csv).is_file():
        raise FileNotFoundError(f"Labels file not found: {labels_csv}")
    W, H = cfg["image"]["width"], cfg["image"]["height"]
    methods = ["classical"] + (["ml"] if model is not None else [])
    counts = {m: {t: [0, 0, 0, 0] for v in TARGETS.values() for t in v} for m in methods}   # tp tn fp fn
    skipped = 0
    with open(labels_csv, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("labels.csv is empty")
    for row in rows:
        view = (row.get("view") or "").strip().lower()
        if view not in TARGETS:
            raise ValueError(f"Row for '{row.get('file')}': view must be 'top' or 'side'")
        img = cv2.imread(str(Path(images_dir) / row["file"]))
        if img is None:
            log.warning("Cannot read image %s - skipped", row["file"])
            skipped += 1
            continue
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        preds = {"classical": _classical(view, img, cfg["detectors"])}
        if model is not None:
            preds["ml"] = model.predict_top(img) if view == "top" else model.predict_side(img)
        for target in TARGETS[view]:
            g = _parse(row.get(target, ""))
            if g is None:
                continue
            for m in methods:
                p = preds[m][target]
                k = 0 if (g and p) else 1 if (not g and not p) else 2 if p else 3
                counts[m][target][k] += 1
    if skipped:
        log.warning("%d image(s) skipped", skipped)
    out: dict[str, list[dict]] = {}
    for m in methods:
        rows_m = []
        for t, (tp, tn, fp, fn) in counts[m].items():
            prec, rec = _div(tp, tp + fp), _div(tp, tp + fn)
            f1 = _div(2 * tp, 2 * tp + fp + fn)
            rows_m.append({"target": t, "n": tp + tn + fp + fn, "TP": tp, "TN": tn, "FP": fp, "FN": fn,
                           "precision": prec, "recall": rec, "f1": f1})
        out[m] = rows_m
    return out
