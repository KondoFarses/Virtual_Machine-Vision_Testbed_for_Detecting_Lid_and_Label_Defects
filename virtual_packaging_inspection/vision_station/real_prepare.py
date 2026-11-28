"""Real-photo datasets -> one unified manifest of labelled crops (command ``real-prepare``).

Supported layouts (auto-detected per dataset folder):
  * YOLO (Roboflow export):  data.yaml + train|valid|test / images + labels   (boxes or polygons)
  * MVTec-AD style (PKU-GoodsAD): <category>/train/good , <category>/test/<defect>/

Every instance gets a (task, label) pair from the class name via ``real_datasets.yaml``:
    lid   : ok | absent | defective        label : present | absent
Safety rules: unmapped classes are IGNORED and reported (never treated as "ok"); identical photos that
fall into different splits are removed from the lower-priority split so train/val/test never share a photo.
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import random
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

log = logging.getLogger(__name__)
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ROLE_TASK = {"lid_ok": ("lid", "ok"), "lid_absent": ("lid", "absent"), "lid_defective": ("lid", "defective"),
             "label_present": ("label", "present"), "label_absent": ("label", "absent")}
SPLIT_PRIORITY = {"test": 2, "val": 1, "train": 0}
MANIFEST_COLUMNS = ["id", "crop_path", "dataset", "source_type", "split", "task", "label", "class_name", "source_image", "box", "hash"]


# ----------------------------------------------------------------------------- Unicode-safe image I/O (Windows paths)
def imread(path) -> np.ndarray | None:
    try:
        data = np.fromfile(str(path), np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def imwrite(path, img, quality: int = 92) -> None:
    ext = Path(str(path)).suffix.lower() or ".jpg"
    ok, buf = cv2.imencode(ext, img, [cv2.IMWRITE_JPEG_QUALITY, quality] if ext in (".jpg", ".jpeg") else [])
    if not ok:
        raise OSError(f"Cannot encode image for {path}")
    buf.tofile(str(path))


# ----------------------------------------------------------------------------- catalog and class -> role
def load_catalog(path: Path) -> dict:
    if not Path(path).is_file():
        raise FileNotFoundError(f"Dataset catalog not found: {path}")
    with open(path, encoding="utf-8") as f:
        cat = yaml.safe_load(f)
    for key in ("rules", "datasets", "margins"):
        if key not in cat:
            raise ValueError(f"Catalog is missing the '{key}' section")
    for r in cat["rules"]:
        if r.get("role") not in ROLE_TASK:
            raise ValueError(f"Rule {r} has an unknown role (expected one of {sorted(ROLE_TASK)})")
        for k in ("all", "any", "requires_any", "none"):
            for w in r.get(k, []):
                if not isinstance(w, str):
                    raise ValueError(f"Rule {r}: word {w!r} is not text. In YAML, quote the words no / yes / on / off (\"no\").")
    return cat


def words(name: str) -> list[str]:
    return re.findall(r"[a-z]+", str(name).lower())


def _norm(name: str) -> str:
    return " ".join(words(name))


def _rule_match(rule: dict, toks: set) -> bool:
    if "all" in rule and not set(rule["all"]) <= toks:
        return False
    if "any" in rule and not (set(rule["any"]) & toks):
        return False
    if "requires_any" in rule and not (set(rule["requires_any"]) & toks):
        return False
    if "none" in rule and (set(rule["none"]) & toks):
        return False
    return True


def resolve_role(class_name: str, meta: dict, rules: list[dict]) -> str | None:
    """Explicit class_map first, then generic rules. Returns a role or None (ignore)."""
    explicit = {_norm(k): v for k, v in (meta.get("class_map") or {}).items()}
    key = _norm(class_name)
    if key in explicit:
        return explicit[key] or None
    toks = set(words(class_name))
    ctx = meta.get("context")
    if ctx == "lid":
        toks.add("cap")
    elif ctx == "label":
        toks.add("label")
    for r in rules:
        if _rule_match(r, toks):
            return r["role"]
    return None


def match_dataset_key(folder: str, catalog: dict) -> str | None:
    low = folder.lower()
    for key in sorted(catalog["datasets"], key=len, reverse=True):
        if low.startswith(key.lower()):
            return key
    return None


# ----------------------------------------------------------------------------- layout detection and enumeration
def extract_zips(src: Path) -> list[str]:
    done = []
    for z in sorted(src.glob("*.zip")):
        target = src / z.stem
        if not target.exists():
            with zipfile.ZipFile(z) as zf:
                zf.extractall(target)
            done.append(z.name)
    return done


def detect_format(d: Path) -> str | None:
    if (d / "data.yaml").is_file() or (d / "data.yml").is_file():
        return "yolo"
    subs = [c for c in d.iterdir() if c.is_dir()]
    if any((c / "test").is_dir() for c in subs):
        return "mvtec"
    # one wrapper folder (zip extracted into a sub-folder)
    if len(subs) == 1 and not any(p.suffix.lower() in IMG_EXT for p in d.iterdir()):
        return detect_format(subs[0])
    return None


def _unwrap(d: Path) -> Path:
    if (d / "data.yaml").is_file() or (d / "data.yml").is_file():
        return d
    subs = [c for c in d.iterdir() if c.is_dir()]
    if len(subs) == 1 and detect_format(subs[0]) == "yolo":
        return subs[0]
    return d


def _yolo_names(d: Path) -> list[str]:
    with open(d / ("data.yaml" if (d / "data.yaml").is_file() else "data.yml"), encoding="utf-8") as f:
        y = yaml.safe_load(f)
    names = y.get("names")
    if isinstance(names, dict):
        return [names[k] for k in sorted(names, key=lambda x: int(x))]
    if not isinstance(names, list):
        raise ValueError(f"data.yaml in {d} has no class 'names' list")
    return [str(n) for n in names]


def _list_images(d: Path):
    return sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXT)


def _parse_yolo_line(line: str):
    parts = line.split()
    if len(parts) < 5:
        return None
    try:
        cls = int(float(parts[0]))
        v = [float(x) for x in parts[1:]]
    except ValueError:
        return None
    if len(v) == 4:
        return cls, tuple(v)
    if len(v) >= 6 and len(v) % 2 == 0:            # polygon (segmentation export) -> bounding box
        xs, ys = v[0::2], v[1::2]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        return cls, ((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0)
    return None


def enumerate_yolo(d: Path, key: str, meta: dict, rules: list[dict]):
    d = _unwrap(d)
    names = _yolo_names(d)
    inst, seen, mapping, unmapped, n_images = [], Counter(), {}, Counter(), 0
    layout = (("train", "train"), ("valid", "val"), ("val", "val"), ("validation", "val"), ("test", "test"))
    splits_found = []
    for dirname, split in layout:
        p = d / dirname
        if not p.is_dir():
            continue
        images = p / "images" if (p / "images").is_dir() else p
        labels = p / "labels" if (p / "labels").is_dir() else p
        splits_found.append(split)
        for img in _list_images(images):
            n_images += 1
            lf = labels / (img.stem + ".txt")
            if not lf.is_file():
                continue
            for line in lf.read_text(encoding="utf-8", errors="ignore").splitlines():
                parsed = _parse_yolo_line(line)
                if parsed is None or not (0 <= parsed[0] < len(names)):
                    continue
                cname = names[parsed[0]]
                role = resolve_role(cname, meta, rules)
                seen[cname] += 1
                mapping[cname] = role
                if role is None:
                    unmapped[cname] += 1
                    continue
                if role not in ROLE_TASK:
                    raise ValueError(f"Unknown role '{role}' for class '{cname}' (check real_datasets.yaml)")
                inst.append({"dataset": key, "split": split, "image": str(img), "role": role, "class_name": cname,
                             "box_norm": parsed[1], "source_type": meta.get("source_type", "crop")})
    info = {"format": "yolo", "images": n_images, "splits": splits_found, "classes": {c: (mapping[c], n) for c, n in seen.items()},
            "unmapped": dict(unmapped)}
    return inst, info


def enumerate_mvtec(d: Path, key: str, meta: dict, rules: list[dict]):
    cats = meta.get("categories") or sorted(c.name for c in d.iterdir() if c.is_dir())
    inst, seen, mapping, unmapped, n_images = [], Counter(), {}, Counter(), 0
    for cat in cats:
        cd = d / cat
        if not cd.is_dir():
            log.warning("%s: category folder '%s' not found - skipped", key, cat)
            continue
        for part in ("train", "test"):
            sd = cd / part
            if not sd.is_dir():
                continue
            for defect_dir in sorted(p for p in sd.iterdir() if p.is_dir()):
                role = resolve_role(defect_dir.name, meta, rules)
                for img in _list_images(defect_dir):
                    n_images += 1
                    label = f"{cat}/{defect_dir.name}"
                    seen[label] += 1
                    mapping[label] = role
                    if role is None:
                        unmapped[label] += 1
                        continue
                    inst.append({"dataset": key, "split": None, "image": str(img), "role": role, "class_name": label,
                                 "box_norm": None, "source_type": "whole"})
    info = {"format": "mvtec", "images": n_images, "splits": ["(re-split by image hash)"],
            "classes": {c: (mapping[c], n) for c, n in seen.items()}, "unmapped": dict(unmapped)}
    return inst, info


# ----------------------------------------------------------------------------- crops, hashing, splitting
def _hash_split(image: str) -> str:
    h = int(hashlib.md5(os.path.basename(image).encode()).hexdigest()[:8], 16) % 100
    return "train" if h < 70 else ("val" if h < 85 else "test")


def image_hash(img: np.ndarray) -> str:
    """32x32 mean-hash compared for EXACT equality: catches copies and re-encodes of one photo (the usual leak between
    train/val/test in exported datasets) without mistaking merely similar, low-texture crops for duplicates."""
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (32, 32), interpolation=cv2.INTER_AREA)
    return hashlib.sha1(np.packbits((g > g.mean()).flatten()).tobytes()).hexdigest()


def _crop(img: np.ndarray, box_norm, margin: float, min_px: int, max_side: int):
    h, w = img.shape[:2]
    xc, yc, bw, bh = box_norm
    x0, x1 = (xc - bw / 2) * w, (xc + bw / 2) * w
    y0, y1 = (yc - bh / 2) * h, (yc + bh / 2) * h
    mx, my = (x1 - x0) * margin, (y1 - y0) * margin
    x0, x1 = int(max(0, np.floor(x0 - mx))), int(min(w, np.ceil(x1 + mx)))
    y0, y1 = int(max(0, np.floor(y0 - my))), int(min(h, np.ceil(y1 + my)))
    if x1 - x0 < min_px or y1 - y0 < min_px:
        return None, None
    crop = img[y0:y1, x0:x1]
    return _limit(crop, max_side), (x0, y0, x1, y1)


def _limit(img: np.ndarray, max_side: int) -> np.ndarray:
    s = max(img.shape[:2])
    if s <= max_side:
        return img
    f = max_side / s
    return cv2.resize(img, (max(1, int(round(img.shape[1] * f))), max(1, int(round(img.shape[0] * f)))), interpolation=cv2.INTER_AREA)


def _same_pixels(a, b, tol: float = 3.0) -> bool:
    """Confirms a hash match: the two crops must also be pixel-wise (almost) identical at 32x32 grey."""
    if a is None or b is None:
        return False
    ga = cv2.resize(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    gb = cv2.resize(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    return float(np.abs(ga - gb).mean()) < tol


def make_audit_montage(out_dir: Path, rows: list[dict], per_cell: int = 8, size: int = 96, max_rows: int = 36, seed: int = 0):
    """Contact sheet: for every (dataset, role) a strip of random crops. One glance tells whether the class -> role
    mapping is right (e.g. that 'cap missing' really shows caps that are missing). Returns the path or None."""
    out_dir = Path(out_dir)
    groups = defaultdict(list)
    for r in rows:
        groups[(r["dataset"], r["task"], r["label"])].append(r)
    if not groups:
        return None
    rng = random.Random(seed)
    label_w = 210
    strips = []
    for (ds, task, label), members in sorted(groups.items())[:max_rows]:
        picks = rng.sample(members, min(per_cell, len(members)))
        tiles = []
        for r in picks:
            im = imread(out_dir / r["crop_path"])
            if im is None:
                continue
            h, w = im.shape[:2]
            f = size / max(h, w)
            im = cv2.resize(im, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)
            canvas = np.full((size, size, 3), 255, np.uint8)
            canvas[:im.shape[0], :im.shape[1]] = im
            tiles.append(canvas)
        while len(tiles) < per_cell:
            tiles.append(np.full((size, size, 3), 255, np.uint8))
        head = np.full((size, label_w, 3), 245, np.uint8)
        for k, (txt, scale, col) in enumerate(((ds[:26], 0.42, (30, 30, 30)), (f"{task}: {label}", 0.5, (150, 60, 0)),
                                               (f"{len(members)} crops, {members[0]['source_type']}", 0.38, (90, 90, 90)))):
            cv2.putText(head, txt, (6, 24 + 24 * k), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 1, cv2.LINE_AA)
        strips.append(np.hstack([head] + tiles))
    sheet = np.vstack(strips)
    path = out_dir / "audit_montage.png"
    imwrite(path, sheet)
    return path


# ----------------------------------------------------------------------------- main entry
def prepare(src: Path, out_dir: Path, catalog_path: Path, max_per_class: int | None = None, only: list[str] | None = None) -> dict:
    """Scan every dataset folder in `src`, write crops + manifest.csv + prepare_report.json to `out_dir`."""
    src, out_dir = Path(src), Path(out_dir)
    if not src.is_dir():
        raise FileNotFoundError(f"Source folder not found: {src}. Put the downloaded datasets there (see README).")
    catalog = load_catalog(catalog_path)
    rules, margins = catalog["rules"], catalog["margins"]
    cap = int(max_per_class or catalog.get("max_per_class", 1500))
    rng = random.Random(catalog.get("seed", 42))
    extracted = extract_zips(src)

    report = {"datasets": {}, "skipped": [], "extracted_zips": extracted}
    instances: list[dict] = []
    for d in sorted(p for p in src.iterdir() if p.is_dir()):
        key = match_dataset_key(d.name, catalog)
        if only and (key or d.name) not in only:
            continue
        meta = catalog["datasets"].get(key, {}) if key else {}
        fmt = detect_format(d)
        if fmt is None:
            report["skipped"].append({"folder": d.name, "reason": "unknown layout (expected YOLO data.yaml or MVTec-style test/ folders)"})
            continue
        try:
            inst, info = (enumerate_yolo if fmt == "yolo" else enumerate_mvtec)(d, key or d.name, meta, rules)
        except (ValueError, OSError, yaml.YAMLError) as exc:
            report["skipped"].append({"folder": d.name, "reason": str(exc)})
            continue
        info["catalog_key"] = key
        info["license"] = meta.get("license", "unknown - check the source")
        info["url"] = meta.get("url", "")
        info["used_instances"] = len(inst)
        report["datasets"][key or d.name] = info
        instances.extend(inst)
    if not instances:
        raise ValueError("No usable labelled instances found. Check the folder layout and real_datasets.yaml "
                         "(the report above lists classes that could not be mapped).")

    # cap per (dataset, role), deterministic
    groups = defaultdict(list)
    for it in instances:
        groups[(it["dataset"], it["role"])].append(it)
    kept = []
    for (_, _), lst in sorted(groups.items()):
        if len(lst) > cap:
            lst = rng.sample(lst, cap)
        kept.extend(lst)
    # split assignment: dataset splits where given, otherwise by image hash
    for it in kept:
        if it["split"] is None:
            it["split"] = _hash_split(it["image"])

    # pass 2: crop and save (each source image is read once)
    crops_dir = out_dir / "crops"
    by_image = defaultdict(list)
    for it in kept:
        by_image[it["image"]].append(it)
    rows, counter, too_small, unreadable = [], Counter(), 0, 0
    for image, its in sorted(by_image.items()):
        img = imread(image)
        if img is None:
            unreadable += 1
            continue
        for it in its:
            task, label = ROLE_TASK[it["role"]]
            if it["box_norm"] is None:
                crop, box = _limit(img, int(catalog.get("max_whole_side_px", 512))), None
            else:
                crop, box = _crop(img, it["box_norm"], float(margins[task]), int(catalog.get("min_crop_px", 24)),
                                  int(catalog.get("max_crop_side_px", 256)))
                if crop is None:
                    too_small += 1
                    continue
            counter[it["dataset"]] += 1
            cid = f"{it['dataset']}_{counter[it['dataset']]:06d}"
            ddir = crops_dir / it["dataset"]
            ddir.mkdir(parents=True, exist_ok=True)
            path = ddir / f"{cid}.jpg"
            imwrite(path, crop)
            rows.append({"id": cid, "crop_path": str(path.relative_to(out_dir)).replace("\\", "/"), "dataset": it["dataset"],
                         "source_type": it["source_type"], "split": it["split"], "task": task, "label": label,
                         "class_name": it["class_name"], "source_image": image, "box": "" if box is None else ",".join(map(str, box)),
                         "hash": image_hash(crop)})

    # leakage guard: the same (near-)photo must live in one split only (keep the highest-priority split)
    by_hash = defaultdict(list)
    for r in rows:
        by_hash[(r["task"], r["hash"])].append(r)
    drop, dup_examples = set(), []
    for members in by_hash.values():
        splits = {m["split"] for m in members}
        if len(splits) > 1:
            best = max(splits, key=lambda s: SPLIT_PRIORITY[s])
            keeper = next(m for m in members if m["split"] == best)
            kimg = imread(out_dir / keeper["crop_path"])
            for m in members:
                if m["split"] != best and _same_pixels(kimg, imread(out_dir / m["crop_path"])):
                    drop.add(m["id"])
                    if len(dup_examples) < 20:
                        dup_examples.append({"removed": m["source_image"], "removed_split": m["split"],
                                             "kept": keeper["source_image"], "kept_split": best})
    for r in rows:
        if r["id"] in drop:
            try:
                (out_dir / r["crop_path"]).unlink()
            except OSError:
                pass
    rows = [r for r in rows if r["id"] not in drop]

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    totals = Counter((r["task"], r["label"], r["split"]) for r in rows)
    report.update({"n_crops": len(rows), "dropped_duplicates_across_splits": len(drop), "duplicate_examples": dup_examples,
                   "too_small": too_small,
                   "unreadable_images": unreadable, "per_task_label_split": {f"{t}/{l}/{s}": n for (t, l, s), n in sorted(totals.items())},
                   "per_dataset": dict(Counter(r["dataset"] for r in rows))})
    montage_path = make_audit_montage(out_dir, rows)
    report["audit_montage"] = str(montage_path) if montage_path else None
    with open(out_dir / "prepare_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return report


def format_prepare_report(rep: dict) -> str:
    L = []
    for name, info in rep["datasets"].items():
        L.append(f"[{name}] format={info['format']}  images={info['images']}  splits={','.join(info['splits'])}  license: {info['license']}")
        for cname, (role, n) in sorted(info["classes"].items()):
            L.append(f"    {cname:<32} -> {role or 'IGNORED (no role)':<18} x{n}")
        if info["unmapped"]:
            L.append(f"    !! {len(info['unmapped'])} unmapped class(es): edit class_map in real_datasets.yaml if they matter")
    for s in rep["skipped"]:
        L.append(f"[skipped] {s['folder']}: {s['reason']}")
    L.append("")
    L.append(f"Crops written: {rep['n_crops']}   removed as cross-split duplicates: {rep['dropped_duplicates_across_splits']}   "
             f"too small: {rep['too_small']}   unreadable: {rep['unreadable_images']}")
    for task in ("lid", "label"):
        parts = []
        for k, n in rep["per_task_label_split"].items():
            t, lab, sp = k.split("/")
            if t == task:
                parts.append(f"{lab}/{sp}={n}")
        if parts:
            L.append(f"  task '{task}': " + "  ".join(parts))
    return "\n".join(L)
