"""Dataset splits, metrics, threshold tuning and reports (FR-14..FR-17, FR-20..FR-21)."""
from __future__ import annotations

import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import plots

from .detectors import CHECK_ORDER, inspect_object

NAN = float("nan")
GT_KEY = {"lid_presence": "lid_absent", "lid_centering": "lid_off_center",
          "label_presence": "label_absent", "label_skew": "label_skew"}


# ----------------------------------------------------------------------------- splits
def assign_splits(n_scenes: int, ratios, seed: int) -> dict[int, str]:
    """Split BASE SCENES (not images) into dev / val / test, so variants of one scene never leak."""
    rng = np.random.default_rng([int(seed), 99])
    perm = rng.permutation(n_scenes)
    n_dev = int(round(ratios[0] * n_scenes))
    n_val = int(round(ratios[1] * n_scenes))
    out: dict[int, str] = {}
    for rank, idx in enumerate(perm):
        out[int(idx)] = "dev" if rank < n_dev else ("val" if rank < n_dev + n_val else "test")
    return out


def scenes_of_split(n_scenes: int, ratios, seed: int, split: str) -> list[int]:
    sp = assign_splits(n_scenes, ratios, seed)
    if split == "all":
        return list(range(n_scenes))
    return sorted(i for i, s in sp.items() if s == split)


# ----------------------------------------------------------------------------- ground truth / predictions
def gt_flags(gt: dict) -> dict:
    d = set(gt["defects"])
    return {"lid_absent": "no_lid" in d, "lid_off_center": "lid_off_center" in d,
            "label_absent": "no_label" in d, "label_skew": "label_skew" in d}


def applicable(check: str, gtf: dict) -> bool:
    if check == "lid_centering":
        return not gtf["lid_absent"]
    if check == "label_skew":
        return not gtf["label_absent"]
    return True


def classical_predictor(dcfg: dict):
    """Wrap the OpenCV detectors into the common predictor interface."""
    def predict(top, side):
        t0 = time.perf_counter()
        ins = inspect_object(top, side, dcfg)
        dt = time.perf_counter() - t0
        c = ins["checks"]
        pred = {GT_KEY[k]: c[k]["status"] == "FAIL" for k in CHECK_ORDER}
        meas = {"lid_offset_px": c["lid_centering"]["measurement"] if c["lid_centering"]["status"] != "N/A" else None,
                "label_skew_deg": c["label_skew"]["measurement"] if c["label_skew"]["status"] != "N/A" else None}
        return {"pred": pred, "verdict": ins["verdict"], "meas": meas, "inspection": ins, "time_s": dt}
    return predict


def evaluate_samples(samples, predictor) -> list[dict]:
    """Run `predictor(top, side)` on an iterable of (top, side, gt). Returns one record per sample."""
    records = []
    for top, side, gt in samples:
        out = predictor(top, side)
        records.append({"sample_id": gt["sample_id"], "scene_id": gt["scene_id"], "scenario": gt["scenario"],
                        "gt": gt, "gt_flags": gt_flags(gt), **out})
    return records


# ----------------------------------------------------------------------------- metrics
def _div(a, b):
    return a / b if b else NAN


def check_counts(records, check: str) -> dict:
    key = GT_KEY[check]
    tp = tn = fp = fn = 0
    for r in records:
        if not applicable(check, r["gt_flags"]):
            continue
        g, p = r["gt_flags"][key], r["pred"][key]
        if g and p:
            tp += 1
        elif g and not p:
            fn += 1
        elif p:
            fp += 1
        else:
            tn += 1
    prec, rec = _div(tp, tp + fp), _div(tp, tp + fn)
    f1 = _div(2 * prec * rec, prec + rec) if not (math.isnan(prec) or math.isnan(rec)) else NAN
    return {"check": check, "n": tp + tn + fp + fn, "TP": tp, "TN": tn, "FP": fp, "FN": fn,
            "accuracy": _div(tp + tn, tp + tn + fp + fn), "precision": prec, "recall": rec, "f1": f1,
            "false_accept_rate": _div(fn, tp + fn), "false_reject_rate": _div(fp, fp + tn)}


def summarize(records) -> dict:
    per_check = {c: check_counts(records, c) for c in CHECK_ORDER}
    lid_err = [abs(r["meas"]["lid_offset_px"] - r["gt"]["lid_offset_px"]) for r in records
               if r["gt"]["lid_present"] and r["meas"].get("lid_offset_px") is not None]
    skew_err = [abs(r["meas"]["label_skew_deg"] - r["gt"]["label_skew_deg"]) for r in records
                if r["gt"]["label_present"] and r["meas"].get("label_skew_deg") is not None]
    bad = [r for r in records if r["gt"]["defects"]]
    good = [r for r in records if not r["gt"]["defects"]]
    times = [r["time_s"] * 1000.0 for r in records if r.get("time_s") is not None]
    return {
        "n_samples": len(records),
        "per_check": per_check,
        "geometry": {"lid_offset_mae_px": float(np.mean(lid_err)) if lid_err else NAN,
                     "label_skew_mae_deg": float(np.mean(skew_err)) if skew_err else NAN},
        "line_level": {"n_defective": len(bad), "n_good": len(good),
                       "accuracy": _div(sum((r["verdict"] == "NG") == bool(r["gt"]["defects"]) for r in records), len(records)),
                       "false_accept_rate": _div(sum(r["verdict"] == "OK" for r in bad), len(bad)),
                       "false_reject_rate": _div(sum(r["verdict"] == "NG" for r in good), len(good))},
        "time_ms": {"mean": float(np.mean(times)) if times else NAN,
                    "p95": float(np.percentile(times, 95)) if times else NAN},
        "by_variant": variant_breakdown(records),
    }


VARIANT_KEYS = ("jar_type", "lid_color", "label_color")


def _group_stats(recs) -> dict:
    bad = [r for r in recs if r["gt"]["defects"]]
    good = [r for r in recs if not r["gt"]["defects"]]
    out = {"n": len(recs),
           "object_accuracy": _div(sum((r["verdict"] == "NG") == bool(r["gt"]["defects"]) for r in recs), len(recs)),
           "false_accept_rate": _div(sum(r["verdict"] == "OK" for r in bad), len(bad)),
           "false_reject_rate": _div(sum(r["verdict"] == "NG" for r in good), len(good))}
    for c in CHECK_ORDER:
        out["acc_" + c] = check_counts(recs, c)["accuracy"]
    return out


def variant_breakdown(records) -> dict:
    """Quality per jar type / lid colour / label colour (the groups are read from the ground truth)."""
    out = {}
    for key in VARIANT_KEYS:
        groups = defaultdict(list)
        for r in records:
            if key in r["gt"]:
                groups[r["gt"][key]].append(r)
        out[key] = {name: _group_stats(rs) for name, rs in sorted(groups.items())}
    return out


_VT = {
    "ru": {"jar_type": "Тип банки (ширина x высота)", "lid_color": "Цвет крышки", "label_color": "Цвет этикетки",
           "cols": ["n", "точн.объекта", "FAR", "FRR", "крышка", "центр", "этикетка", "перекос"],
           "head": "Качество по вариантам (точность = доля верных решений)",
           "worst": "Самая слабая группа по точности объекта: {key} = {name} ({acc})"},
    "en": {"jar_type": "Jar type (width x height)", "lid_color": "Lid colour", "label_color": "Label colour",
           "cols": ["n", "obj.acc", "FAR", "FRR", "lid", "centre", "label", "skew"],
           "head": "Quality per variant (accuracy = share of correct decisions)",
           "worst": "Weakest group by object accuracy: {key} = {name} ({acc})"},
}


def format_variant_breakdown(breakdown: dict, lang: str = "en", jar_dims: dict | None = None) -> str:
    t = _VT.get(lang, _VT["en"])
    f = lambda x: "n/a" if (x is None or (isinstance(x, float) and math.isnan(x))) else f"{x:.2f}"
    L = [t["head"], "=" * len(t["head"])]
    worst = (2.0, None, None)
    for key in VARIANT_KEYS:
        groups = breakdown.get(key) or {}
        if not groups:
            continue
        L.append("")
        L.append(f"{t[key]:<30}" + "".join(f"{c:>13}" if i else f"{c:>5}" for i, c in enumerate(t["cols"])))
        for name, st in groups.items():
            label = name if not (key == "jar_type" and jar_dims and name in jar_dims) else f"{name} ({jar_dims[name]})"
            cells = [st["n"], f(st["object_accuracy"]), f(st["false_accept_rate"]), f(st["false_reject_rate"])] + \
                    [f(st["acc_" + c]) for c in CHECK_ORDER]
            L.append(f"{label:<30}" + "".join(f"{str(v):>13}" if i else f"{str(v):>5}" for i, v in enumerate(cells)))
            if st["object_accuracy"] is not None and not math.isnan(st["object_accuracy"]) and st["object_accuracy"] < worst[0]:
                worst = (st["object_accuracy"], key, name)
    if worst[1] and worst[0] < 0.995:
        L.append("")
        L.append(t["worst"].format(key=worst[1], name=worst[2], acc=f"{worst[0]:.2f}"))
    return "\n".join(L)


def jar_dimensions(cfg: dict) -> dict:
    """{jar name: '110x170 px'} for the report."""
    return {j["name"]: f"{int(2 * j['radius_px'])}x{int(j['height_px'])} px" for j in cfg["generator"]["jar_types"]}


# ----------------------------------------------------------------------------- error lists, cross tables, threshold curves
def record_errors(r: dict) -> list[tuple[str, str]]:
    """[(check, 'FN' | 'FP'), ...] for one record: FN = a defect was missed, FP = a good part was flagged."""
    out = []
    for c in CHECK_ORDER:
        if not applicable(c, r["gt_flags"]):
            continue
        g, p = r["gt_flags"][GT_KEY[c]], r["pred"][GT_KEY[c]]
        if g and not p:
            out.append((c, "FN"))
        elif p and not g:
            out.append((c, "FP"))
    return out


def cross_breakdown(records, row_key: str, col_key: str) -> dict:
    """Object-level errors for every (row variant, column variant) pair, e.g. jar type x lid colour."""
    rows = sorted({r["gt"][row_key] for r in records})
    cols = sorted({r["gt"][col_key] for r in records})
    n = [[0] * len(cols) for _ in rows]
    err = [[0] * len(cols) for _ in rows]
    for r in records:
        i, j = rows.index(r["gt"][row_key]), cols.index(r["gt"][col_key])
        n[i][j] += 1
        err[i][j] += int((r["verdict"] == "NG") != bool(r["gt"]["defects"]))
    return {"rows": rows, "cols": cols, "n": n, "err": err}


def threshold_curves(records, n_points: int = 60) -> dict:
    """FAR / FRR as a function of the decision threshold for the two measured quantities.
    FAR = defects whose measurement stays below the threshold, FRR = good parts whose measurement exceeds it."""
    out = {}
    for kind, flag, absent, key, fn in (("offset", "lid_off_center", "lid_absent", "lid_offset_px", lambda v: v),
                                        ("angle", "label_skew", "label_absent", "label_skew_deg", abs)):
        pts = [(fn(r["meas"][key]), r["gt_flags"][flag]) for r in records
               if not r["gt_flags"][absent] and r["meas"].get(key) is not None]
        if not pts:
            continue
        vals = np.array([v for v, _ in pts], float)
        is_def = np.array([d for _, d in pts], bool)
        hi = float(max(np.percentile(vals, 99), 1.0)) * 1.1
        thr = np.linspace(0.0, hi, n_points)
        nd, ng = int(is_def.sum()), int((~is_def).sum())
        out[kind] = {"thr": thr.tolist(), "n_def": nd, "n_good": ng,
                     "far": [float((vals[is_def] <= t).sum() / nd) if nd else float("nan") for t in thr],
                     "frr": [float((vals[~is_def] > t).sum() / ng) if ng else float("nan") for t in thr]}
    return out



def clean(obj):
    """Make an object JSON-safe: NaN -> None, numpy scalars -> python."""
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if math.isnan(float(obj)) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


# ----------------------------------------------------------------------------- threshold tuning (validation only)
def tune_thresholds(records) -> dict:
    """Pick the lid-offset and label-skew thresholds that maximise F1 on the given (validation) records."""
    def best(values, gts, cands):
        best_f, best_t = -1.0, None
        for t in cands:
            tp = sum(v > t and g for v, g in zip(values, gts))
            fp = sum(v > t and not g for v, g in zip(values, gts))
            fn = sum(v <= t and g for v, g in zip(values, gts))
            f = _div(2 * tp, 2 * tp + fp + fn)
            if not math.isnan(f) and f > best_f + 1e-12:
                best_f, best_t = f, float(t)
        return best_t, best_f

    lv = [(r["meas"]["lid_offset_px"], r["gt_flags"]["lid_off_center"]) for r in records
          if not r["gt_flags"]["lid_absent"] and r["meas"].get("lid_offset_px") is not None]
    sv = [(abs(r["meas"]["label_skew_deg"]), r["gt_flags"]["label_skew"]) for r in records
          if not r["gt_flags"]["label_absent"] and r["meas"].get("label_skew_deg") is not None]
    out = {}
    if lv:
        t, f = best([v for v, _ in lv], [g for _, g in lv], np.arange(0.5, 15.01, 0.25))
        out["lid_centering.max_offset_px"] = {"value": t, "f1": f}
    if sv:
        t, f = best([v for v, _ in sv], [g for _, g in sv], np.arange(0.5, 15.01, 0.25))
        out["label_skew.max_angle_deg"] = {"value": t, "f1": f}
    return out


# ----------------------------------------------------------------------------- reports
_TXT = {
    "en": {
        "title": "Quality of {name}: split='{split}', {n} samples",
        "cols": ["check", "n", "TP", "TN", "FP", "FN", "accuracy", "precision", "recall", "F1"],
        "line": "Whole object (verdict OK/NG): accuracy={acc}  missed defects (FAR)={far}  good rejected (FRR)={frr}   [defective={nd}, good={ng}]",
        "geom": "Measurement error: lid offset {lid}, label angle {skew}",
        "time": "Processing time per object: mean {mean}, 95th percentile {p95}",
        "legend": [
            "How to read it:",
            "  TP = defect found, TN = good part passed, FP = good part wrongly rejected, FN = defect missed.",
            "  accuracy  = share of correct decisions.      precision = of everything rejected, how much was really defective.",
            "  recall    = of all real defects, how many were found.   F1 = balance of precision and recall (1.00 is perfect).",
            "  FAR (false accept) = defects that slipped through (dangerous).  FRR (false reject) = good items thrown away (costly).",
        ],
        "cmp": "Comparison on the same samples",
        "cmp_cols": ["method", "F1 lid", "F1 centre", "F1 label", "F1 skew", "FAR", "FRR", "ms/obj"],
    },
    "ru": {
        "title": "Качество: {name}, выборка '{split}', образцов: {n}",
        "cols": ["проверка", "n", "TP", "TN", "FP", "FN", "accuracy", "precision", "recall", "F1"],
        "line": "Объект целиком (вердикт OK/NG): accuracy={acc}  пропущен брак (FAR)={far}  годное забраковано (FRR)={frr}   [брак={nd}, годных={ng}]",
        "geom": "Ошибка измерения: смещение крышки {lid}, угол этикетки {skew}",
        "time": "Время обработки одного объекта: среднее {mean}, 95-й процентиль {p95}",
        "legend": [
            "Как читать:",
            "  TP = брак найден, TN = годная деталь пропущена верно, FP = годное ошибочно забраковано, FN = брак пропущен.",
            "  accuracy  = доля верных решений.        precision = из всего забракованного, сколько действительно брак.",
            "  recall    = из всего реального брака, сколько найдено.   F1 = баланс precision и recall (1.00 = идеально).",
            "  FAR (ложный пропуск) = брак, прошедший дальше (опасно).  FRR (ложная браковка) = выброшенные годные (дорого).",
        ],
        "cmp": "Сравнение на одних и тех же образцах",
        "cmp_cols": ["метод", "F1 крышка", "F1 центр", "F1 этикет.", "F1 перекос", "FAR", "FRR", "мс/объект"],
    },
}


def _f(x, nd=3):
    return "n/a" if (x is None or (isinstance(x, float) and math.isnan(x))) else f"{x:.{nd}f}"


def format_table(summary: dict, name: str = "detectors", split: str = "all", lang: str = "en", legend: bool = True) -> str:
    t = _TXT.get(lang, _TXT["en"])
    w = [16, 6, 5, 5, 5, 5, 10, 11, 9, 7]
    head = t["title"].format(name=name, split=split, n=summary["n_samples"])
    lines = [head, "=" * len(head), "".join(f"{c:>{w[i]}}" if i else f"{c:<{w[i]}}" for i, c in enumerate(t["cols"]))]
    for c in CHECK_ORDER:
        m = summary["per_check"][c]
        cells = [c, m["n"], m["TP"], m["TN"], m["FP"], m["FN"], _f(m["accuracy"]), _f(m["precision"]), _f(m["recall"]), _f(m["f1"])]
        lines.append("".join(f"{str(v):>{w[i]}}" if i else f"{str(v):<{w[i]}}" for i, v in enumerate(cells)))
    ll, g, tm = summary["line_level"], summary["geometry"], summary["time_ms"]
    lines.append("-" * len(head))
    lines.append(t["line"].format(acc=_f(ll["accuracy"]), far=_f(ll["false_accept_rate"]), frr=_f(ll["false_reject_rate"]),
                                  nd=ll["n_defective"], ng=ll["n_good"]))
    lines.append(t["geom"].format(lid=_f(g["lid_offset_mae_px"], 2) + (" px" if not math.isnan(g["lid_offset_mae_px"]) else ""),
                                  skew=_f(g["label_skew_mae_deg"], 2) + (" deg" if not math.isnan(g["label_skew_mae_deg"]) else "")))
    lines.append(t["time"].format(mean=_f(tm["mean"], 1) + " ms", p95=_f(tm["p95"], 1) + " ms"))
    if legend:
        lines.append("")
        lines.extend(t["legend"])
    return "\n".join(lines)


def format_comparison(named: dict, lang: str = "en") -> str:
    """named: {method name: summary}. One compact table to compare methods on the same samples."""
    t = _TXT.get(lang, _TXT["en"])
    w = [22, 11, 10, 11, 12, 7, 7, 11]
    head = t["cmp"]
    lines = [head, "=" * len(head), "".join(f"{c:<{w[i]}}" if i == 0 else f"{c:>{w[i]}}" for i, c in enumerate(t["cmp_cols"]))]
    for nm, sm in named.items():
        pc = sm["per_check"]
        cells = [nm] + [_f(pc[c]["f1"], 2) for c in CHECK_ORDER] + [_f(sm["line_level"]["false_accept_rate"], 2),
                                                                      _f(sm["line_level"]["false_reject_rate"], 2),
                                                                      _f(sm["time_ms"]["mean"], 1)]
        lines.append("".join(f"{str(v):<{w[i]}}" if i == 0 else f"{str(v):>{w[i]}}" for i, v in enumerate(cells)))
    return "\n".join(lines)


def write_reports(records, summary: dict, out_dir: Path, tag: str = "") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    sfx = f"_{tag}" if tag else ""
    with open(out_dir / f"metrics{sfx}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        cols = ["check", "n", "TP", "TN", "FP", "FN", "accuracy", "precision", "recall", "f1", "false_accept_rate", "false_reject_rate"]
        w.writerow(cols)
        for c in CHECK_ORDER:
            w.writerow([("" if isinstance(v, float) and math.isnan(v) else v) for v in (summary["per_check"][c][k] for k in cols)])
    with open(out_dir / f"summary{sfx}.json", "w", encoding="utf-8") as f:
        json.dump(clean(summary), f, indent=2)
    with open(out_dir / f"sample_records{sfx}.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            slim = {"sample_id": r["sample_id"], "scene_id": r["scene_id"], "scenario": r["scenario"],
                    "gt": r["gt"], "pred": r["pred"], "verdict": r["verdict"], "meas": r["meas"], "time_s": r.get("time_s")}
            if r.get("inspection"):
                slim["checks"] = {k: {kk: vv for kk, vv in v.items() if kk != "diagnostics"}
                                  for k, v in r["inspection"]["checks"].items()}
            f.write(json.dumps(clean(slim)) + "\n")
    plots.plot_checks({tag or "detectors": summary}, out_dir / f"metrics{sfx}.png")
