"""Experiments E2 (defect size), E3 (imaging conditions), E4 (speed sweep), E5 (all variants) with CSV / figure output.

Every experiment accepts a dictionary of predictors ``{name: predict(top, side)}``, so the classical detectors, the
neural network and the hybrid can be compared on exactly the same images.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import cv2

from . import plots
from .evaluation import classical_predictor, clean, cross_breakdown, evaluate_samples, summarize
from .generator import SCENARIOS, generate_sample, iter_samples, scene_seed

SEVERITY_SCENE_OFFSET = 700_000


def safe_name(name: str) -> str:
    return name.replace(" ", "_")


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if (isinstance(v, float) and math.isnan(v)) else v) for k, v in r.items()})


def _imwrite(path: Path, img) -> None:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise OSError(f"Cannot write {path}")
    buf.tofile(str(path))


# ----------------------------------------------------------------------------- E2: defect size
def severity_experiment(cfg: dict, out_dir: Path, predictors: dict | None = None, thresholds: dict | None = None) -> dict:
    """Detection rate and measured-vs-true for growing lid offsets (px) and label skews (deg)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ex, base, d = cfg["experiment"], cfg["app"]["seed"], cfg["detectors"]
    n = ex["severity_samples_per_level"]
    predictors = predictors or {"OpenCV": classical_predictor(d)}
    res = {m: {"lid": [], "label": []} for m in predictors}
    meas = {m: {"offset": {"true": [], "meas": [], "jar": []}, "angle": {"true": [], "meas": [], "jar": []}} for m in predictors}
    plan = (("lid", "lid_off_center", ex["severity_levels_offset_px"], "lid_off_center", "lid_offset_px", "offset"),
            ("label", "label_skew", ex["severity_levels_skew_deg"], "label_skew", "label_skew_deg", "angle"))
    for key, scenario, levels, flag, mkey, kind in plan:
        for level in levels:
            hits = {m: 0 for m in predictors}
            for k in range(n):
                top, side, gt = generate_sample(cfg, scenario, scene_seed(base, SEVERITY_SCENE_OFFSET + k), severity=float(level))
                for m, pred in predictors.items():
                    out = pred(top, side)
                    hits[m] += int(out["pred"][flag])
                    mv, tv = out["meas"].get(mkey), gt["lid_offset_px" if kind == "offset" else "label_skew_deg"]
                    if mv is not None and tv is not None:
                        meas[m][kind]["true"].append(tv)
                        meas[m][kind]["meas"].append(mv)
                        meas[m][kind]["jar"].append(gt["jar_type"])
            for m in predictors:
                res[m][key].append({"level": level, "n": n, "k": hits[m]})
    rows = [{"method": m, "quantity": key, "level": r["level"], "n": r["n"], "detected": r["k"], "detection_rate": r["k"] / r["n"]}
            for m in predictors for key in ("lid", "label") for r in res[m][key]]
    _write_csv(out_dir / "severity.csv", rows)
    thr = thresholds or {"lid": d["lid_centering"]["max_offset_px"], "label": d["label_skew"]["max_angle_deg"]}
    plots.plot_severity(res, thr, out_dir / "severity.png")
    plots.plot_measurements(meas, thr, out_dir / "measurements.png", [j["name"] for j in cfg["generator"]["jar_types"]])
    return {"results": res, "measurements": meas, "thresholds": thr}


# ----------------------------------------------------------------------------- E3: imaging conditions
def conditions_experiment(cfg: dict, out_dir: Path, predictors: dict | None = None) -> dict:
    """One-factor-at-a-time sweep of noise, blur, illumination, gradient and object shift. Returns {method: rows}."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ex = cfg["experiment"]
    settings = [("baseline", "config", {})]
    settings += [("noise_std", s, {"noise_std_range": [s, s]}) for s in ex["condition_noise_std"]]
    settings += [("blur_sigma", b, {"blur_sigma_choices": [b]}) for b in ex["condition_blur_sigma"]]
    settings += [("illumination", f"{lo}-{hi}", {"illumination_range": [lo, hi]}) for lo, hi in ex["condition_illumination"]]
    settings += [("gradient", g, {"gradient_max_levels": g}) for g in ex["condition_gradient_levels"]]
    settings += [("shift_px", s, {"max_object_shift_px": s}) for s in ex["condition_shift_px"]]
    predictors = predictors or {"OpenCV": classical_predictor(cfg["detectors"])}
    scenes = range(ex["condition_scenes"])
    out = {m: [] for m in predictors}
    for factor, value, ov in settings:
        samples = list(iter_samples(cfg, scenes, SCENARIOS, variation_overrides=ov or None))   # same images for every method
        for m, pred in predictors.items():
            s = summarize(evaluate_samples(iter(samples), pred))
            row = {"factor": factor, "value": value, "n": s["n_samples"]}
            for c, mm in s["per_check"].items():
                row[f"f1_{c}"] = mm["f1"]
            row["line_far"] = s["line_level"]["false_accept_rate"]
            row["line_frr"] = s["line_level"]["false_reject_rate"]
            out[m].append(row)
    _write_csv(out_dir / "conditions.csv", [{"method": m, **r} for m, rows in out.items() for r in rows])
    plots.plot_conditions(out, out_dir / "conditions.png")
    return out


# ----------------------------------------------------------------------------- E4: speed sweep output
def write_sweep(summaries: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "speed_sweep.csv", [{k: ("" if v is None else v) for k, v in s.items()} for s in summaries])
    plots.plot_speed_sweep(summaries, out_dir / "speed_sweep.png")


# ----------------------------------------------------------------------------- E5: all variants
def variants_experiment(cfg: dict, out_dir: Path, predictors: dict | None = None, reps: int = 2, gallery: bool = True) -> dict:
    """Every jar type x lid colour x label colour x scenario, `reps` times (default config: 5x5x5x5x2 = 1250 samples).
    The design is balanced, so every variant group is evaluated on exactly the same number of samples."""
    import itertools

    from .visualization import failure_gallery
    out_dir.mkdir(parents=True, exist_ok=True)
    g, base = cfg["generator"], cfg["app"]["seed"]
    predictors = predictors or {"OpenCV": classical_predictor(cfg["detectors"])}
    combos = list(itertools.product([j["name"] for j in g["jar_types"]], g["lid_colors_bgr"], g["label_colors_bgr"]))

    def samples():
        for r in range(reps):
            for i, (jar, lid, lab) in enumerate(combos):
                for sc in SCENARIOS:
                    yield generate_sample(cfg, sc, scene_seed(base, 900_000 + r * 1000 + i), sample_id=f"{sc}_{r}_{i}",
                                          variation_overrides={"force_jar": jar, "force_lid_color": lid, "force_label_color": lab})
    results = {}
    for name, pred in predictors.items():
        recs = evaluate_samples(samples(), pred)
        results[name] = summarize(recs)
        cl, cb = cross_breakdown(recs, "jar_type", "lid_color"), cross_breakdown(recs, "jar_type", "label_color")
        plots.plot_variant_heatmaps(cl, cb, results[name]["by_variant"], out_dir / f"variants_{safe_name(name)}.png", method=name)
        if gallery:
            img, total = failure_gallery(cfg, recs)
            if img is not None:
                _imwrite(out_dir / f"failures_{safe_name(name)}.png", img)
            results[name]["n_failures"] = total
    rows = [{"method": name, "group": key, "variant": gname, **st}
            for name, summ in results.items() for key, groups in summ["by_variant"].items() for gname, st in groups.items()]
    _write_csv(out_dir / "variants.csv", rows)
    with open(out_dir / "variants_summary.json", "w", encoding="utf-8") as f:
        json.dump(clean({n: {"n_samples": s_["n_samples"], "per_check": s_["per_check"], "line_level": s_["line_level"],
                             "by_variant": s_["by_variant"]} for n, s_ in results.items()}), f, indent=2)
    if len(results) > 1:
        plots.plot_checks(results, out_dir / "variants_comparison.png")
    return results
