#!/usr/bin/env python3
"""Virtual Packaging Inspection Station - command-line interface.

Examples
    python main.py demo --defect label_skew
    python main.py gallery                   # pictures of all 5 jar types / 5 lid colours / 5 label colours
    python main.py variants                  # balanced test of all 125 variant combinations
    python main.py dataset --count-per-class 200
    python main.py evaluate --split test
    python main.py tune
    python main.py severity
    python main.py conditions
    python main.py simulate --items 200 --sweep
    python main.py train
    python main.py eval-ml
    python main.py eval-real --labels labels.csv --images-dir photos/
    python main.py real-prepare --src datasets_raw      # REAL photos: see README, section "Реальные датасеты"
    python main.py real-train
    python main.py real-predict --image my_jar.jpg --box 120,40,180,90
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import logging
import math
import shutil
import sys
from pathlib import Path

import cv2

from vision_station import plots
from vision_station.config import ConfigError, load_config
from vision_station.conveyor import MODES, build_items, run_sweep, simulate
from vision_station.detectors import inspect_object
from vision_station.evaluation import (assign_splits, classical_predictor, clean, evaluate_samples, format_comparison,
                                       threshold_curves,
                                       format_table, format_variant_breakdown, jar_dimensions, scenes_of_split, summarize,
                                       tune_thresholds, write_reports)
from vision_station.experiments import conditions_experiment, severity_experiment, variants_experiment, write_sweep
from vision_station.generator import ALL_SCENARIOS, SCENARIOS, generate_sample, iter_samples, scene_seed
from vision_station.visualization import failure_gallery, make_demo_panel, make_variant_galleries

log = logging.getLogger("station")
ROOT = Path(__file__).resolve().parent


def _imwrite(path, img) -> None:
    """cv2.imwrite silently fails on non-ASCII Windows paths (e.g. a Russian user name); this does not."""
    ok, buf = cv2.imencode(Path(str(path)).suffix or ".png", img)
    if not ok:
        raise OSError(f"Cannot write image {path}")
    buf.tofile(str(path))


# ----------------------------------------------------------------------------- helpers
def prepare_output(cfg: dict, args, name: str) -> Path:
    base = Path(args.out) if args.out else Path(cfg["paths"]["artifacts_dir"])
    if not base.is_absolute():
        base = ROOT / base
    out = base / name
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.config, out / "config_used.yaml")
    params = {"command": args.command, "version": cfg["app"]["version"], "seed": cfg["app"]["seed"],
              "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
              "args": {k: v for k, v in vars(args).items() if k != "func"}}
    with open(out / "run_params.json", "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2, default=str)
    return out


def _count(cfg, args) -> int:
    n = args.count_per_class if args.count_per_class else cfg["experiment"]["count_per_class"]
    if n < 1:
        raise ValueError("--count-per-class must be >= 1")
    return n


def _scenarios(args):
    return SCENARIOS + (("multi",) if getattr(args, "include_multi", False) else ())


def _split_samples(cfg, args, split):
    n = _count(cfg, args)
    scenes = scenes_of_split(n, cfg["experiment"]["train_validation_test_split"], cfg["app"]["seed"], split)
    if not scenes:
        raise ValueError(f"Split '{split}' is empty for count-per-class={n}; use a larger value or --split all")
    return scenes



def _thr_map(cfg, model=None) -> dict:
    """Decision thresholds each method really uses (the NN has its own, calibrated on the validation split)."""
    d = cfg["detectors"]
    cl = {"lid": d["lid_centering"]["max_offset_px"], "label": d["label_skew"]["max_angle_deg"]}
    out = {"OpenCV": cl, "hybrid": cl}
    if model is not None:
        out["neural network"] = {"lid": model.thr["offset_px"], "label": model.thr["angle_deg"]}
    return out


def _diagnostic_figures(cfg, out, results: dict, overrides=None, prefix: str = "", model=None) -> list[str]:
    """Threshold-trade-off figure and a gallery of the objects each method got wrong. `results` = {method: records}."""
    made = []
    curves = {m: threshold_curves(r) for m, r in results.items()}
    if any(curves.values()):
        plots.plot_threshold_sweep(curves, _thr_map(cfg, model), out / f"{prefix}thresholds.png")
        made.append(f"{prefix}thresholds.png")
    for m, recs in results.items():
        img, total = failure_gallery(cfg, recs, overrides)
        if img is not None:
            _imwrite(out / f"{prefix}failures_{m.replace(' ', '_')}.png", img)
            made.append(f"{prefix}failures_{m.replace(' ', '_')}.png")
        print(f"  {m}: {total} object(s) with at least one wrong check" + (f" -> see {prefix}failures_{m.replace(' ', '_')}.png" if total else ""))
    return made


# ----------------------------------------------------------------------------- commands
def cmd_demo(cfg, args):
    out = prepare_output(cfg, args, "demo")
    top, side, gt = generate_sample(cfg, args.defect, scene_seed(cfg["app"]["seed"], args.seed_index), sample_id=f"demo_{args.defect}")
    ins = inspect_object(top, side, cfg["detectors"])
    _imwrite(str(out / "top.png"), top)
    _imwrite(str(out / "side.png"), side)
    _imwrite(str(out / "demo_panel.png"), make_demo_panel(top, side, ins, gt))
    with open(out / "ground_truth.json", "w", encoding="utf-8") as f:
        json.dump(clean(gt), f, indent=2)
    with open(out / "inspection_result.json", "w", encoding="utf-8") as f:
        json.dump(clean(ins), f, indent=2)
    print(f"Scenario: {args.defect}   ground truth defects: {gt['defects'] or 'none'}")
    for name, c in ins["checks"].items():
        v = "" if c["measurement"] is None else f"  value={c['measurement']:.2f}"
        print(f"  {name:<15} {c['status']:<5}{v}  {c['reason']}")
    print(f"Verdict: {ins['verdict']}\nSaved to {out}")


def cmd_dataset(cfg, args):
    out = prepare_output(cfg, args, "dataset")
    n = _count(cfg, args)
    splits = assign_splits(n, cfg["experiment"]["train_validation_test_split"], cfg["app"]["seed"])
    scenarios = _scenarios(args)
    meta, counts = [], {"dev": 0, "val": 0, "test": 0}
    with open(out / "ground_truth.jsonl", "w", encoding="utf-8") as gtf:
        for i in range(n):
            for top, side, gt in iter_samples(cfg, [i], scenarios):
                sc = gt["scenario"]
                d = out / "images" / sc
                d.mkdir(parents=True, exist_ok=True)
                _imwrite(str(d / f"{gt['sample_id']}_top.png"), top)
                _imwrite(str(d / f"{gt['sample_id']}_side.png"), side)
                gt["split"] = splits[i]
                counts[splits[i]] += 1
                gtf.write(json.dumps(clean(gt)) + "\n")
                meta.append({"sample_id": gt["sample_id"], "scene_id": gt["scene_id"], "split": splits[i], "scenario": sc,
                             "defects": "|".join(gt["defects"]), "jar_type": gt["jar_type"], "lid_color": gt["lid_color"],
                             "label_color": gt["label_color"], "lid_present": int(gt["lid_present"]),
                             "lid_offset_px": gt["lid_offset_px"], "label_present": int(gt["label_present"]),
                             "label_skew_deg": gt["label_skew_deg"], "top": f"images/{sc}/{gt['sample_id']}_top.png",
                             "side": f"images/{sc}/{gt['sample_id']}_side.png"})
    with open(out / "metadata.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(meta[0].keys()))
        w.writeheader()
        w.writerows(meta)
    with open(out / "splits.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["scene_id_index", "split"])
        for i in range(n):
            w.writerow([i, splits[i]])
    print(f"Dataset: {len(meta)} samples ({n} scenes x {len(scenarios)} scenarios) -> {out}")
    print("Samples per split (split is by base scene, no leakage):", counts)


def _lang(cfg) -> str:
    return cfg["app"].get("language", "en")


def _model_candidates(cfg, args):
    base = Path(args.out) if args.out else ROOT / cfg["paths"]["artifacts_dir"]
    if not base.is_absolute():
        base = ROOT / base
    return [base / "train" / "model.pkl", base / "train" / "model.pt"]


def _find_model(cfg, args, required: bool):
    path = Path(args.model) if getattr(args, "model", None) else None
    if path is None:
        path = next((p for p in _model_candidates(cfg, args) if p.is_file()), None)
    if path is None or not path.is_file():
        if required:
            raise FileNotFoundError("No trained model found; run 'python main.py train' first or pass --model")
        return None
    from vision_station.ml import load_model
    return load_model(path)


def cmd_evaluate(cfg, args):
    out = prepare_output(cfg, args, "evaluate")
    scenes = _split_samples(cfg, args, args.split)
    scs = _scenarios(args)
    recs = evaluate_samples(iter_samples(cfg, scenes, scs), classical_predictor(cfg["detectors"]))
    summ = summarize(recs)
    write_reports(recs, summ, out)
    lang = _lang(cfg)
    print(format_table(summ, "classical detectors (OpenCV)" if lang == "en" else "классические детекторы (OpenCV)",
                       args.split, lang, legend=not args.no_legend))
    if args.variants:
        print("\n" + format_variant_breakdown(summ["by_variant"], lang, jar_dimensions(cfg)))
    model = _find_model(cfg, args, required=False)
    results = {"OpenCV": recs}
    if model is not None:
        from vision_station.ml import hybrid_predictor
        r_nn = evaluate_samples(iter_samples(cfg, scenes, scs), model.predict)
        r_hy = evaluate_samples(iter_samples(cfg, scenes, scs), hybrid_predictor(cfg, model))
        results.update({"neural network": r_nn, "hybrid": r_hy})
        sums = {k: summarize(v) for k, v in results.items()}
        print("\n" + format_comparison(sums, lang))
        plots.plot_checks(sums, out / "comparison.png")
    print("\nObjects with wrong decisions:")
    _diagnostic_figures(cfg, out, results, model=model)
    print(f"\nSaved to {out}")


def cmd_tune(cfg, args):
    out = prepare_output(cfg, args, "tune")
    pred_cfg = cfg["detectors"]
    val = evaluate_samples(iter_samples(cfg, _split_samples(cfg, args, "val"), SCENARIOS), classical_predictor(pred_cfg))
    tuned = tune_thresholds(val)
    print("Best thresholds on the VALIDATION split:")
    for k, v in tuned.items():
        print(f"  {k} = {v['value']}  (validation F1 = {v['f1']:.3f})")
    import copy
    d2 = copy.deepcopy(pred_cfg)
    if "lid_centering.max_offset_px" in tuned:
        d2["lid_centering"]["max_offset_px"] = tuned["lid_centering.max_offset_px"]["value"]
    if "label_skew.max_angle_deg" in tuned:
        d2["label_skew"]["max_angle_deg"] = tuned["label_skew.max_angle_deg"]["value"]
    test_scenes = _split_samples(cfg, args, "test")
    s_old = summarize(evaluate_samples(iter_samples(cfg, test_scenes, SCENARIOS), classical_predictor(pred_cfg)))
    s_new = summarize(evaluate_samples(iter_samples(cfg, test_scenes, SCENARIOS), classical_predictor(d2)))
    with open(out / "tuned_thresholds.json", "w", encoding="utf-8") as f:
        json.dump(clean({"tuned_on": "validation", "thresholds": tuned,
                         "test_f1_config": {c: m["f1"] for c, m in s_old["per_check"].items()},
                         "test_f1_tuned": {c: m["f1"] for c, m in s_new["per_check"].items()}}), f, indent=2)
    print("TEST F1 with config thresholds vs tuned thresholds:")
    for c in s_old["per_check"]:
        print(f"  {c:<15} {s_old['per_check'][c]['f1']:.3f} -> {s_new['per_check'][c]['f1']:.3f}")
    print(f"The config file is NOT modified. Saved to {out}")


def _predictors(cfg, args, with_hybrid: bool = False):
    """({method: predict}, {method: {"lid": px, "label": deg}}): every method with the thresholds it actually uses."""
    d = cfg["detectors"]
    cl = {"lid": d["lid_centering"]["max_offset_px"], "label": d["label_skew"]["max_angle_deg"]}
    preds, thr = {"OpenCV": classical_predictor(d)}, {"OpenCV": cl}
    if getattr(args, "nn", False):
        model = _find_model(cfg, args, required=True)
        preds["neural network"] = model.predict
        thr["neural network"] = {"lid": model.thr["offset_px"], "label": model.thr["angle_deg"]}
        if with_hybrid:
            from vision_station.ml import hybrid_predictor
            preds["hybrid"] = hybrid_predictor(cfg, model)
            thr["hybrid"] = cl
    return preds, thr


def cmd_severity(cfg, args):
    out = prepare_output(cfg, args, "severity")
    preds, thr = _predictors(cfg, args)
    res = severity_experiment(cfg, out, preds, thr)
    for m, r in res["results"].items():
        print(f"[{m}]")
        print("  Lid offset (px) -> detection rate:", {x["level"]: round(x["k"] / x["n"], 2) for x in r["lid"]})
        print("  Label skew (deg) -> detection rate:", {x["level"]: round(x["k"] / x["n"], 2) for x in r["label"]})
    print(f"Figures: severity.png (rate with 95% CI), measurements.png (measured vs true). Saved to {out}")


def cmd_conditions(cfg, args):
    out = prepare_output(cfg, args, "conditions")
    res = conditions_experiment(cfg, out, _predictors(cfg, args, with_hybrid=True)[0])
    f = lambda x: "   n/a" if (isinstance(x, float) and math.isnan(x)) else f"{x:8.3f}"
    for m, rows in res.items():
        print(f"\n[{m}]")
        print(f"{'factor':<14}{'value':<12}{'F1 lid':>8}{'F1 ctr':>8}{'F1 lab':>8}{'F1 skw':>8}{'FAR':>7}{'FRR':>7}")
        for r in rows:
            print(f"{r['factor']:<14}{str(r['value']):<12}{f(r['f1_lid_presence'])}{f(r['f1_lid_centering'])}"
                  f"{f(r['f1_label_presence'])}{f(r['f1_label_skew'])}{r['line_far']:7.2f}{r['line_frr']:7.2f}")
    print(f"\nFigure: conditions.png (heat map). Saved to {out}")


def cmd_simulate(cfg, args):
    out = prepare_output(cfg, args, "simulate")
    speed = args.speed or cfg["conveyor"]["default_speed_m_s"]
    if speed <= 0:
        raise ValueError("--speed must be > 0")
    if args.items < 1:
        raise ValueError("--items must be >= 1")
    items = build_items(cfg, args.items)
    names = {"immediate": "conveyor_without_compensation.json", "fixed_delay": "conveyor_fixed_delay.json",
             "compensated": "conveyor_with_compensation.json"}
    print(f"Speed {speed} m/s, {args.items} objects ({sum(i['gt_ng'] for i in items)} defective), "
          f"inspection errors: {sum(i['gt_ng'] != i['inspection_ng'] for i in items)}")
    logs = {}
    for m in cfg["conveyor"]["compensation_modes"]:
        res = simulate(cfg, items, speed, m)
        logs[m] = res["log"]
        with open(out / names[m], "w", encoding="utf-8") as f:
            json.dump(clean(res), f, indent=1)
        s = res["summary"]
        r = lambda x: "n/a" if x is None else f"{x:.3f}"
        print(f"  {m:<12} missed={r(s['missed_rejection_rate'])}  good removed={r(s['collateral_false_reject_rate'])}  "
              f"own-hit={r(s['own_command_in_time_rate'])}  mean timing err={r(s['mean_timing_error_s'])} s")
    tol = cfg["conveyor"]["timing_tolerance_s"]
    plots.plot_conveyor_timeline(logs, tol, out / "conveyor_timeline.png", speed=speed)
    plots.plot_timing_errors(logs, tol, out / "timing_errors.png", speed=speed)
    if args.sweep:
        summaries = run_sweep(cfg, items)
        write_sweep(summaries, out)
        print("Speed sweep (missed rejection rate):")
        for v in cfg["conveyor"]["speed_sweep_m_s"]:
            row = {s["mode"]: s["missed_rejection_rate"] for s in summaries if s["speed_m_s"] == v}
            print(f"  {v:<5} m/s  " + "  ".join(f"{m}={row[m]:.2f}" for m in row if row[m] is not None))
    print(f"Saved to {out}")


def cmd_train(cfg, args):
    from vision_station.ml import make_model
    from vision_station.ml_data import training_stream
    out = prepare_output(cfg, args, "train")
    backend = args.backend or cfg["ml"]["backend"]
    model = make_model(cfg, cfg["app"]["seed"], backend)
    n = args.scenes or (cfg["ml"]["sklearn_train_scenes"] if backend == "sklearn" else cfg["ml"]["train_scenes_per_epoch"])
    extra = "" if backend == "sklearn" else f", {args.epochs or cfg['ml']['epochs']} epochs"
    print(f"Training '{backend}' network: {n} synthetic scenes{' per epoch' if backend != 'sklearn' else ''}{extra} "
          f"(generated on the fly, with domain randomisation). This can take a few minutes ...")
    import time
    t0 = time.perf_counter()
    model.fit(lambda epoch, k: training_stream(cfg, epoch, k), scenes=args.scenes, epochs=args.epochs)
    train_s = time.perf_counter() - t0
    val_scenes = _split_samples(cfg, args, "val")
    tuned = model.calibrate(iter_samples(cfg, val_scenes, SCENARIOS))
    path = out / ("model.pkl" if backend == "sklearn" else "model.pt")
    model.save(path)
    recs = evaluate_samples(iter_samples(cfg, val_scenes, SCENARIOS), model.predict)
    summ = summarize(recs)
    print()
    print(format_table(summ, "neural network", "val", _lang(cfg), legend=not args.no_legend))
    print(f"\nThresholds calibrated on the validation split: offset > {model.thr['offset_px']:.2f} px, "
          f"|angle| > {model.thr['angle_deg']:.2f} deg")
    with open(out / "train_info.json", "w", encoding="utf-8") as f:
        json.dump(clean({"backend": backend, "scenes": n, "train_seconds": train_s, "thresholds": model.thr,
                         "tuned": tuned, "validation": summ}), f, indent=2)
    print(f"Training took {train_s:.0f} s. Model saved to {path}\nNext: python main.py eval-ml --hybrid")


def cmd_eval_ml(cfg, args):
    from vision_station.ml import hybrid_predictor
    from vision_station.ml_data import HARD_CONDITIONS
    out = prepare_output(cfg, args, "eval_ml")
    model = _find_model(cfg, args, required=True)
    scenes = _split_samples(cfg, args, args.split)
    sc = _scenarios(args)
    ov = HARD_CONDITIONS if args.hard else None
    samples = lambda: iter_samples(cfg, scenes, sc, variation_overrides=ov)
    lang = _lang(cfg)
    results = {"neural network": evaluate_samples(samples(), model.predict),
               "OpenCV": evaluate_samples(samples(), classical_predictor(cfg["detectors"]))}
    if args.hybrid:
        results["hybrid"] = evaluate_samples(samples(), hybrid_predictor(cfg, model))
    sums = {k: summarize(v) for k, v in results.items()}
    tag = " (HARD imaging conditions)" if args.hard else ""
    for k, r in results.items():
        write_reports(r, sums[k], out, k.replace(" ", "_"))
        print(format_table(sums[k], k + tag, args.split, lang, legend=(not args.no_legend and k == "neural network")))
        if args.variants:
            print("\n" + format_variant_breakdown(sums[k]["by_variant"], lang, jar_dimensions(cfg)))
        print()
    print(format_comparison(sums, lang))
    plots.plot_checks(sums, out / "comparison.png")
    print("\nObjects with wrong decisions:")
    _diagnostic_figures(cfg, out, results, ov, model=model)
    print(f"\nSaved to {out}")


def cmd_eval_real(cfg, args):
    from vision_station.real_data import evaluate_real
    out = prepare_output(cfg, args, "eval_real")
    model = None
    if args.model:
        from vision_station.ml import load_model
        model = load_model(Path(args.model))
    res = evaluate_real(cfg, Path(args.labels), Path(args.images_dir), model)
    with open(out / "real_metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "target", "n", "TP", "TN", "FP", "FN", "precision", "recall", "f1"])
        for m, rows in res.items():
            for r in rows:
                w.writerow([m, r["target"], r["n"], r["TP"], r["TN"], r["FP"], r["FN"]] +
                           ["" if math.isnan(r[k]) else round(r[k], 4) for k in ("precision", "recall", "f1")])
    for m, rows in res.items():
        print(f"[{m}]")
        for r in rows:
            f1 = "n/a" if math.isnan(r["f1"]) else f"{r['f1']:.3f}"
            print(f"  {r['target']:<15} n={r['n']:<4} TP={r['TP']} TN={r['TN']} FP={r['FP']} FN={r['FN']}  F1={f1}")
    print(f"Saved to {out}")



def cmd_gallery(cfg, args):
    out = prepare_output(cfg, args, "gallery")
    jars, colors = make_variant_galleries(cfg)
    _imwrite(out / "gallery_jars.png", jars)
    _imwrite(out / "gallery_colors.png", colors)
    g = cfg["generator"]
    print(f"Jar types ({len(g['jar_types'])}): " + ", ".join(f"{k} {v}" for k, v in jar_dimensions(cfg).items()))
    print(f"Lid colours ({len(g['lid_colors_bgr'])}): {', '.join(g['lid_colors_bgr'])}")
    print(f"Label colours ({len(g['label_colors_bgr'])}): {', '.join(g['label_colors_bgr'])}")
    print(f"Saved to {out}")


def cmd_variants(cfg, args):
    out = prepare_output(cfg, args, "variants")
    predictors = {"OpenCV": classical_predictor(cfg["detectors"])}
    if args.nn:
        model = _find_model(cfg, args, required=True)
        predictors["neural network"] = model.predict
    g = cfg["generator"]
    n_combo = len(g["jar_types"]) * len(g["lid_colors_bgr"]) * len(g["label_colors_bgr"])
    print(f"Full factorial: {len(g['jar_types'])} jars x {len(g['lid_colors_bgr'])} lid colours x {len(g['label_colors_bgr'])} label "
          f"colours = {n_combo} combinations x {len(SCENARIOS)} scenarios x {args.reps} repeat(s) = {n_combo * len(SCENARIOS) * args.reps} samples")
    res = variants_experiment(cfg, out, predictors, args.reps)
    lang = _lang(cfg)
    for name, summ in res.items():
        print("\n" + format_table(summ, name, "factorial", lang, legend=False))
        print("\n" + format_variant_breakdown(summ["by_variant"], lang, jar_dimensions(cfg)))
    print(f"\nSaved to {out}")


# ----------------------------------------------------------------------------- real-photo datasets
def _real_dir(cfg, args) -> Path:
    return prepare_output(cfg, args, "real")


def _split_csv(v):
    return [x.strip() for x in v.split(",") if x.strip()] if v else None


def cmd_real_prepare(cfg, args):
    from vision_station.real_prepare import format_prepare_report, prepare
    out = _real_dir(cfg, args)
    src = Path(args.src) if args.src else ROOT / "datasets_raw"
    rep = prepare(src, out, Path(args.catalog) if args.catalog else ROOT / "real_datasets.yaml",
                  max_per_class=args.max_per_class, only=_split_csv(args.only))
    print(format_prepare_report(rep))
    for d in rep.get("duplicate_examples", [])[:5]:
        print(f"  duplicate removed ({d['removed_split']}): {Path(d['removed']).name}  == {Path(d['kept']).name} ({d['kept_split']})")
    print(f"\nManifest: {out / 'manifest.csv'}")
    if rep.get("audit_montage"):
        print(f"CHECK THIS FIRST: {rep['audit_montage']}  (random crops of every dataset/role: do they show what the role says?)")
    print("Next: python main.py real-train")


def cmd_real_train(cfg, args):
    from vision_station.real_train import train_real
    out = _real_dir(cfg, args)
    tasks = ("lid", "label") if args.task == "both" else (args.task,)
    train_real(out, args.backend, tasks, _split_csv(args.sources), args.include_whole, cfg["app"]["seed"],
               args.epochs, _lang(cfg), legend=not args.no_legend)
    print(f"\nModels and real_metrics.json are in {out}")


def cmd_real_eval(cfg, args):
    from vision_station.real_train import eval_real_models
    out = _real_dir(cfg, args)
    tasks = ("lid", "label") if args.task == "both" else (args.task,)
    eval_real_models(out, args.split, tasks, _split_csv(args.sources), args.include_whole, _lang(cfg), legend=not args.no_legend)


def cmd_real_predict(cfg, args):
    from vision_station.real_prepare import imread, load_catalog
    from vision_station.real_train import predict_image
    out = _real_dir(cfg, args)
    img = imread(args.image)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {args.image}")
    box = None
    if args.box:
        try:
            box = tuple(float(v) for v in args.box.split(","))
            if len(box) != 4:
                raise ValueError
        except ValueError:
            raise ValueError("--box must be 'x,y,w,h' in pixels of the cap/label region")
    res = predict_image(out, img, box, load_catalog(ROOT / "real_datasets.yaml")["margins"])
    if not res:
        raise FileNotFoundError("No trained real-photo models found; run real-prepare and real-train first")
    bad = False
    for task, probs in res.items():
        best = max(probs, key=probs.get)
        bad |= best not in ("ok", "present")
        print(f"{task:<6} -> {best:<10} " + "  ".join(f"{c}={p:.2f}" for c, p in probs.items()))
    print("Verdict:", "NG" if bad else "OK", "(only for the tasks that have a trained model)")


# ----------------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)   # common options work before AND after the command
    S = argparse.SUPPRESS
    common.add_argument("--config", default=S, help="path to the YAML config")
    common.add_argument("--out", default=S, help="output base directory (default: paths.artifacts_dir)")
    common.add_argument("--seed", type=int, default=S, help="override app.seed")
    common.add_argument("-v", "--verbose", action="store_true", default=S)
    p = argparse.ArgumentParser(description="Virtual Packaging Inspection Station", parents=[common])
    p.set_defaults(config=str(ROOT / "config.yaml"), out=None, seed=None, verbose=False)
    sub = p.add_subparsers(dest="command", required=True)

    def add(name, func, help_):
        sp = sub.add_parser(name, help=help_, parents=[common])
        sp.set_defaults(func=func)
        return sp

    sp = add("demo", cmd_demo, "render one object and inspect it")
    sp.add_argument("--defect", default="none", choices=ALL_SCENARIOS)
    sp.add_argument("--index", dest="seed_index", type=int, default=0, help="base scene index")

    def counts(sp, split_default=None):
        sp.add_argument("--count-per-class", type=int, default=None, help="base scenes (default from config)")
        sp.add_argument("--include-multi", action="store_true", help="add combined-defect objects")
        if split_default:
            sp.add_argument("--split", choices=("dev", "val", "test", "all"), default=split_default)

    counts(add("dataset", cmd_dataset, "generate a labelled synthetic dataset"))
    sp = add("evaluate", cmd_evaluate, "metrics of the classical detectors (+ NN comparison if a model exists)")
    counts(sp, "test")
    sp.add_argument("--model", default=None, help="trained NN model; by default artifacts/train/model.* is used if present")
    sp.add_argument("--no-legend", action="store_true", help="do not print the metric explanations")
    sp.add_argument("--variants", action="store_true", help="also print quality per jar type / lid colour / label colour")
    counts(add("tune", cmd_tune, "tune thresholds on validation, report on test"))
    for name, func, h in (("severity", cmd_severity, "E2: detection rate and measurement accuracy vs defect magnitude"),
                          ("conditions", cmd_conditions, "E3: robustness to imaging conditions")):
        sp = add(name, func, h)
        sp.add_argument("--nn", action="store_true", help="also evaluate the trained neural network (and the hybrid)")
        sp.add_argument("--model", default=None)

    add("gallery", cmd_gallery, "pictures of all jar types, lid colours and label colours")
    sp = add("variants", cmd_variants, "E5: balanced test of every jar type x lid colour x label colour")
    sp.add_argument("--reps", type=int, default=2, help="repeats of the whole design")
    sp.add_argument("--nn", action="store_true", help="also evaluate the trained neural network")
    sp.add_argument("--model", default=None)
    sp = add("simulate", cmd_simulate, "E4: conveyor + timed rejection")
    sp.add_argument("--items", type=int, default=200)
    sp.add_argument("--speed", type=float, default=None, help="m/s (default from config)")
    sp.add_argument("--sweep", action="store_true", help="repeat for every speed in conveyor.speed_sweep_m_s")
    sp = add("train", cmd_train, "train the neural network on freshly generated synthetic scenes")
    counts(sp)
    sp.add_argument("--backend", choices=("sklearn", "torch"), default=None)
    sp.add_argument("--scenes", type=int, default=None, help="training scenes (per epoch for torch)")
    sp.add_argument("--epochs", type=int, default=None, help="torch only")
    sp.add_argument("--no-legend", action="store_true")
    sp = add("eval-ml", cmd_eval_ml, "compare the neural network with the classical detectors")
    counts(sp, "test")
    sp.add_argument("--model", default=None)
    sp.add_argument("--hybrid", action="store_true", help="also evaluate OpenCV + NN fallback on 'uncertain' cases")
    sp.add_argument("--variants", action="store_true", help="also print quality per jar type / lid colour / label colour")
    sp.add_argument("--hard", action="store_true", help="evaluate under hard imaging conditions (dim/bright light, noise, blur)")
    sp.add_argument("--no-legend", action="store_true")
    sp = add("eval-real", cmd_eval_real, "evaluate on real photos with a labels CSV")
    sp.add_argument("--labels", required=True)
    sp.add_argument("--images-dir", required=True)
    sp.add_argument("--model", default=None, help="optional trained NN model (.pkl / .pt)")

    sp = add("real-prepare", cmd_real_prepare, "convert downloaded REAL-photo datasets into labelled crops")
    sp.add_argument("--src", default=None, help="folder with the downloaded datasets (default: ./datasets_raw)")
    sp.add_argument("--catalog", default=None, help="dataset catalog (default: real_datasets.yaml)")
    sp.add_argument("--max-per-class", type=int, default=None, help="cap per dataset and role")
    sp.add_argument("--only", default=None, help="comma-separated dataset keys to process")
    for name, func, h in (("real-train", cmd_real_train, "train classifiers on the real crops"),
                          ("real-eval", cmd_real_eval, "evaluate trained real-photo models")):
        sp = add(name, func, h)
        sp.add_argument("--task", choices=("lid", "label", "both"), default="both")
        sp.add_argument("--sources", default=None, help="comma-separated dataset keys to use")
        sp.add_argument("--include-whole", action="store_true", help="also use whole-image samples (GoodsAD); see README warning")
        sp.add_argument("--no-legend", action="store_true")
        if name == "real-train":
            sp.add_argument("--backend", choices=("hog", "torch"), default="hog")
            sp.add_argument("--epochs", type=int, default=8, help="torch only")
        else:
            sp.add_argument("--split", choices=("val", "test"), default="test")
    sp = add("real-predict", cmd_real_predict, "classify one real photo with the trained models")
    sp.add_argument("--image", required=True)
    sp.add_argument("--box", default=None, help="x,y,w,h of the cap/label region in pixels (default: whole image)")
    return p


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):       # never crash on a console that cannot print Cyrillic
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s: %(message)s")
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    try:
        cfg = load_config(args.config)
        if args.seed is not None:
            cfg["app"]["seed"] = args.seed
        plots.configure(formats=cfg["app"].get("figure_formats"), lang=cfg["app"].get("language", "en"))
        args.func(cfg, args)
    except (ConfigError, ValueError, FileNotFoundError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
