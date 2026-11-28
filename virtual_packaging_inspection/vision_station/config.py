"""YAML configuration loading and validation (FR-01, FR-22)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised for any problem with the configuration; the message names the parameter."""


REQUIRED_SECTIONS = ("app", "paths", "image", "generator", "detectors", "conveyor", "experiment")


def _get(cfg: dict, dotted: str) -> Any:
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            raise ConfigError(f"Missing config parameter: '{dotted}'")
        node = node[part]
    return node


def _num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _check(cfg: dict, dotted: str, kind: str, cond=None, hint: str = "") -> None:
    v = _get(cfg, dotted)
    ok = True
    if kind == "int":
        ok = isinstance(v, int) and not isinstance(v, bool)
    elif kind == "num":
        ok = _num(v)
    elif kind == "str":
        ok = isinstance(v, str)
    elif kind == "range":  # [lo, hi] with lo <= hi
        ok = isinstance(v, (list, tuple)) and len(v) == 2 and all(_num(x) for x in v) and v[0] <= v[1]
    elif kind == "pair":  # two numbers, any order
        ok = isinstance(v, (list, tuple)) and len(v) == 2 and all(_num(x) for x in v)
    elif kind == "numlist":
        ok = isinstance(v, (list, tuple)) and len(v) > 0 and all(_num(x) for x in v)
    elif kind == "list3":
        ok = isinstance(v, (list, tuple)) and len(v) == 3 and all(_num(x) for x in v)
    if not ok:
        raise ConfigError(f"Config parameter '{dotted}' has an invalid type or shape (expected {kind}); got {v!r}")
    if cond is not None and not cond(v):
        raise ConfigError(f"Config parameter '{dotted}' is out of range ({hint}); got {v!r}")


def validate_config(cfg: dict) -> None:
    if not isinstance(cfg, dict):
        raise ConfigError("Config root must be a mapping")
    for sec in REQUIRED_SECTIONS:
        if sec not in cfg or not isinstance(cfg[sec], dict):
            raise ConfigError(f"Missing or invalid config section: '{sec}'")

    _check(cfg, "app.seed", "int")
    ff = cfg["app"].get("figure_formats", ["png"])
    if not isinstance(ff, list) or not set(ff) <= {"png", "svg", "pdf"}:
        raise ConfigError("Config parameter 'app.figure_formats' must be a list drawn from: png, svg, pdf")
    _check(cfg, "paths.artifacts_dir", "str")
    _check(cfg, "image.width", "int", lambda v: v >= 64, ">= 64 px")
    _check(cfg, "image.height", "int", lambda v: v >= 64, ">= 64 px")

    g = "generator."
    _check(cfg, g + "max_object_shift_px", "num", lambda v: v >= 0, ">= 0")
    _check(cfg, g + "background_gray", "num", lambda v: 0 <= v <= 255, "0..255")
    for key in ("body", "rim", "opening", "label_text"):
        _check(cfg, g + f"colors_bgr.{key}", "list3", lambda v: all(0 <= x <= 255 for x in v), "0..255")
    gen = cfg["generator"]
    for pal in ("lid_colors_bgr", "label_colors_bgr"):
        colors = _get(cfg, g + pal)
        if not isinstance(colors, dict) or not colors:
            raise ConfigError(f"Config parameter '{g}{pal}' must be a non-empty mapping name -> [B, G, R]")
        for name, c in colors.items():
            if not (isinstance(c, (list, tuple)) and len(c) == 3 and all(_num(x) and 0 <= x <= 255 for x in c)):
                raise ConfigError(f"Config parameter '{g}{pal}.{name}' must be [B, G, R] with values 0..255; got {c!r}")
    _check(cfg, g + "label_width_frac", "num", lambda v: 0 < v < 1, "0..1")
    _check(cfg, g + "label_height_frac", "num", lambda v: 0 < v < 1, "0..1")
    _check(cfg, g + "side.bottom_y_px", "num", lambda v: v > 0, "> 0")
    _check(cfg, g + "side.lid_height_px", "num", lambda v: v > 0, "> 0")
    _check(cfg, g + "lid_normal_offset_max_px", "num", lambda v: v >= 0, ">= 0")
    for lo, hi in (("lid_shift_min_px", "lid_shift_max_px"), ("label_skew_min_deg", "label_skew_max_deg")):
        _check(cfg, g + lo, "num", lambda v: v >= 0, ">= 0")
        _check(cfg, g + hi, "num", lambda v: v >= 0, ">= 0")
        if gen[lo] > gen[hi]:
            raise ConfigError(f"generator.{lo} must not exceed generator.{hi}")
    _check(cfg, g + "label_normal_skew_max_deg", "num", lambda v: v >= 0, ">= 0")
    _check(cfg, g + "illumination_range", "range", lambda v: v[0] > 0, "> 0")
    _check(cfg, g + "gradient_max_levels", "num", lambda v: v >= 0, ">= 0")
    _check(cfg, g + "blur_sigma_choices", "numlist", lambda v: all(x >= 0 for x in v), ">= 0")
    _check(cfg, g + "noise_std_range", "range", lambda v: v[0] >= 0, ">= 0")

    jars = _get(cfg, g + "jar_types")
    if not isinstance(jars, list) or not jars:
        raise ConfigError("Config parameter 'generator.jar_types' must be a non-empty list")
    W, H = cfg["image"]["width"], cfg["image"]["height"]
    shift, lid_h, bottom = gen["max_object_shift_px"], gen["side"]["lid_height_px"], gen["side"]["bottom_y_px"]
    names = set()
    for i, j in enumerate(jars):
        if not isinstance(j, dict) or not {"name", "radius_px", "height_px", "lid_ratio"} <= set(j):
            raise ConfigError(f"generator.jar_types[{i}] needs name, radius_px, height_px, lid_ratio")
        n = j["name"]
        if n in names:
            raise ConfigError(f"generator.jar_types: duplicate name '{n}'")
        names.add(n)
        for key in ("radius_px", "height_px", "lid_ratio"):
            if not _num(j[key]) or j[key] <= 0:
                raise ConfigError(f"generator.jar_types['{n}'].{key} must be a number > 0")
        if not 0.3 <= j["lid_ratio"] <= 0.9:
            raise ConfigError(f"generator.jar_types['{n}'].lid_ratio must be within 0.3..0.9")
        if j["radius_px"] * (1 - j["lid_ratio"]) < 6:
            raise ConfigError(f"generator.jar_types['{n}']: lid is almost as wide as the jar (needs room to be shifted)")
        if 2 * j["radius_px"] + 2 * shift > W or 2 * j["radius_px"] + 2 * shift > H:
            raise ConfigError(f"generator.jar_types['{n}'] does not fit into the {W}x{H} frame (jar width + shift)")
        if bottom + shift > H or bottom - j["height_px"] - lid_h - shift < 0:
            raise ConfigError(f"generator.jar_types['{n}'] does not fit into the frame in the side view "
                              f"(check height_px, side.bottom_y_px, side.lid_height_px)")

    d = "detectors."
    _check(cfg, d + "preprocess_blur_ksize", "int", lambda v: v >= 1 and v % 2 == 1, "odd integer")
    _check(cfg, d + "body.bg_contrast_frac", "num", lambda v: 0 < v < 1, "0..1")
    _check(cfg, d + "body.corner_patch_px", "int", lambda v: v >= 2, ">= 2")
    _check(cfg, d + "body.min_area_frac", "num", lambda v: 0 < v < 1, "0..1")
    _check(cfg, d + "lid_presence.min_color_dist_frac", "num", lambda v: 0 < v < 1, "0..1")
    _check(cfg, d + "lid_presence.annulus_frac", "range", lambda v: 0 < v[0] < v[1] <= 1, "0 < lo < hi <= 1")
    _check(cfg, d + "lid_presence.max_radius_frac", "num", lambda v: 0 < v <= 1, "0..1")
    _check(cfg, d + "lid_presence.min_area_frac", "num", lambda v: 0 < v < 1, "0..1")
    _check(cfg, d + "lid_presence.radius_ratio_range", "range", lambda v: 0 < v[0] < v[1], "0 < lo < hi")
    lo, hi = cfg["detectors"]["lid_presence"]["radius_ratio_range"]
    for j in jars:
        if not lo <= j["lid_ratio"] <= hi:
            raise ConfigError(f"generator.jar_types['{j['name']}'].lid_ratio={j['lid_ratio']} lies outside "
                              f"detectors.lid_presence.radius_ratio_range {[lo, hi]}: the detector would call it 'uncertain'")
    _check(cfg, d + "lid_centering.max_offset_px", "num", lambda v: v > 0, "> 0")
    _check(cfg, d + "side_body.bg_dist_frac", "num", lambda v: 0 < v < 1, "0..1")
    _check(cfg, d + "side_body.row_width_frac", "num", lambda v: 0 < v <= 1, "0..1")
    _check(cfg, d + "side_body.min_area_frac", "num", lambda v: 0 < v < 1, "0..1")
    _check(cfg, d + "label_presence.min_saturation", "num", lambda v: 0 <= v <= 255, "0..255")
    _check(cfg, d + "label_presence.min_value", "num", lambda v: 0 <= v <= 255, "0..255")
    _check(cfg, d + "label_presence.min_area_frac", "num", lambda v: 0 < v < 1, "0..1")
    _check(cfg, d + "label_presence.min_area_px", "num", lambda v: v > 0, "> 0")
    _check(cfg, d + "label_presence.morph_kernel", "int", lambda v: v >= 1, ">= 1")
    zr = _get(cfg, d + "label_presence.zone_roi")
    if not (isinstance(zr, (list, tuple)) and len(zr) == 4 and all(_num(x) for x in zr)):
        raise ConfigError("Config parameter 'detectors.label_presence.zone_roi' must be [x0, y0, x1, y1]")
    _check(cfg, d + "label_skew.max_angle_deg", "num", lambda v: v > 0, "> 0")

    c = "conveyor."
    for key in ("default_speed_m_s", "reference_speed_m_s", "item_pitch_m", "camera_to_reject_m", "timing_tolerance_s"):
        _check(cfg, c + key, "num", lambda v: v > 0, "> 0")
    for key in ("processing_delay_s", "actuator_delay_s", "processing_jitter_std_s", "actuator_jitter_std_s"):
        _check(cfg, c + key, "num", lambda v: v >= 0, ">= 0")
    _check(cfg, c + "defect_probability", "num", lambda v: 0 <= v <= 1, "0..1")
    _check(cfg, c + "speed_sweep_m_s", "numlist", lambda v: all(x > 0 for x in v), "all speeds must be > 0")
    src = _get(cfg, c + "processing_time_source")
    if src not in ("fixed", "measured"):
        raise ConfigError("conveyor.processing_time_source must be 'fixed' or 'measured'")
    modes = _get(cfg, c + "compensation_modes")
    valid = {"immediate", "fixed_delay", "compensated"}
    if not isinstance(modes, list) or not modes or not set(modes) <= valid:
        raise ConfigError(f"conveyor.compensation_modes must be a non-empty subset of {sorted(valid)}")

    _check(cfg, "experiment.train_validation_test_split", "list3",
           lambda v: all(x >= 0 for x in v) and abs(sum(v) - 1.0) < 1e-6, "non-negative and summing to 1")
    if "ml" in cfg:
        _check(cfg, "ml.image_size", "int", lambda v: v >= 32, ">= 32 px")
        for key in ("crop_top_scale", "crop_side_scale", "regression_scale_px", "regression_scale_rel", "regression_scale_deg"):
            _check(cfg, f"ml.{key}", "num", lambda v: v > 0, "> 0")
        _check(cfg, "ml.probability_threshold", "num", lambda v: 0 < v < 1, "0..1")
        _check(cfg, "ml.train_illumination_range", "range", lambda v: v[0] > 0, "> 0")
        _check(cfg, "ml.train_background_range", "range", lambda v: 0 <= v[0] and v[1] <= 255, "0..255")
        for key in ("sklearn_train_scenes", "train_scenes_per_epoch", "epochs", "batch_size", "max_iter"):
            _check(cfg, f"ml.{key}", "int", lambda v: v >= 1, ">= 1")
        if cfg["ml"]["backend"] not in ("sklearn", "torch"):
            raise ConfigError("ml.backend must be 'sklearn' or 'torch'")
    cpc = cfg["experiment"].get("count_per_class", 200)
    if not isinstance(cpc, int) or isinstance(cpc, bool) or cpc <= 0:
        raise ConfigError("experiment.count_per_class must be a positive integer")


def load_config(path: str | Path) -> dict:
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"Config file not found: {p}")
    try:
        with open(p, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {p}: {exc}") from exc
    validate_config(cfg)
    return cfg
