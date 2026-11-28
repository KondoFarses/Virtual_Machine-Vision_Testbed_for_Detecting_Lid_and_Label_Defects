"""Synthetic top/side image generator with exact ground truth (FR-02..FR-06).

Every sample belongs to a *base scene* (identified by ``scene_seed``). The object shift, the imaging conditions
(illumination, gradient, blur, noise) and the VARIANT (jar type, lid colour, label colour) are drawn from the scene
seed only, so the same scene rendered in different scenarios differs only by the defect. Defect parameters are drawn
from a separate generator seeded by (scene seed, scenario).
"""
from __future__ import annotations

import math

import cv2
import numpy as np

SCENARIOS = ("none", "no_lid", "lid_off_center", "no_label", "label_skew")
DEFECT_SCENARIOS = SCENARIOS[1:]
ALL_SCENARIOS = SCENARIOS + ("multi",)   # "multi" = one lid defect + one label defect

_SH = 4
_F = 1 << _SH  # sub-pixel factor for anti-aliased drawing


def scene_seed(base_seed: int, index: int) -> int:
    return int(base_seed) * 1_000_003 + int(index)


# ----------------------------------------------------------------------------- drawing helpers
def _col(c):
    return tuple(int(v) for v in c)


def _circle(img, cx, cy, r, color, thickness=-1):
    cv2.circle(img, (int(round(cx * _F)), int(round(cy * _F))), int(round(r * _F)),
               _col(color), thickness, cv2.LINE_AA, _SH)


def _line(img, p1, p2, color, thickness=1):
    cv2.line(img, (int(round(p1[0] * _F)), int(round(p1[1] * _F))),
             (int(round(p2[0] * _F)), int(round(p2[1] * _F))), _col(color), thickness, cv2.LINE_AA, _SH)


def _poly(img, pts, color):
    p = np.round(np.asarray(pts, np.float64) * _F).astype(np.int32)
    cv2.fillPoly(img, [p], _col(color), cv2.LINE_AA, _SH)


def _rot_rect(cx, cy, w, h, deg, ox=0.0, oy=0.0):
    """Corners of a w x h rectangle rotated by `deg` (positive = clockwise on screen) around (cx, cy),
    with the rectangle itself offset by (ox, oy) in its own frame."""
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    out = []
    for dx, dy in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)):
        dx, dy = dx + ox, dy + oy
        out.append((cx + dx * c - dy * s, cy + dx * s + dy * c))
    return out


# ----------------------------------------------------------------------------- scenario logic
def _pick(options, key, forced, rng: np.random.Generator, what: str):
    """Draw one option (always consumes the same random numbers); a forced name overrides the draw."""
    i = int(rng.integers(len(options)))
    if forced is None:
        return options[i]
    names = [o[key] for o in options] if key else list(options)
    if forced not in names:
        raise ValueError(f"Unknown {what} '{forced}'; expected one of {names}")
    return options[names.index(forced)]


def _scenario_defects(scenario: str, rng: np.random.Generator) -> list[str]:
    if scenario == "none":
        return []
    if scenario in DEFECT_SCENARIOS:
        return [scenario]
    if scenario == "multi":
        lid = str(rng.choice(["no_lid", "lid_off_center"]))
        lab = str(rng.choice(["no_label", "label_skew"]))
        return [lid, lab]
    raise ValueError(f"Unknown scenario '{scenario}'; expected one of {ALL_SCENARIOS}")


def _sample_variations(rng: np.random.Generator, g: dict) -> dict:
    lo, hi = g["illumination_range"]
    nlo, nhi = g["noise_std_range"]
    gm = float(g["gradient_max_levels"])
    return {
        "illumination": float(rng.uniform(lo, hi)),
        "gradient": float(rng.uniform(-gm, gm)),
        "blur_sigma": float(rng.choice(g["blur_sigma_choices"])),
        "noise_std": float(rng.uniform(nlo, nhi)),
    }


def _apply_variations(img: np.ndarray, var: dict, rng: np.random.Generator) -> np.ndarray:
    out = img.astype(np.float32) * var["illumination"]
    w = out.shape[1]
    ramp = (np.linspace(-1.0, 1.0, w, dtype=np.float32) * var["gradient"])[None, :, None]
    out = np.clip(out + ramp, 0, 255)
    if var["blur_sigma"] > 0:
        out = cv2.GaussianBlur(out, (0, 0), var["blur_sigma"])
    if var["noise_std"] > 0:
        out = out + rng.normal(0.0, var["noise_std"], out.shape).astype(np.float32)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------- renderers
def _shade(color, k=0.82):
    return tuple(int(v * k) for v in color)


def _render_top(cfg, jar, lid_color, cx, cy, lid_present, lid_dx, lid_dy):
    g = cfg["generator"]
    W, H = cfg["image"]["width"], cfg["image"]["height"]
    col = g["colors_bgr"]
    R = jar["radius_px"]
    r = R * jar["lid_ratio"]
    edge = _shade(lid_color)
    img = np.full((H, W, 3), int(g["background_gray"]), np.uint8)
    _circle(img, cx, cy, R, col["body"])
    if lid_present:
        lx, ly = cx + lid_dx, cy + lid_dy
        _circle(img, lx, ly, r, lid_color)
        _circle(img, lx, ly, r, edge, 2)
        _circle(img, lx, ly, r * 0.22, edge)                  # centre dimple
        for k in range(24):                                   # ridges near the edge
            a = 2 * math.pi * k / 24
            _line(img, (lx + 0.86 * r * math.cos(a), ly + 0.86 * r * math.sin(a)),
                  (lx + 0.95 * r * math.cos(a), ly + 0.95 * r * math.sin(a)), edge, 1)
    else:
        _circle(img, cx, cy, R * 0.58, col["rim"])
        _circle(img, cx, cy, R * 0.47, col["opening"])
    return img


def _render_side(cfg, jar, lid_color, label_color, cx, cy_shift, lid_present, lid_dx, label_present, label_skew):
    g = cfg["generator"]
    W, H = cfg["image"]["width"], cfg["image"]["height"]
    col = g["colors_bgr"]
    lid_h = int(g["side"]["lid_height_px"])
    R = jar["radius_px"]
    lid_r = R * jar["lid_ratio"]
    bw, bh = int(round(2 * R)), int(round(jar["height_px"]))
    y1 = int(round(g["side"]["bottom_y_px"] + cy_shift))          # the jar stands on a fixed line
    y0 = y1 - bh
    cyb = y0 + bh / 2.0
    img = np.full((H, W, 3), int(g["background_gray"]), np.uint8)

    x0 = int(round(cx - bw / 2))
    xs = np.linspace(-1, 1, bw, dtype=np.float32)
    prof = 1.0 - 0.10 * xs ** 2                                   # simple cylinder shading
    region = np.clip(np.array(col["body"], np.float32)[None, None, :] * prof[None, :, None], 0, 255)
    img[y0:y0 + bh, x0:x0 + bw] = np.repeat(region, bh, axis=0).astype(np.uint8)
    cv2.rectangle(img, (x0, y0), (x0 + bw - 1, y0 + bh - 1), _col(col["opening"]), 1, cv2.LINE_AA)

    edge = _shade(lid_color)
    if lid_present:
        lx = cx + lid_dx
        cv2.rectangle(img, (int(round(lx - lid_r)), y0 - lid_h), (int(round(lx + lid_r)), y0), _col(lid_color), -1, cv2.LINE_AA)
        cv2.rectangle(img, (int(round(lx - lid_r)), y0 - lid_h), (int(round(lx + lid_r)), y0), _col(edge), 1, cv2.LINE_AA)
        for k in range(1, 14):
            xk = lx - lid_r + k * (2 * lid_r) / 14
            _line(img, (xk, y0 - lid_h + 3), (xk, y0 - 3), edge, 1)
    else:
        nw = 0.58 * R
        cv2.rectangle(img, (int(round(cx - nw)), y0 - int(lid_h * 0.6)), (int(round(cx + nw)), y0),
                      _col(col["rim"]), -1, cv2.LINE_AA)

    if label_present:
        lw, lh = g["label_width_frac"] * bw, g["label_height_frac"] * bh
        _poly(img, _rot_rect(cx, cyb, lw, lh, label_skew), label_color)
        for oy, wf in ((-0.26, 0.72), (0.0, 0.57), (0.26, 0.64)):    # "text" bars
            wb = wf * lw
            _poly(img, _rot_rect(cx, cyb, wb, max(3.0, 0.10 * lh), label_skew, ox=-(lw - wb) / 2 + 0.09 * lw, oy=oy * lh),
                  col["label_text"])
    return img


# ----------------------------------------------------------------------------- public API
def generate_sample(cfg: dict, scenario: str, scene_seed_value: int, sample_id: str | None = None,
                    severity: float | None = None, variation_overrides: dict | None = None):
    """Return ``(top_bgr, side_bgr, ground_truth)``.

    ``severity`` overrides the magnitude of the lid offset (px) / label skew (deg) of the defect
    (used by the severity-sweep experiment). ``variation_overrides`` replaces keys of the ``generator`` config
    section (used by the conditions experiment); the special keys ``force_jar``, ``force_lid_color`` and
    ``force_label_color`` pin the variant instead of drawing it at random.
    """
    if scenario not in ALL_SCENARIOS:
        raise ValueError(f"Unknown scenario '{scenario}'; expected one of {ALL_SCENARIOS}")
    g = dict(cfg["generator"])
    if variation_overrides:
        g.update(variation_overrides)
    cfg_l = dict(cfg)
    cfg_l["generator"] = g
    W, H = cfg["image"]["width"], cfg["image"]["height"]

    rng_s = np.random.default_rng([int(scene_seed_value), 1])
    smax = int(g["max_object_shift_px"])
    sx = int(rng_s.integers(-smax, smax + 1))
    sy = int(rng_s.integers(-smax, smax + 1))
    top_var = _sample_variations(rng_s, g)
    side_var = _sample_variations(rng_s, g)
    jars = g["jar_types"]
    jar = _pick(jars, "name", g.get("force_jar"), rng_s, "jar type")
    lid_name = _pick(list(g["lid_colors_bgr"]), None, g.get("force_lid_color"), rng_s, "lid colour")
    label_name = _pick(list(g["label_colors_bgr"]), None, g.get("force_label_color"), rng_s, "label colour")
    lid_color, label_color = g["lid_colors_bgr"][lid_name], g["label_colors_bgr"][label_name]

    rng_d = np.random.default_rng([int(scene_seed_value), 2, ALL_SCENARIOS.index(scenario)])
    defects = _scenario_defects(scenario, rng_d)

    lid_present = "no_lid" not in defects
    if "lid_off_center" in defects:
        mag = float(severity) if severity is not None else float(rng_d.uniform(g["lid_shift_min_px"], g["lid_shift_max_px"]))
    else:
        mag = float(rng_d.uniform(0.0, g["lid_normal_offset_max_px"]))
    phi = float(rng_d.uniform(0.0, 2 * math.pi))
    mag = max(0.0, min(mag, jar["radius_px"] * (1.0 - jar["lid_ratio"]) - 2.0))   # the lid never leaves the jar rim
    lid_dx, lid_dy = mag * math.cos(phi), mag * math.sin(phi)

    label_present = "no_label" not in defects
    if "label_skew" in defects:
        amag = float(severity) if severity is not None else float(rng_d.uniform(g["label_skew_min_deg"], g["label_skew_max_deg"]))
        skew = amag * float(rng_d.choice([-1.0, 1.0]))
    else:
        skew = float(rng_d.uniform(-g["label_normal_skew_max_deg"], g["label_normal_skew_max_deg"]))

    cx, cy = W / 2 + sx, H / 2 + sy
    top = _render_top(cfg_l, jar, lid_color, cx, cy, lid_present, lid_dx, lid_dy)
    side = _render_side(cfg_l, jar, lid_color, label_color, cx, sy, lid_present, lid_dx, label_present, skew)
    top = _apply_variations(top, top_var, np.random.default_rng([int(scene_seed_value), 3, 0]))
    side = _apply_variations(side, side_var, np.random.default_rng([int(scene_seed_value), 3, 1]))

    gt = {
        "sample_id": sample_id or f"{scenario}_{scene_seed_value}",
        "scene_id": int(scene_seed_value),
        "seed": int(scene_seed_value),
        "scenario": scenario,
        "defects": defects,
        "lid_present": lid_present,
        "lid_offset_px": round(mag, 4) if lid_present else None,
        "lid_offset_dx_px": round(lid_dx, 4) if lid_present else None,
        "lid_offset_dy_px": round(lid_dy, 4) if lid_present else None,
        "label_present": label_present,
        "label_skew_deg": round(skew, 4) if label_present else None,
        "jar_type": jar["name"],
        "jar_radius_px": jar["radius_px"],
        "jar_height_px": jar["height_px"],
        "lid_color": lid_name,
        "label_color": label_name,
        "object_shift_x_px": sx,
        "object_shift_y_px": sy,
        "top_variations": top_var,
        "side_variations": side_var,
    }
    return top, side, gt


def iter_samples(cfg: dict, scene_indices, scenarios=SCENARIOS, base_seed: int | None = None,
                 variation_overrides: dict | None = None):
    """Yield ``(top, side, gt)`` for every scene index x scenario."""
    base = cfg["app"]["seed"] if base_seed is None else base_seed
    for i in scene_indices:
        ss = scene_seed(base, i)
        for sc in scenarios:
            yield generate_sample(cfg, sc, ss, sample_id=f"{sc}_{int(i):05d}", variation_overrides=variation_overrides)
