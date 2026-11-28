"""Data pipeline shared by both NN backends.

* ``crop_input``      - centre the jar (found by the classical ``find_body``) and rescale it, so the network
                        sees the lid offset / label angle as a *relative* position instead of having to find the jar.
* ``training_stream`` - endless synthetic training data generated on the fly: new scenes every epoch, continuous
                        defect magnitudes (0..max) and strong domain randomisation (light, noise, blur, colours).

Training scene seeds start at TRAIN_SEED_OFFSET, far away from the seeds used for validation / test scenes
(0..count_per_class-1), so the network never sees an evaluation scene.
"""
from __future__ import annotations

import cv2
import numpy as np

from .detectors import body_color_distance, find_body, find_side_body
from .generator import generate_sample, scene_seed

TRAIN_SCENARIOS = ("none", "no_lid", "lid_off_center", "no_label", "label_skew", "multi")
TRAIN_WEIGHTS = np.array([0.20, 0.12, 0.22, 0.12, 0.22, 0.12])
TRAIN_SEED_OFFSET = 10_000_000

# Hard imaging conditions used by `eval-ml --hard` (wider than anything in the default generator config).
HARD_CONDITIONS = {"illumination_range": [0.6, 1.4], "noise_std_range": [0.0, 8.0], "blur_sigma_choices": [0.0, 1.0, 2.0]}


def _square_crop(src: np.ndarray, cx: float, cy: float, side: float) -> np.ndarray:
    n = max(int(round(side)), 16)
    M = np.array([[1.0, 0.0, n / 2.0 - cx], [0.0, 1.0, n / 2.0 - cy]], np.float32)
    return cv2.warpAffine(src, M, (n, n), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def crop_input_ref(img_bgr: np.ndarray, view: str, cfg: dict):
    """Network input (size x size float32 in [0, 1]) and the jar radius in px (None if the jar was not found).

    The jar is centred and rescaled first, so jars of any width look alike. The channel is colour-invariant:
      top  view -> distance of every pixel from the BARE BODY colour (the lid is bright whatever its colour, the body is dark)
      side view -> HSV saturation (the label is the only coloured object on the body, whatever its colour)
    The whole-frame grey picture is the fallback when no jar is found.
    """
    ml, det = cfg["ml"], cfg["detectors"]
    size, h, w = int(ml["image_size"]), img_bgr.shape[0], img_bgr.shape[1]
    ref = None
    if view == "top":
        body = find_body(img_bgr, det)
        bd = body_color_distance(body, det) if body is not None else None
        if body is not None and bd is not None:
            m = np.clip(bd[0] / (0.6 * body["bg"]), 0.0, 1.0).astype(np.float32)
            m[~body["mask"]] = 0.0                                              # outside the jar: nothing
            crop = _square_crop(m, body["cx"], body["cy"], ml["crop_top_scale"] * body["radius"])
            ref = body["radius"]
        else:
            crop = _square_crop(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0, w / 2.0, h / 2.0, float(max(h, w)))
        return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32), ref
    body = find_side_body(img_bgr, det)
    if body is not None:
        x, y, bw, bh = body["bbox"]
        crop = _square_crop(img_bgr, x + bw / 2.0, y + bh / 2.0, ml["crop_side_scale"] * max(bw, bh))
    else:
        crop = _square_crop(img_bgr, w / 2.0, h / 2.0, float(max(h, w)))
    sat = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[..., 1]
    return cv2.resize(sat, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0, None


def crop_input(img_bgr: np.ndarray, view: str, cfg: dict) -> np.ndarray:
    return crop_input_ref(img_bgr, view, cfg)[0]


def targets(gt: dict) -> dict:
    """Training targets from the ground truth. Regression targets are None where they do not apply."""
    d = set(gt["defects"])
    off = gt["lid_offset_px"]
    return {"lid_absent": "no_lid" in d, "label_absent": "no_label" in d,
            "lid_offset_rel": None if off is None else off / gt["jar_radius_px"],     # in units of the jar radius
            "lid_offset_px": off, "label_skew_deg": gt["label_skew_deg"]}


def training_overrides(rng: np.random.Generator, cfg: dict) -> dict:
    """Domain randomisation: lighting, noise, blur, background and object colours."""
    ml, gen = cfg["ml"], cfg["generator"]
    j = float(ml["train_color_jitter"])

    def jit(c, amount):
        base = rng.uniform(-amount, amount)
        return [int(np.clip(v + base + rng.uniform(-amount / 3, amount / 3), 0, 255)) for v in c]

    colors = dict(gen["colors_bgr"])
    colors["body"] = jit(colors["body"], j)
    lids = {k: jit(v, j) for k, v in gen["lid_colors_bgr"].items()}        # every palette colour wiggles a little
    labels = {k: jit(v, j * 2) for k, v in gen["label_colors_bgr"].items()}
    return {
        "illumination_range": list(ml["train_illumination_range"]),
        "noise_std_range": [0.0, float(ml["train_noise_std_max"])],
        "blur_sigma_choices": list(ml["train_blur_sigma_choices"]),
        "gradient_max_levels": float(cfg["generator"]["gradient_max_levels"]) * 2,
        "background_gray": int(rng.integers(ml["train_background_range"][0], ml["train_background_range"][1] + 1)),
        "colors_bgr": colors,
        "lid_colors_bgr": lids,
        "label_colors_bgr": labels,
    }


def training_stream(cfg: dict, epoch: int, n_scenes: int):
    """Yield (top, side, gt) for `n_scenes` fresh synthetic scenes. Different `epoch` -> different scenes."""
    ml, base = cfg["ml"], cfg["app"]["seed"]
    rng = np.random.default_rng([int(base), 777, int(epoch)])
    probs = TRAIN_WEIGHTS / TRAIN_WEIGHTS.sum()
    for i in range(n_scenes):
        scenario = TRAIN_SCENARIOS[int(rng.choice(len(TRAIN_SCENARIOS), p=probs))]
        severity = None
        if scenario == "lid_off_center":
            severity = float(rng.uniform(0.0, ml["regression_scale_px"]))
        elif scenario == "label_skew":
            severity = float(rng.uniform(0.0, ml["regression_scale_deg"]))
        seed = scene_seed(base, TRAIN_SEED_OFFSET + int(epoch) * 100_000 + i)
        yield generate_sample(cfg, scenario, seed, sample_id=f"train_{epoch}_{i}", severity=severity,
                              variation_overrides=training_overrides(rng, cfg))
