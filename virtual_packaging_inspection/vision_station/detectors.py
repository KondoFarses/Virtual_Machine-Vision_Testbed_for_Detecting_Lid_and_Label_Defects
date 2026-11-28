"""Classical computer-vision detectors (OpenCV) for the four checks (FR-07..FR-12).

The detectors see only the two images and the detector configuration. Ground truth is never passed in.
Status values: PASS / FAIL / N/A. An uncertain measurement is reported as FAIL with reason "uncertain: ...".
"""
from __future__ import annotations

import math
import time

import cv2
import numpy as np

CHECK_ORDER = ("lid_presence", "lid_centering", "label_presence", "label_skew")


def _result(name, status, value=None, measurement=None, reason="", diagnostics=None) -> dict:
    return {"name": name, "status": status, "value": value, "measurement": measurement,
            "reason": reason, "diagnostics": diagnostics or {}}


def _gray_blur(img_bgr, ksize):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (ksize, ksize), 0)


def _largest_filled(mask):
    """Largest external contour of a binary mask -> (filled mask, area) or (None, 0)."""
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None, 0.0
    c = max(cnts, key=cv2.contourArea)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, [c], -1, 255, -1)
    return filled, float(cv2.contourArea(c))


def _centroid(filled):
    m = cv2.moments(filled, binaryImage=True)
    if m["m00"] <= 0:
        return None
    return m["m10"] / m["m00"], m["m01"] / m["m00"], m


# ----------------------------------------------------------------------------- top view
def find_body(top_bgr, dcfg):
    """Locate the jar body in the top view. Returns a dict or None."""
    k = dcfg["preprocess_blur_ksize"]
    bgr = cv2.GaussianBlur(top_bgr, (k, k), 0)
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    p = dcfg["body"]["corner_patch_px"]
    patches = [g[:p, :p], g[:p, -p:], g[-p:, :p], g[-p:, -p:]]
    bg = float(np.median(np.concatenate([x.ravel() for x in patches])))
    mask = (g < bg * (1.0 - dcfg["body"]["bg_contrast_frac"])).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    filled, area = _largest_filled(mask)
    if filled is None or area < dcfg["body"]["min_area_frac"] * h * w:
        return None
    cen = _centroid(filled)
    if cen is None:
        return None
    return {"gray": g, "bgr": bgr, "bg": bg, "mask": filled > 0, "area": area,
            "cx": cen[0], "cy": cen[1], "radius": math.sqrt(area / math.pi),
            "bbox": cv2.boundingRect(filled)}   # (x, y, w, h)


def body_color_distance(body, dcfg):
    """Per-pixel colour distance (Euclidean, B/G/R) from the bare body colour, plus the radial distance from the body centre.
    The bare body colour is the median colour of a ring close to the jar rim, where the lid never reaches.
    Returns (color_dist, radial_dist) or None when the reference ring is empty."""
    lp = dcfg["lid_presence"]
    g, R = body["gray"], body["radius"]
    h, w = g.shape
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.hypot(xx - body["cx"], yy - body["cy"])
    a0, a1 = lp["annulus_frac"]
    ring = (dist >= a0 * R) & (dist <= a1 * R) & body["mask"]
    if ring.sum() < 20:
        return None
    ref = np.median(body["bgr"][ring].astype(np.float32), axis=0)
    return np.linalg.norm(body["bgr"].astype(np.float32) - ref, axis=2), dist


def inspect_top_view(top_bgr, dcfg) -> dict:
    """Checks 1 and 2 (lid presence, lid centering) for any lid colour and any jar width."""
    body = find_body(top_bgr, dcfg)
    if body is None:
        return {"lid_presence": _result("lid_presence", "FAIL", None, None, "uncertain: jar body not found"),
                "lid_centering": _result("lid_centering", "N/A", None, None, "lid not confirmed")}
    lp = dcfg["lid_presence"]
    R = body["radius"]
    bd = body_color_distance(body, dcfg)
    if bd is None:
        return {"lid_presence": _result("lid_presence", "FAIL", None, None, "uncertain: reference ring empty"),
                "lid_centering": _result("lid_centering", "N/A", None, None, "lid not confirmed")}
    color_dist, dist = bd                                                      # works for ANY lid colour
    thr = lp["min_color_dist_frac"] * body["bg"]
    cand = ((color_dist > thr) & (dist <= lp["max_radius_frac"] * R)).astype(np.uint8) * 255
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    filled, area = _largest_filled(cand)

    diag = {"body_center": [body["cx"], body["cy"]], "body_radius": R}
    if filled is None or area < lp["min_area_frac"] * body["area"]:
        return {"lid_presence": _result("lid_presence", "FAIL", False, 0.0, "lid absent", diag),
                "lid_centering": _result("lid_centering", "N/A", None, None, "lid absent")}
    r_eq = math.sqrt(area / math.pi)
    ratio = r_eq / R
    lo, hi = lp["radius_ratio_range"]
    if not (lo <= ratio <= hi):
        diag["lid_radius_ratio"] = ratio
        return {"lid_presence": _result("lid_presence", "FAIL", None, ratio, "uncertain: implausible lid size", diag),
                "lid_centering": _result("lid_centering", "N/A", None, None, "lid not confirmed")}
    cen = _centroid(filled)
    lx, ly = cen[0], cen[1]
    offset = math.hypot(lx - body["cx"], ly - body["cy"])
    diag.update({"lid_center": [lx, ly], "lid_radius": r_eq, "lid_radius_ratio": ratio})
    ok = offset <= dcfg["lid_centering"]["max_offset_px"]
    return {"lid_presence": _result("lid_presence", "PASS", True, ratio, "", diag),
            "lid_centering": _result("lid_centering", "PASS" if ok else "FAIL", ok, offset,
                                     "" if ok else "lid offset above threshold", diag)}


# ----------------------------------------------------------------------------- side view
def find_side_body(side_bgr, dcfg):
    """Jar body in the side view, independent of lid / label colour.

    The jar is separated from the background by colour distance; the lid strip on top is narrower than the body,
    so only the rows that are (almost) as wide as the widest row are kept. Returns a dict with ``bbox`` = (x, y, w, h).
    """
    sb = dcfg["side_body"]
    k = dcfg["preprocess_blur_ksize"]
    cb = cv2.GaussianBlur(side_bgr, (k, k), 0)
    h, w = cb.shape[:2]
    p = dcfg["body"]["corner_patch_px"]
    corners = np.concatenate([c.reshape(-1, 3) for c in (cb[:p, :p], cb[:p, -p:], cb[-p:, :p], cb[-p:, -p:])])
    bg = np.median(corners, axis=0).astype(np.float32)
    dist = np.linalg.norm(cb.astype(np.float32) - bg, axis=2)
    mask = (dist > sb["bg_dist_frac"] * float(bg.mean())).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    filled, area = _largest_filled(mask)
    if filled is None or area < sb["min_area_frac"] * h * w:
        return None
    widths = (filled > 0).sum(axis=1)
    rows = np.where(widths >= sb["row_width_frac"] * widths.max())[0]
    y0, y1 = int(rows.min()), int(rows.max()) + 1
    cols = np.where((filled[y0:y1] > 0).any(axis=0))[0]
    x0, x1 = int(cols.min()), int(cols.max()) + 1
    bw, bh = x1 - x0, y1 - y0
    # sanity: a real jar fills most of its box; a thin strip (e.g. a saturated, washed-out frame) is "not found"
    if bw < 12 or bh < 12 or bw * bh < 0.5 * area:
        return None
    return {"bbox": (x0, y0, bw, bh), "bg": bg}


def inspect_side_view(side_bgr, dcfg) -> dict:
    """Checks 3 and 4 (label presence, label skew) for any label colour and any jar width / height."""
    lp = dcfg["label_presence"]
    body = find_side_body(side_bgr, dcfg)
    if body is None:
        return {"label_presence": _result("label_presence", "FAIL", None, None, "uncertain: jar body not found"),
                "label_skew": _result("label_skew", "N/A", None, None, "label not confirmed")}
    x, y, bw, bh = body["bbox"]
    ins = 2                                                           # stay clear of the jar outline
    k = dcfg["preprocess_blur_ksize"]
    roi = cv2.GaussianBlur(side_bgr, (k, k), 0)[y + ins:y + bh - ins, x + ins:x + bw - ins]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = ((hsv[..., 1] >= lp["min_saturation"]) & (hsv[..., 2] >= lp["min_value"])).astype(np.uint8) * 255
    kern = np.ones((lp["morph_kernel"],) * 2, np.uint8)
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, kern), cv2.MORPH_CLOSE, kern)
    filled, area = _largest_filled(mask)
    diag0 = {"jar_bbox": [x, y, bw, bh]}
    if filled is None or area < max(lp["min_area_px"], lp["min_area_frac"] * bw * bh):
        return {"label_presence": _result("label_presence", "FAIL", False, area, "label absent", diag0),
                "label_skew": _result("label_skew", "N/A", None, None, "label absent")}
    cen = _centroid(filled)
    if cen is None:
        return {"label_presence": _result("label_presence", "FAIL", None, area, "uncertain: label shape degenerate", diag0),
                "label_skew": _result("label_skew", "N/A", None, None, "label not confirmed")}
    cnts, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    box0 = cv2.boxPoints(cv2.minAreaRect(max(cnts, key=cv2.contourArea)))
    edge = box0[1] - box0[0]
    # angle of the minimum-area rectangle, reduced to the deviation from the nearest axis: unlike image moments
    # it stays reliable for almost square labels (narrow jars). Positive = clockwise on screen.
    theta = ((math.degrees(math.atan2(edge[1], edge[0])) + 45.0) % 90.0) - 45.0
    box = (box0 + np.array([x + ins, y + ins])).tolist()
    diag = dict(diag0, label_center=[cen[0] + x + ins, cen[1] + y + ins], label_area=area, label_box=box, label_angle_deg=theta)
    ok = abs(theta) <= dcfg["label_skew"]["max_angle_deg"]
    return {"label_presence": _result("label_presence", "PASS", True, area, "", diag),
            "label_skew": _result("label_skew", "PASS" if ok else "FAIL", ok, theta,
                                  "" if ok else "label angle above threshold", diag)}


# ----------------------------------------------------------------------------- decision
def decide(checks: dict) -> tuple[str, list[str]]:
    """OK only if no check failed (FR-13). Returns (verdict, reasons)."""
    reasons = [f"{n}: {checks[n]['reason'] or 'failed'}" for n in CHECK_ORDER if checks[n]["status"] == "FAIL"]
    return ("NG" if reasons else "OK"), reasons


def inspect_object(top_bgr, side_bgr, dcfg) -> dict:
    """Full inspection of one object. Inputs: two images and the detector config - nothing else."""
    t0 = time.perf_counter()
    checks = {}
    checks.update(inspect_top_view(top_bgr, dcfg))
    checks.update(inspect_side_view(side_bgr, dcfg))
    verdict, reasons = decide(checks)
    return {"checks": checks, "verdict": verdict, "reasons": reasons,
            "processing_time_s": time.perf_counter() - t0}
