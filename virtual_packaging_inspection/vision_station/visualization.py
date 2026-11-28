"""Visual demo panel: both views with detection overlays, measurements and the verdict (FR-15)."""
from __future__ import annotations

import cv2
import numpy as np

GREEN, RED, BLUE, GRAY = (60, 160, 60), (50, 50, 220), (200, 100, 30), (90, 90, 90)


def _p(pt):
    return int(round(pt[0])), int(round(pt[1]))


def make_demo_panel(top, side, inspection: dict, gt: dict | None = None) -> np.ndarray:
    top, side = top.copy(), side.copy()
    checks = inspection["checks"]
    d = checks["lid_presence"]["diagnostics"] or checks["lid_centering"]["diagnostics"]
    if "body_center" in d:
        cv2.circle(top, _p(d["body_center"]), int(round(d["body_radius"])), GREEN, 1, cv2.LINE_AA)
        cv2.drawMarker(top, _p(d["body_center"]), GREEN, cv2.MARKER_CROSS, 12, 1, cv2.LINE_AA)
    if "lid_center" in d:
        cv2.circle(top, _p(d["lid_center"]), int(round(d["lid_radius"])), BLUE, 1, cv2.LINE_AA)
        cv2.drawMarker(top, _p(d["lid_center"]), BLUE, cv2.MARKER_TILTED_CROSS, 12, 1, cv2.LINE_AA)
    ld = checks["label_presence"]["diagnostics"]
    if "label_box" in ld:
        cv2.polylines(side, [np.round(np.array(ld["label_box"])).astype(np.int32)], True, BLUE, 1, cv2.LINE_AA)

    w = top.shape[1] + side.shape[1]
    view = np.hstack([top, side])
    cv2.putText(view, "TOP", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GRAY, 1, cv2.LINE_AA)
    cv2.putText(view, "SIDE", (top.shape[1] + 6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GRAY, 1, cv2.LINE_AA)

    verdict = inspection["verdict"]
    header = np.full((26, w, 3), 255, np.uint8)
    header[:] = (225, 240, 225) if verdict == "OK" else (225, 225, 245)
    cv2.putText(header, f"VERDICT: {verdict}", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, GREEN if verdict == "OK" else RED, 2, cv2.LINE_AA)
    if gt is not None:
        txt = "GT: " + (", ".join(gt["defects"]) or "none")
        if "jar_type" in gt:
            txt += f" | {gt['jar_type']}, lid {gt['lid_color']}, label {gt['label_color']}"
        cv2.putText(header, txt, (w // 2 - 120, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.4, GRAY, 1, cv2.LINE_AA)

    rows = []
    for name in ("lid_presence", "lid_centering", "label_presence", "label_skew"):
        c = checks[name]
        m = "" if c["measurement"] is None else f"  value={c['measurement']:.2f}"
        rows.append((f"{name:<15} {c['status']:<5}{m}  {c['reason']}", c["status"]))
    table = np.full((18 * len(rows) + 8, w, 3), 255, np.uint8)
    for k, (txt, st) in enumerate(rows):
        color = GREEN if st == "PASS" else (RED if st == "FAIL" else GRAY)
        cv2.putText(table, txt, (8, 18 + 18 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return np.vstack([header, view, table])


def _caption(img: np.ndarray, text: str) -> np.ndarray:
    bar = np.full((22, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, GRAY, 1, cv2.LINE_AA)
    return np.vstack([img, bar])


def make_variant_galleries(cfg: dict):
    """Two contact sheets: (1) the jar types, top + side; (2) lid colours (top view) and label colours (side view)."""
    from .generator import generate_sample
    g = cfg["generator"]
    calm = {"noise_std_range": [0.0, 0.0], "blur_sigma_choices": [0.0], "max_object_shift_px": 0}
    cols = []
    for j in g["jar_types"]:
        t, s, _ = generate_sample(cfg, "none", 7, variation_overrides={**calm, "force_jar": j["name"],
                                                                       "force_lid_color": "white", "force_label_color": "orange"})
        sm = lambda im: cv2.resize(im, (200, 200), interpolation=cv2.INTER_AREA)
        cols.append(_caption(np.vstack([sm(t), sm(s)]), f"{j['name']} {int(2 * j['radius_px'])}x{int(j['height_px'])}px"))
    jars = np.hstack(cols)
    tops, sides = [], []
    std = next((j["name"] for j in g["jar_types"] if j["name"] == "standard"), g["jar_types"][0]["name"])
    for name in g["lid_colors_bgr"]:
        t, _, _ = generate_sample(cfg, "none", 7, variation_overrides={**calm, "force_jar": std, "force_lid_color": name})
        tops.append(_caption(cv2.resize(t, (200, 200), interpolation=cv2.INTER_AREA), f"lid: {name}"))
    for name in g["label_colors_bgr"]:
        _, s, _ = generate_sample(cfg, "none", 7, variation_overrides={**calm, "force_jar": std, "force_label_color": name})
        sides.append(_caption(cv2.resize(s, (200, 200), interpolation=cv2.INTER_AREA), f"label: {name}"))
    colors = np.vstack([np.hstack(tops), np.hstack(sides)])
    return jars, colors


def _fmt(v, nd=1):
    return "n/a" if v is None else f"{v:.{nd}f}"


def failure_gallery(cfg: dict, records: list[dict], overrides: dict | None = None, max_items: int = 12, cols: int = 2):
    """Pictures of the objects a method got WRONG: both views (with the detector overlay when available),
    the truth, the answer and the measurements. Missed defects come first. Returns (image or None, total errors)."""
    from .evaluation import record_errors
    from .generator import generate_sample
    bad = [(r, record_errors(r)) for r in records]
    bad = [(r, e) for r, e in bad if e]
    bad.sort(key=lambda x: 0 if any(k == "FN" for _, k in x[1]) else 1)
    total = len(bad)
    if not total:
        return None, 0
    tiles = []
    for r, errs in bad[:max_items]:
        gt = r["gt"]
        ov = dict(overrides or {})
        ov.update(force_jar=gt["jar_type"], force_lid_color=gt["lid_color"], force_label_color=gt["label_color"])
        top, side, _ = generate_sample(cfg, gt["scenario"], gt["scene_id"], sample_id=gt["sample_id"], variation_overrides=ov)
        if r.get("inspection"):
            panel = make_demo_panel(top, side, r["inspection"], gt)
        else:                                               # neural network: no overlay, same layout
            w = top.shape[1] + side.shape[1]
            head = np.full((26, w, 3), 245, np.uint8)
            cv2.putText(head, f"ANSWER: {r['verdict']}", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, RED if r["verdict"] == "NG" else GREEN, 2, cv2.LINE_AA)
            table = np.full((80, w, 3), 255, np.uint8)
            from .evaluation import CHECK_ORDER, GT_KEY, applicable
            for k, c in enumerate(CHECK_ORDER):
                if not applicable(c, r["gt_flags"]):
                    txt, col = f"{c:<15} n/a", GRAY
                else:
                    g, p = r["gt_flags"][GT_KEY[c]], r["pred"][GT_KEY[c]]
                    txt = f"{c:<15} truth: {'defect' if g else 'ok':<7} answer: {'defect' if p else 'ok'}"
                    col = RED if g != p else GREEN
                cv2.putText(table, txt, (8, 18 + 18 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
            panel = np.vstack([head, np.hstack([top, side]), table])
        miss = any(k == "FN" for _, k in errs)
        cap = np.full((58, panel.shape[1], 3), (205, 205, 245) if miss else (200, 225, 250), np.uint8)
        tag = ", ".join(f"{'MISSED' if k == 'FN' else 'FALSE ALARM'}: {c}" for c, k in errs)
        cv2.putText(cap, tag[:78], (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 120), 1, cv2.LINE_AA)
        cv2.putText(cap, f"truth: {', '.join(gt['defects']) or 'none'} | lid {_fmt(gt['lid_offset_px'])} px, label {_fmt(gt['label_skew_deg'])} deg",
                    (6, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.42, GRAY, 1, cv2.LINE_AA)
        cv2.putText(cap, f"measured: lid {_fmt(r['meas'].get('lid_offset_px'))} px, label {_fmt(r['meas'].get('label_skew_deg'))} deg"
                         f" | {gt['jar_type']}, lid {gt['lid_color']}, label {gt['label_color']}", (6, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, GRAY, 1, cv2.LINE_AA)
        tiles.append(np.vstack([cap, panel]))
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    body = np.vstack(rows)
    title = np.full((30, body.shape[1], 3), 255, np.uint8)
    cv2.putText(title, f"Errors: {total} (showing {min(total, max_items)}, missed defects first)", (8, 21),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 2, cv2.LINE_AA)
    return np.vstack([title, body]), total
