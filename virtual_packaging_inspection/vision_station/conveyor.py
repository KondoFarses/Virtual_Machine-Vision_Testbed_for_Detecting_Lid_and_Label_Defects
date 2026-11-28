"""Conveyor, object tracking and timed rejection in virtual time (FR-18, FR-19).

Three reject controllers are compared on the SAME sequence of objects, inspection results and random delays:

* ``immediate``    - the command is sent as soon as the decision is ready (the baseline from the technical spec).
* ``fixed_delay``  - the command is sent at a fixed time after capture, tuned for ``reference_speed_m_s``.
                     It does not know the real belt speed (a typical un-compensated line).
* ``compensated``  - the command time is computed from the belt speed, the distance to the pusher and the
                     nominal actuator delay: ``t_command = t_target - actuator_delay``.

An object is physically removed when ANY actuation lands within ``timing_tolerance_s`` of the moment the
object passes the pusher. That also captures collateral hits (a late/early command removes a neighbour).
"""
from __future__ import annotations

import heapq
import time

import numpy as np

from .evaluation import classical_predictor
from .generator import DEFECT_SCENARIOS, generate_sample, scene_seed

MODES = ("immediate", "fixed_delay", "compensated")


def build_items(cfg: dict, n_items: int, seed: int | None = None, predictor=None) -> list[dict]:
    """Generate objects, inspect them with the detectors and pre-draw random delays (shared by all modes)."""
    seed = cfg["app"]["seed"] if seed is None else seed
    cc = cfg["conveyor"]
    predictor = predictor or classical_predictor(cfg["detectors"])
    rng = np.random.default_rng([int(seed), 4242])
    defective = rng.random(n_items) < cc["defect_probability"]
    kinds = rng.integers(0, len(DEFECT_SCENARIOS), n_items)
    proc_z = rng.normal(0.0, 1.0, n_items)
    act_z = rng.normal(0.0, 1.0, n_items)
    items = []
    for i in range(n_items):
        scenario = DEFECT_SCENARIOS[int(kinds[i])] if defective[i] else "none"
        top, side, gt = generate_sample(cfg, scenario, scene_seed(seed, 500_000 + i), sample_id=f"obj_{i:05d}")
        t0 = time.perf_counter()
        out = predictor(top, side)
        measured = time.perf_counter() - t0
        items.append({"item_id": i, "scenario": scenario, "gt_ng": bool(gt["defects"]),
                      "inspection_ng": out["verdict"] == "NG", "measured_time_s": measured,
                      "proc_z": float(proc_z[i]), "act_z": float(act_z[i])})
    return items


def simulate(cfg: dict, items: list[dict], speed_m_s: float, mode: str) -> dict:
    """Run one controller mode over prepared items. Returns {"log": [...], "summary": {...}}."""
    if mode not in MODES:
        raise ValueError(f"Unknown mode '{mode}'; expected one of {MODES}")
    if speed_m_s <= 0:
        raise ValueError("Conveyor speed must be > 0")
    cc = cfg["conveyor"]
    v, pitch, L = speed_m_s, cc["item_pitch_m"], cc["camera_to_reject_m"]
    tau_p, tau_a, tol = cc["processing_delay_s"], cc["actuator_delay_s"], cc["timing_tolerance_s"]
    v_ref = cc["reference_speed_m_s"]
    n = len(items)

    log = []
    events: list[tuple[float, int]] = []          # priority queue of (t_actual, item_id)
    for it in items:
        i = it["item_id"]
        t_cap = i * pitch / v
        if cc["processing_time_source"] == "measured":
            proc = it["measured_time_s"]
        else:
            proc = max(0.0, tau_p + cc["processing_jitter_std_s"] * it["proc_z"])
        t_dec = t_cap + proc
        t_target = t_cap + L / v
        entry = {"item_id": i, "scenario": it["scenario"], "gt_ng": it["gt_ng"], "inspection_ng": it["inspection_ng"],
                 "mode": mode, "t_capture": t_cap, "t_decision": t_dec, "t_target": t_target,
                 "t_command": None, "t_actual": None, "timing_error": None,
                 "own_hit": False, "removed": False, "hit_item_id": None}
        if it["inspection_ng"]:
            if mode == "immediate":
                t_cmd = t_dec
            elif mode == "fixed_delay":
                t_cmd = max(t_cap + L / v_ref - tau_a, t_dec)
            else:
                t_cmd = max(t_target - tau_a, t_dec)
            act = max(0.0, tau_a + cc["actuator_jitter_std_s"] * it["act_z"])
            t_act = t_cmd + act
            entry.update(t_command=t_cmd, t_actual=t_act, timing_error=abs(t_act - t_target))
            heapq.heappush(events, (t_act, i))
        log.append(entry)

    while events:                                   # actuation events in time order
        t_act, i = heapq.heappop(events)
        j = int(round((t_act - L / v) * v / pitch))
        j = min(max(j, 0), n - 1)
        if abs(t_act - log[j]["t_target"]) <= tol:
            log[j]["removed"] = True
            log[j]["hit_item_id"] = i
            if j == i:
                log[i]["own_hit"] = True

    defective = [e for e in log if e["gt_ng"]]
    good = [e for e in log if not e["gt_ng"]]
    cmds = [e for e in log if e["t_command"] is not None]
    errs = [e["timing_error"] for e in cmds]
    summary = {
        "mode": mode, "speed_m_s": v, "n_items": n, "n_defective": len(defective), "n_good": len(good),
        "n_commands": len(cmds),
        "missed_rejection_rate": (sum(not e["removed"] for e in defective) / len(defective)) if defective else None,
        "collateral_false_reject_rate": (sum(e["removed"] for e in good) / len(good)) if good else None,
        "own_command_in_time_rate": (sum(e["own_hit"] for e in cmds) / len(cmds)) if cmds else None,
        "mean_timing_error_s": float(np.mean(errs)) if errs else None,
        "p95_timing_error_s": float(np.percentile(errs, 95)) if errs else None,
        "late_commands": sum(e["t_command"] > e["t_target"] - tau_a + 1e-9 for e in cmds) if mode == "compensated" else None,
    }
    return {"log": log, "summary": summary}


def run_sweep(cfg: dict, items: list[dict], speeds=None, modes=None) -> list[dict]:
    speeds = speeds or cfg["conveyor"]["speed_sweep_m_s"]
    modes = modes or cfg["conveyor"]["compensation_modes"]
    return [simulate(cfg, items, v, m)["summary"] for v in speeds for m in modes]
