"""Neural-network defect detector trained on synthetic (and, later, real) images.

Design (both backends share it through ``BaseNN``):
  1. the jar is centred and rescaled by the classical ``find_body`` (``ml_data.crop_input``);
  2. per view the network predicts  (a) the probability that the part is ABSENT   (b) a MEASUREMENT:
        top  view -> lid offset in units of the jar radius (converted to px with the detected radius, so jars of
                     any width are handled)       side view -> label angle in degrees (signed)
  3. "defect" = measurement above a threshold; thresholds are CALIBRATED on the validation split (``calibrate``).

Backends: ``sklearn`` (MLP, no extra dependencies, covered by tests) and ``torch`` (CoordConv CNN, see ml_torch.py).
"""
from __future__ import annotations

import pickle
import time
from pathlib import Path

import numpy as np

from .evaluation import classical_predictor, evaluate_samples, tune_thresholds
from .ml_data import crop_input_ref, targets

__all__ = ["BaseNN", "SklearnNN", "make_model", "load_model", "hybrid_predictor"]


class _ConstantModel:
    """Fallback when a classification target has a single class in the training data."""
    def __init__(self, p: float):
        self.p = float(p)

    def predict_proba(self, X):
        return np.tile([1 - self.p, self.p], (len(X), 1))


class BaseNN:
    backend = "base"

    def __init__(self, cfg: dict, seed: int = 0):
        self.cfg, self.seed = cfg, seed
        self.thr = {"offset_px": float(cfg["detectors"]["lid_centering"]["max_offset_px"]),
                    "angle_deg": float(cfg["detectors"]["label_skew"]["max_angle_deg"])}

    # ----- provided by the backend
    def fit(self, stream, scenes: int | None = None, epochs: int | None = None):
        raise NotImplementedError

    def _raw_top(self, x: np.ndarray) -> tuple[float, float]:
        """-> (probability lid absent, lid offset as a fraction of the jar radius)"""
        raise NotImplementedError

    def _raw_side(self, x: np.ndarray) -> tuple[float, float]:
        """-> (probability label absent, signed label angle deg)"""
        raise NotImplementedError

    # ----- shared data handling
    def _collect(self, samples):
        xt, xs, T = [], [], []
        for top, side, gt in samples:
            xt.append(crop_input_ref(top, "top", self.cfg)[0])
            xs.append(crop_input_ref(side, "side", self.cfg)[0])
            T.append(targets(gt))
        if not xt:
            raise ValueError("No training samples")
        nan = float("nan")
        return (np.stack(xt), np.stack(xs),
                np.array([t["lid_absent"] for t in T]),
                np.array([nan if t["lid_offset_rel"] is None else t["lid_offset_rel"] for t in T], np.float64),
                np.array([t["label_absent"] for t in T]),
                np.array([nan if t["label_skew_deg"] is None else t["label_skew_deg"] for t in T], np.float64))

    # ----- prediction
    def predict_top(self, top_bgr) -> dict:
        x, radius = crop_input_ref(top_bgr, "top", self.cfg)
        p, off_rel = self._raw_top(x)
        if radius is None:                                    # jar not found: fall back to the frame-size scale
            radius = 0.35 * min(top_bgr.shape[:2])
        off = off_rel * radius                                # jar-relative -> pixels
        absent = p > self.cfg["ml"]["probability_threshold"]
        return {"lid_absent": bool(absent), "lid_off_center": bool((not absent) and off > self.thr["offset_px"]),
                "lid_offset_px": None if absent else float(off)}

    def predict_side(self, side_bgr) -> dict:
        p, ang = self._raw_side(crop_input_ref(side_bgr, "side", self.cfg)[0])
        absent = p > self.cfg["ml"]["probability_threshold"]
        return {"label_absent": bool(absent), "label_skew": bool((not absent) and abs(ang) > self.thr["angle_deg"]),
                "label_skew_deg": None if absent else float(ang)}

    def predict(self, top, side) -> dict:
        t0 = time.perf_counter()
        pt, ps = self.predict_top(top), self.predict_side(side)
        pred = {"lid_absent": pt["lid_absent"], "lid_off_center": pt["lid_off_center"],
                "label_absent": ps["label_absent"], "label_skew": ps["label_skew"]}
        return {"pred": pred, "verdict": "NG" if any(pred.values()) else "OK",
                "meas": {"lid_offset_px": pt["lid_offset_px"], "label_skew_deg": ps["label_skew_deg"]},
                "inspection": None, "time_s": time.perf_counter() - t0}

    def calibrate(self, samples) -> dict:
        """Choose the offset / angle thresholds that maximise F1 on VALIDATION samples."""
        tuned = tune_thresholds(evaluate_samples(samples, self.predict))
        if "lid_centering.max_offset_px" in tuned:
            self.thr["offset_px"] = tuned["lid_centering.max_offset_px"]["value"]
        if "label_skew.max_angle_deg" in tuned:
            self.thr["angle_deg"] = tuned["label_skew.max_angle_deg"]["value"]
        return tuned


class SklearnNN(BaseNN):
    backend = "sklearn"

    def __init__(self, cfg, seed=0):
        super().__init__(cfg, seed)
        self.m: dict = {}

    def _make(self, kind: str):
        from sklearn.neural_network import MLPClassifier, MLPRegressor
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        ml = self.cfg["ml"]
        cls = MLPClassifier if kind == "clf" else MLPRegressor
        return make_pipeline(StandardScaler(), cls(hidden_layer_sizes=tuple(ml["hidden_layers"]), max_iter=int(ml["max_iter"]),
                                                   early_stopping=True, random_state=self.seed))

    def _clf(self, X, y):
        y = np.asarray(y, int)
        if len(np.unique(y)) < 2:
            return _ConstantModel(float(y[0]) if len(y) else 0.0)
        return self._make("clf").fit(X, y)

    def fit(self, stream, scenes=None, epochs=None):
        ml = self.cfg["ml"]
        n = int(scenes or ml["sklearn_train_scenes"])
        xt, xs, a_t, off, a_s, ang = self._collect(stream(0, n))
        N = len(xt)
        xt, xs = xt.reshape(N, -1), xs.reshape(N, -1)
        self.m["clf_top"] = self._clf(xt, a_t)
        self.m["clf_side"] = self._clf(xs, a_s)
        self.m["reg_top"] = self._make("reg").fit(xt[~a_t], off[~a_t] / ml["regression_scale_rel"])
        self.m["reg_side"] = self._make("reg").fit(xs[~a_s], ang[~a_s] / ml["regression_scale_deg"])
        return self

    def _raw_top(self, x):
        v = x.reshape(1, -1)
        return (float(self.m["clf_top"].predict_proba(v)[0, 1]),
                max(0.0, float(self.m["reg_top"].predict(v)[0]) * self.cfg["ml"]["regression_scale_rel"]))

    def _raw_side(self, x):
        v = x.reshape(1, -1)
        return (float(self.m["clf_side"].predict_proba(v)[0, 1]),
                float(self.m["reg_side"].predict(v)[0]) * self.cfg["ml"]["regression_scale_deg"])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"backend": "sklearn", "cfg": self.cfg, "seed": self.seed, "thr": self.thr, "models": self.m}, f)

    @classmethod
    def load(cls, path: Path) -> "SklearnNN":
        with open(path, "rb") as f:   # pickle: only load model files you created yourself
            d = pickle.load(f)
        obj = cls(d["cfg"], d["seed"])
        obj.thr, obj.m = d["thr"], d["models"]
        return obj


def make_model(cfg: dict, seed: int = 0, backend: str | None = None) -> BaseNN:
    backend = backend or cfg["ml"]["backend"]
    if backend == "sklearn":
        return SklearnNN(cfg, seed)
    if backend == "torch":
        from .ml_torch import TorchCNN
        return TorchCNN(cfg, seed)
    raise ValueError(f"Unknown ml backend '{backend}' (use 'sklearn' or 'torch')")


def load_model(path: Path) -> BaseNN:
    """.pkl -> sklearn model, anything else (.pt) -> torch model."""
    path = Path(path)
    if path.suffix == ".pkl":
        return SklearnNN.load(path)
    from .ml_torch import TorchCNN
    return TorchCNN.load(path)


def hybrid_predictor(cfg: dict, model: BaseNN):
    """Classical detectors decide; where they report 'uncertain' the neural network takes over that view."""
    classical = classical_predictor(cfg["detectors"])

    def predict(top, side):
        t0 = time.perf_counter()
        base = classical(top, side)
        checks = base["inspection"]["checks"]
        pred, meas = dict(base["pred"]), dict(base["meas"])
        if checks["lid_presence"]["reason"].startswith("uncertain"):
            r = model.predict_top(top)
            pred.update(lid_absent=r["lid_absent"], lid_off_center=r["lid_off_center"])
            meas["lid_offset_px"] = r["lid_offset_px"]
        if checks["label_presence"]["reason"].startswith("uncertain"):
            r = model.predict_side(side)
            pred.update(label_absent=r["label_absent"], label_skew=r["label_skew"])
            meas["label_skew_deg"] = r["label_skew_deg"]
        return {"pred": pred, "verdict": "NG" if any(pred.values()) else "OK", "meas": meas,
                "inspection": base["inspection"], "time_s": time.perf_counter() - t0}
    return predict
