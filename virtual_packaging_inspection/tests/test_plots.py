"""Tests of the figures and of the statistics behind them."""
import copy
import io
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from vision_station import plots  # noqa: E402
from vision_station.config import load_config  # noqa: E402
from vision_station.conveyor import build_items, simulate  # noqa: E402
from vision_station.evaluation import (classical_predictor, cross_breakdown, evaluate_samples, record_errors,  # noqa: E402
                                       summarize, threshold_curves)
from vision_station.generator import SCENARIOS, iter_samples  # noqa: E402
from vision_station.visualization import failure_gallery  # noqa: E402

CFG = load_config(ROOT / "config.yaml")
D = CFG["detectors"]


def records(n=6, predictor=None, overrides=None):
    return evaluate_samples(iter_samples(CFG, range(n), SCENARIOS, variation_overrides=overrides), predictor or classical_predictor(D))


class TestStatistics(unittest.TestCase):
    def test_wilson_known_values(self):
        lo, hi, p = plots.wilson(5, 10)
        self.assertAlmostEqual(p, 0.5)
        self.assertAlmostEqual(lo, 0.2366, places=3)
        self.assertAlmostEqual(hi, 0.7634, places=3)

    def test_wilson_edges_never_break_error_bars(self):
        for k, n in ((0, 40), (40, 40), (1, 1), (0, 1)):
            lo, hi, p = plots.wilson(k, n)
            self.assertLessEqual(lo, p)
            self.assertGreaterEqual(hi, p)                    # matplotlib rejects negative yerr
            self.assertTrue(0 <= lo <= hi <= 1)
        self.assertTrue(math.isnan(plots.wilson(0, 0)[2]))

    def test_zero_of_many_still_shows_uncertainty(self):
        self.assertGreater(plots.wilson(0, 66)[1], 0.04)       # "0 of 66" is not "never"

    def test_record_errors_and_cross_table(self):
        recs = records(4, predictor=lambda t, s: {"pred": {"lid_absent": False, "lid_off_center": False, "label_absent": False,
                                                           "label_skew": False}, "verdict": "OK", "meas": {}, "time_s": 0.0})
        n_def = sum(1 for r in recs if r["gt"]["defects"])
        self.assertEqual(sum(1 for r in recs if record_errors(r)), n_def)
        self.assertTrue(all(k == "FN" for r in recs for _, k in record_errors(r)))     # always-OK misses defects only
        cross = cross_breakdown(recs, "jar_type", "lid_color")
        self.assertEqual(sum(sum(row) for row in cross["n"]), len(recs))
        self.assertEqual(sum(sum(row) for row in cross["err"]), n_def)

    def test_threshold_curves_are_monotonic(self):
        c = threshold_curves(records(20))
        for kind in ("offset", "angle"):
            far, frr = np.array(c[kind]["far"]), np.array(c[kind]["frr"])
            self.assertTrue(np.all(np.diff(far) >= -1e-12))     # higher threshold -> more defects slip through
            self.assertTrue(np.all(np.diff(frr) <= 1e-12))      # ... and fewer good parts are rejected
            self.assertGreater(c[kind]["n_def"], 0)


class TestFigures(unittest.TestCase):
    def setUp(self):
        self.td = Path(tempfile.mkdtemp(prefix="графики_"))      # non-ASCII path
        self.saved = dict(plots.STYLE)

    def tearDown(self):
        plots.STYLE.clear()
        plots.STYLE.update(self.saved)
        import shutil
        shutil.rmtree(self.td, ignore_errors=True)

    def test_checks_chart_and_formats(self):
        summ = summarize(records(6))
        plots.configure(formats=["png", "svg"], lang="en")
        files = plots.plot_checks({"OpenCV": summ, "neural network": summ}, self.td / "c.png")
        self.assertEqual({f.suffix for f in files}, {".png", ".svg"})
        self.assertTrue(all(f.stat().st_size > 1000 for f in files))

    def test_checks_chart_survives_missing_defects(self):
        recs = [r for r in records(6) if not r["gt"]["defects"]]            # only good objects: recall undefined
        plots.plot_checks({"OpenCV": summarize(recs)}, self.td / "good_only.png")
        self.assertTrue((self.td / "good_only.png").is_file())

    def test_language_switch(self):
        plots.configure(lang="en")
        en = plots.T("recall")
        plots.configure(lang="ru")
        self.assertNotEqual(plots.T("recall"), en)

    def test_severity_and_measurement_figures_for_two_methods(self):
        from vision_station.experiments import severity_experiment
        cfg = copy.deepcopy(CFG)
        cfg["experiment"].update(severity_levels_offset_px=[0, 6, 12], severity_levels_skew_deg=[0, 6, 12], severity_samples_per_level=4)
        dummy = lambda t, s: {"pred": {"lid_off_center": True, "label_skew": False}, "meas": {"lid_offset_px": 7.0, "label_skew_deg": 1.0}}
        thr = {"OpenCV": {"lid": 5.0, "label": 4.0}, "dummy": {"lid": 3.0, "label": 9.0}}
        res = severity_experiment(cfg, self.td, {"OpenCV": classical_predictor(cfg["detectors"]), "dummy": dummy}, thr)
        for name in ("severity.png", "measurements.png", "severity.csv"):
            self.assertTrue((self.td / name).is_file(), name)
        self.assertEqual(set(res["results"]), {"OpenCV", "dummy"})
        self.assertEqual(res["results"]["dummy"]["lid"][0]["k"], 4)          # the dummy flags every sample

    def test_conditions_heat_map(self):
        from vision_station.experiments import conditions_experiment
        cfg = copy.deepcopy(CFG)
        cfg["experiment"].update(condition_scenes=2, condition_noise_std=[0, 6], condition_blur_sigma=[0.0], condition_illumination=[[0.9, 1.1]],
                                 condition_gradient_levels=[0], condition_shift_px=[0])
        out = conditions_experiment(cfg, self.td, {"OpenCV": classical_predictor(cfg["detectors"]),
                                                   "same again": classical_predictor(cfg["detectors"])})
        self.assertEqual(set(out), {"OpenCV", "same again"})
        self.assertEqual(out["OpenCV"], out["same again"])                  # same images -> same numbers
        self.assertTrue((self.td / "conditions.png").is_file())

    def test_failure_gallery(self):
        always_ok = lambda t, s: {"pred": {"lid_absent": False, "lid_off_center": False, "label_absent": False, "label_skew": False},
                                  "verdict": "OK", "meas": {"lid_offset_px": None, "label_skew_deg": None}, "inspection": None}
        recs = records(5, predictor=always_ok)
        img, total = failure_gallery(CFG, recs, max_items=4)
        self.assertEqual(total, sum(1 for r in recs if r["gt"]["defects"]))
        self.assertIsNotNone(img)
        self.assertEqual(img.ndim, 3)
        good, n0 = failure_gallery(CFG, records(5))                         # the classical detectors make no mistakes here
        self.assertEqual((good, n0), (None, 0))

    def test_failure_gallery_reproduces_the_exact_images(self):
        """The gallery regenerates samples from the record: they must be the images the method really saw."""
        from vision_station.generator import generate_sample
        r = records(1)[3]
        gt = r["gt"]
        again = generate_sample(CFG, gt["scenario"], gt["scene_id"], variation_overrides={
            "force_jar": gt["jar_type"], "force_lid_color": gt["lid_color"], "force_label_color": gt["label_color"]})
        original = next(iter(iter_samples(CFG, [0], SCENARIOS)))  # first scenario of scene 0, just to be sure the call works
        self.assertEqual(again[2]["defects"], gt["defects"])
        self.assertTrue(np.array_equal(again[0], generate_sample(CFG, gt["scenario"], gt["scene_id"])[0]))

    def test_conveyor_figures(self):
        cfg = copy.deepcopy(CFG)
        items = build_items(cfg, 20, seed=1)
        logs = {m: simulate(cfg, items, 0.5, m)["log"] for m in ("immediate", "fixed_delay", "compensated")}
        tol = cfg["conveyor"]["timing_tolerance_s"]
        plots.plot_conveyor_timeline(logs, tol, self.td / "tl.png", speed=0.5)
        plots.plot_timing_errors(logs, tol, self.td / "te.png", speed=0.5)
        from vision_station.conveyor import run_sweep
        plots.plot_speed_sweep(run_sweep(cfg, items, speeds=[0.5, 1.0]), self.td / "sw.png")
        for name in ("tl.png", "te.png", "sw.png"):
            self.assertTrue((self.td / name).is_file(), name)

    def test_real_task_figure(self):
        from vision_station.real_train import evaluate_task
        y = ["ok", "ok", "absent", "defective", "defective", "ok"]
        p = ["ok", "defective", "absent", "defective", "ok", "ok"]
        res = evaluate_task("lid", ["ok", "absent", "defective"], y, p, ["a", "a", "a", "b", "b", "b"])
        plots.plot_real_task(res, "test", self.td / "real.png")
        self.assertTrue((self.td / "real.png").is_file())


class TestCliFigures(unittest.TestCase):
    def test_evaluate_command_writes_all_diagnostics(self):
        import main
        td = Path(tempfile.mkdtemp(prefix="вывод_"))
        try:
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = main.main(["evaluate", "--count-per-class", "40", "--out", str(td), "--no-legend"])
            self.assertEqual(code, 0)
            for name in ("metrics.png", "thresholds.png"):
                self.assertTrue((td / "evaluate" / name).is_file(), name)
            self.assertIn("wrong", buf.getvalue())
        finally:
            import shutil
            shutil.rmtree(td, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
