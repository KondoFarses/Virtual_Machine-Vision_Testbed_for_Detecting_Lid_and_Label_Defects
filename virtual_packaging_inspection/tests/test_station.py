"""Test-suite: python -m unittest discover -s tests -v   (run from the project root)."""
import copy
import inspect
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vision_station import detectors  # noqa: E402
from vision_station.config import ConfigError, load_config  # noqa: E402
from vision_station.conveyor import build_items, simulate  # noqa: E402
from vision_station.detectors import decide, inspect_object  # noqa: E402
from vision_station.evaluation import (assign_splits, classical_predictor, evaluate_samples, summarize,  # noqa: E402
                                       write_reports)
from vision_station.generator import SCENARIOS, generate_sample, iter_samples, scene_seed  # noqa: E402

CFG = load_config(ROOT / "config.yaml")
D = CFG["detectors"]


def checks_for(scenario, n=15, base=11):
    for i in range(n):
        top, side, gt = generate_sample(CFG, scenario, scene_seed(base, i))
        yield gt, inspect_object(top, side, D)["checks"]


class TestConfig(unittest.TestCase):
    def test_loads(self):                                        # T-01
        self.assertEqual(CFG["image"]["width"], 256)

    def test_missing_parameter_is_named(self):                   # T-02
        bad = copy.deepcopy(CFG)
        del bad["conveyor"]["camera_to_reject_m"]
        from vision_station.config import validate_config
        with self.assertRaises(ConfigError) as cm:
            validate_config(bad)
        self.assertIn("conveyor.camera_to_reject_m", str(cm.exception))

    def test_bad_speed_rejected(self):
        bad = copy.deepcopy(CFG)
        bad["conveyor"]["speed_sweep_m_s"] = [0.5, -1]
        from vision_station.config import validate_config
        with self.assertRaises(ConfigError):
            validate_config(bad)


class TestGenerator(unittest.TestCase):
    def test_reproducible(self):                                 # T-03
        a = generate_sample(CFG, "label_skew", 5)
        b = generate_sample(CFG, "label_skew", 5)
        self.assertTrue(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]))
        self.assertEqual(a[2], b[2])

    def test_different_seed_differs(self):
        a = generate_sample(CFG, "none", 5)[0]
        b = generate_sample(CFG, "none", 6)[0]
        self.assertFalse(np.array_equal(a, b))

    def test_gt_matches_scenario(self):
        for sc in SCENARIOS:
            gt = generate_sample(CFG, sc, 3)[2]
            self.assertEqual(gt["defects"], [] if sc == "none" else [sc])
        g = generate_sample(CFG, "no_lid", 3)[2]
        self.assertFalse(g["lid_present"])
        self.assertIsNone(g["lid_offset_px"])
        g = generate_sample(CFG, "lid_off_center", 3)[2]
        self.assertGreaterEqual(g["lid_offset_px"], CFG["generator"]["lid_shift_min_px"])
        g = generate_sample(CFG, "none", 3)[2]
        self.assertLessEqual(g["lid_offset_px"], CFG["generator"]["lid_normal_offset_max_px"])

    def test_variants_share_scene_conditions(self):
        a = generate_sample(CFG, "none", 9)[2]
        b = generate_sample(CFG, "no_lid", 9)[2]
        self.assertEqual(a["top_variations"], b["top_variations"])
        self.assertEqual(a["object_shift_x_px"], b["object_shift_x_px"])

    def test_unknown_scenario(self):
        with self.assertRaises(ValueError):
            generate_sample(CFG, "bogus", 1)


class TestDetectors(unittest.TestCase):
    def test_no_ground_truth_in_inspect_signature(self):         # FR-07: detectors cannot see GT
        params = set(inspect.signature(inspect_object).parameters)
        self.assertEqual(params, {"top_bgr", "side_bgr", "dcfg"})
        self.assertNotIn("gt", inspect.signature(detectors.inspect_top_view).parameters)

    def test_normal_object_passes(self):                         # T-04
        for _, c in checks_for("none"):
            self.assertTrue(all(c[k]["status"] == "PASS" for k in c), {k: v["status"] for k, v in c.items()})

    def test_missing_lid(self):                                  # T-05
        for _, c in checks_for("no_lid"):
            self.assertEqual(c["lid_presence"]["status"], "FAIL")
            self.assertEqual(c["lid_centering"]["status"], "N/A")

    def test_off_center_lid(self):
        for _, c in checks_for("lid_off_center"):
            self.assertEqual(c["lid_centering"]["status"], "FAIL")
            self.assertEqual(c["lid_presence"]["status"], "PASS")

    def test_missing_label(self):                                # T-06
        for _, c in checks_for("no_label"):
            self.assertEqual(c["label_presence"]["status"], "FAIL")
            self.assertEqual(c["label_skew"]["status"], "N/A")

    def test_skewed_label_and_sign(self):                        # T-07
        for gt, c in checks_for("label_skew"):
            self.assertEqual(c["label_skew"]["status"], "FAIL")
            self.assertGreater(c["label_skew"]["measurement"] * gt["label_skew_deg"], 0)   # same sign

    def test_measurement_accuracy(self):
        for gt, c in checks_for("lid_off_center", 10):
            self.assertLess(abs(c["lid_centering"]["measurement"] - gt["lid_offset_px"]), 1.5)
        for gt, c in checks_for("label_skew", 10):
            self.assertLess(abs(c["label_skew"]["measurement"] - gt["label_skew_deg"]), 1.5)

    def test_blank_image_is_uncertain_fail(self):
        blank = np.full((256, 256, 3), 232, np.uint8)
        c = inspect_object(blank, blank, D)["checks"]
        self.assertEqual(c["lid_presence"]["status"], "FAIL")
        self.assertIn("uncertain", c["lid_presence"]["reason"])

    def test_decision_logic(self):                               # T-08
        ok = {k: {"status": "PASS", "reason": ""} for k in detectors.CHECK_ORDER}
        self.assertEqual(decide(ok)[0], "OK")
        ng = copy.deepcopy(ok)
        ng["label_skew"]["status"] = "FAIL"
        self.assertEqual(decide(ng)[0], "NG")
        na = copy.deepcopy(ok)
        na["lid_centering"]["status"] = "N/A"
        self.assertEqual(decide(na)[0], "OK")


class TestEvaluation(unittest.TestCase):
    def test_split_has_no_leakage(self):                         # T-14
        sp = assign_splits(50, [0.7, 0.15, 0.15], 42)
        self.assertEqual(len(sp), 50)
        self.assertEqual(sorted(set(sp.values())), ["dev", "test", "val"])
        recs = list(iter_samples(CFG, range(10), SCENARIOS))
        by_scene = {}
        for _, _, gt in recs:
            by_scene.setdefault(gt["scene_id"], 0)
            by_scene[gt["scene_id"]] += 1
        self.assertTrue(all(v == len(SCENARIOS) for v in by_scene.values()))

    def test_metrics_and_reports(self):                          # T-12
        recs = evaluate_samples(iter_samples(CFG, range(6), SCENARIOS), classical_predictor(D))
        s = summarize(recs)
        self.assertEqual(s["n_samples"], 30)
        self.assertEqual(s["per_check"]["lid_presence"]["n"], 30)
        self.assertEqual(s["per_check"]["lid_centering"]["n"], 24)   # N/A when the lid is absent
        self.assertEqual(s["line_level"]["false_accept_rate"], 0.0)
        with tempfile.TemporaryDirectory() as td:
            write_reports(recs, s, Path(td))
            for name in ("metrics.csv", "summary.json", "sample_records.jsonl", "metrics.png"):
                self.assertTrue((Path(td) / name).is_file(), name)
            with open(Path(td) / "summary.json", encoding="utf-8") as f:
                json.load(f)   # valid JSON (no NaN)


class TestConveyor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = copy.deepcopy(CFG)
        cls.cfg["conveyor"]["processing_jitter_std_s"] = 0.0
        cls.cfg["conveyor"]["actuator_jitter_std_s"] = 0.0
        cls.items = build_items(cls.cfg, 40, seed=3)

    def test_ids_consistent(self):                               # T-10
        res = simulate(self.cfg, self.items, 0.5, "compensated")
        self.assertEqual([e["item_id"] for e in res["log"]], list(range(40)))

    def test_compensated_hits_target_time(self):                 # T-11
        res = simulate(self.cfg, self.items, 0.5, "compensated")
        for e in res["log"]:
            if e["inspection_ng"]:
                self.assertAlmostEqual(e["t_actual"], e["t_target"], places=6)
                self.assertTrue(e["own_hit"])
        self.assertEqual(res["summary"]["missed_rejection_rate"], 0.0)
        self.assertEqual(res["summary"]["collateral_false_reject_rate"], 0.0)

    def test_baselines_fail_at_wrong_speed(self):
        comp = simulate(self.cfg, self.items, 1.0, "compensated")["summary"]
        fixed = simulate(self.cfg, self.items, 1.0, "fixed_delay")["summary"]
        imm = simulate(self.cfg, self.items, 0.5, "immediate")["summary"]
        self.assertEqual(comp["missed_rejection_rate"], 0.0)
        self.assertGreater(fixed["missed_rejection_rate"], 0.5)
        self.assertGreater(imm["missed_rejection_rate"], 0.5)

    def test_fixed_delay_ok_at_reference_speed(self):
        s = simulate(self.cfg, self.items, self.cfg["conveyor"]["reference_speed_m_s"], "fixed_delay")["summary"]
        self.assertEqual(s["missed_rejection_rate"], 0.0)

    def test_invalid_speed(self):
        with self.assertRaises(ValueError):
            simulate(self.cfg, self.items, 0, "compensated")


class TestML(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from vision_station.ml import make_model
        from vision_station.ml_data import training_stream
        cls.cfg = copy.deepcopy(CFG)
        cls.cfg["ml"]["max_iter"] = 30
        cls.stream = staticmethod(lambda epoch, k: training_stream(cls.cfg, epoch, k))
        cls.model = make_model(cls.cfg, 0, "sklearn").fit(cls.stream, scenes=40)

    def test_crop_is_centred_and_sized(self):
        from vision_station.ml_data import crop_input
        for sh in (0, 8):                                        # jar shifted by different amounts -> same crop size
            top, side, _ = generate_sample(CFG, "none", 5 + sh)
            x = crop_input(top, "top", CFG)
            self.assertEqual(x.shape, (CFG["ml"]["image_size"],) * 2)
            self.assertEqual(crop_input(side, "side", CFG).dtype, np.float32)

    def test_training_scenes_disjoint_from_evaluation(self):
        from vision_station.ml_data import TRAIN_SEED_OFFSET, training_stream
        ids = {gt["scene_id"] for _, _, gt in training_stream(CFG, 3, 10)}
        eval_ids = {scene_seed(CFG["app"]["seed"], i) for i in range(10_000)}
        self.assertFalse(ids & eval_ids)
        self.assertTrue(all(i >= scene_seed(CFG["app"]["seed"], TRAIN_SEED_OFFSET) for i in ids))

    def test_training_stream_has_continuous_defect_sizes(self):
        from vision_station.ml_data import training_stream
        offs = [g["lid_offset_px"] for _, _, g in training_stream(CFG, 0, 80) if g["lid_offset_px"] is not None]
        self.assertGreater(max(offs), 12)
        self.assertLess(min(offs), 3)

    def test_predict_interface(self):
        top, side, _ = generate_sample(CFG, "no_lid", scene_seed(1, 99))
        out = self.model.predict(top, side)
        self.assertIn(out["verdict"], ("OK", "NG"))
        self.assertEqual(set(out["pred"]), {"lid_absent", "lid_off_center", "label_absent", "label_skew"})
        self.assertEqual(set(out["meas"]), {"lid_offset_px", "label_skew_deg"})

    def test_calibrate_and_save_load(self):
        from vision_station.ml import load_model
        tuned = self.model.calibrate(iter_samples(self.cfg, range(6), SCENARIOS))
        self.assertIsInstance(tuned, dict)
        top, side, _ = generate_sample(CFG, "label_skew", scene_seed(1, 98))
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "model.pkl"
            self.model.save(p)
            m2 = load_model(p)
            self.assertEqual(m2.predict(top, side)["pred"], self.model.predict(top, side)["pred"])
            self.assertEqual(m2.thr, self.model.thr)

    def test_hybrid_uses_nn_only_when_uncertain(self):
        from vision_station.ml import hybrid_predictor
        h = hybrid_predictor(self.cfg, self.model)
        top, side, _ = generate_sample(CFG, "none", scene_seed(1, 97))
        out = h(top, side)
        self.assertEqual(out["pred"], classical_predictor(D)(top, side)["pred"])   # classical was certain
        blank = np.full((256, 256, 3), 232, np.uint8)
        out2 = h(blank, blank)                                                      # classical uncertain -> NN decides
        self.assertIn(out2["verdict"], ("OK", "NG"))



class TestVariants(unittest.TestCase):
    """Teacher's requirement: >= 5 jar sizes (width x height), >= 5 lid colours, >= 5 label colours."""
    CALM = {"noise_std_range": [0.0, 0.0], "blur_sigma_choices": [0.0], "max_object_shift_px": 0}

    def test_at_least_five_of_each(self):
        g = CFG["generator"]
        self.assertGreaterEqual(len(g["jar_types"]), 5)
        self.assertGreaterEqual(len(g["lid_colors_bgr"]), 5)
        self.assertGreaterEqual(len(g["label_colors_bgr"]), 5)
        sizes = {(j["radius_px"], j["height_px"]) for j in g["jar_types"]}
        self.assertEqual(len(sizes), len(g["jar_types"]))                       # genuinely different dimensions
        self.assertGreaterEqual(len({j["radius_px"] for j in g["jar_types"]}), 4)    # different widths
        self.assertGreaterEqual(len({j["height_px"] for j in g["jar_types"]}), 4)    # different heights
        self.assertEqual(len({tuple(c) for c in g["lid_colors_bgr"].values()}), len(g["lid_colors_bgr"]))
        self.assertEqual(len({tuple(c) for c in g["label_colors_bgr"].values()}), len(g["label_colors_bgr"]))

    def test_ground_truth_records_variant_and_all_variants_occur(self):
        seen = {"jar_type": set(), "lid_color": set(), "label_color": set()}
        for i in range(150):
            gt = generate_sample(CFG, "none", scene_seed(3, i))[2]
            for k in seen:
                seen[k].add(gt[k])
        self.assertEqual(seen["jar_type"], {j["name"] for j in CFG["generator"]["jar_types"]})
        self.assertEqual(seen["lid_color"], set(CFG["generator"]["lid_colors_bgr"]))
        self.assertEqual(seen["label_color"], set(CFG["generator"]["label_colors_bgr"]))

    def test_variant_is_a_property_of_the_scene(self):
        a = generate_sample(CFG, "none", 77)[2]
        for sc in SCENARIOS:
            b = generate_sample(CFG, sc, 77)[2]
            self.assertEqual((a["jar_type"], a["lid_color"], a["label_color"]), (b["jar_type"], b["lid_color"], b["label_color"]))

    def test_forced_variant_and_error(self):
        gt = generate_sample(CFG, "none", 5, variation_overrides={"force_jar": "wide_short", "force_lid_color": "red",
                                                                 "force_label_color": "purple"})[2]
        self.assertEqual((gt["jar_type"], gt["lid_color"], gt["label_color"]), ("wide_short", "red", "purple"))
        with self.assertRaises(ValueError):
            generate_sample(CFG, "none", 5, variation_overrides={"force_jar": "nonexistent"})

    def test_rendered_jar_has_the_configured_size(self):
        for j in CFG["generator"]["jar_types"]:
            top, side, _ = generate_sample(CFG, "none", 9, variation_overrides={**self.CALM, "force_jar": j["name"]})
            body = detectors.find_body(top, D)
            self.assertAlmostEqual(body["radius"], j["radius_px"], delta=2.0, msg=j["name"])
            _, _, bw, bh = detectors.find_side_body(side, D)["bbox"]
            self.assertAlmostEqual(bw, 2 * j["radius_px"], delta=4, msg=j["name"])
            self.assertAlmostEqual(bh, j["height_px"], delta=4, msg=j["name"])

    def test_every_combination_is_inspected_correctly(self):
        """All 5 x 5 x 5 variants x 5 scenarios must give the right verdict for each of the four checks."""
        import itertools
        g = CFG["generator"]
        wrong = []
        for i, (jar, lid, lab) in enumerate(itertools.product([j["name"] for j in g["jar_types"]], g["lid_colors_bgr"], g["label_colors_bgr"])):
            for sc in SCENARIOS:
                top, side, gt = generate_sample(CFG, sc, scene_seed(21, i), variation_overrides={
                    "force_jar": jar, "force_lid_color": lid, "force_label_color": lab})
                c = inspect_object(top, side, D)["checks"]
                d = set(gt["defects"])
                exp = {"lid_presence": "no_lid" in d, "lid_centering": "lid_off_center" in d,
                       "label_presence": "no_label" in d, "label_skew": "label_skew" in d}
                for k, v in exp.items():
                    if (k == "lid_centering" and "no_lid" in d) or (k == "label_skew" and "no_label" in d):
                        continue
                    if (c[k]["status"] == "FAIL") != v:
                        wrong.append((jar, lid, lab, sc, k))
        self.assertEqual(wrong, [], wrong[:5])

    def test_detectors_never_crash_in_extreme_conditions(self):
        from vision_station.ml_data import HARD_CONDITIONS
        extreme = {**HARD_CONDITIONS, "illumination_range": [0.3, 1.8], "noise_std_range": [0.0, 25.0],
                   "blur_sigma_choices": [0.0, 3.0, 5.0], "max_object_shift_px": 30}
        for top, side, gt in iter_samples(CFG, range(25), SCENARIOS, variation_overrides=extreme):
            ins = inspect_object(top, side, D)
            self.assertIn(ins["verdict"], ("OK", "NG"))
        washed = np.full((256, 256, 3), 255, np.uint8)
        self.assertEqual(inspect_object(washed, washed, D)["verdict"], "NG")          # uncertain -> safe side

    def test_lid_never_leaves_the_rim(self):
        for j in CFG["generator"]["jar_types"]:
            gt = generate_sample(CFG, "lid_off_center", 4, severity=1000.0, variation_overrides={"force_jar": j["name"]})[2]
            self.assertLessEqual(gt["lid_offset_px"], j["radius_px"] * (1 - j["lid_ratio"]) - 2.0 + 1e-6)

    def test_config_rejects_bad_variants(self):
        from vision_station.config import validate_config
        bad = copy.deepcopy(CFG)
        bad["generator"]["jar_types"][0]["radius_px"] = 200                     # does not fit the frame
        with self.assertRaises(ConfigError) as cm:
            validate_config(bad)
        self.assertIn(CFG["generator"]["jar_types"][0]["name"], str(cm.exception))
        bad = copy.deepcopy(CFG)
        bad["generator"]["jar_types"][1]["lid_ratio"] = 0.95
        with self.assertRaises(ConfigError):
            validate_config(bad)
        bad = copy.deepcopy(CFG)
        bad["generator"]["jar_types"].append(dict(bad["generator"]["jar_types"][0]))   # duplicate name
        with self.assertRaises(ConfigError):
            validate_config(bad)
        bad = copy.deepcopy(CFG)
        bad["generator"]["label_colors_bgr"]["orange"] = [999, 0, 0]
        with self.assertRaises(ConfigError):
            validate_config(bad)

    def test_variants_experiment_is_balanced_and_reports(self):
        from vision_station.evaluation import format_variant_breakdown, jar_dimensions
        from vision_station.experiments import variants_experiment
        with tempfile.TemporaryDirectory() as td:
            res = variants_experiment(CFG, Path(td), reps=1)
            summ = res["OpenCV"]
            for key, n_groups in (("jar_type", 5), ("lid_color", 5), ("label_color", 5)):
                groups = summ["by_variant"][key]
                self.assertEqual(len(groups), n_groups)
                self.assertEqual(len({g["n"] for g in groups.values()}), 1)         # balanced design
            self.assertEqual(summ["n_samples"], 5 * 5 * 5 * len(SCENARIOS))
            for name in ("variants.csv", "variants_summary.json", "variants_OpenCV.png"):
                self.assertTrue((Path(td) / name).is_file(), name)
            for lang in ("ru", "en"):
                txt = format_variant_breakdown(summ["by_variant"], lang, jar_dimensions(CFG))
                self.assertIn("narrow_tall", txt)
                self.assertIn("purple", txt)

    def test_galleries(self):
        from vision_station.visualization import make_variant_galleries
        jars, colors = make_variant_galleries(CFG)
        self.assertEqual(jars.shape[1], 200 * len(CFG["generator"]["jar_types"]))
        self.assertEqual(colors.shape[1], 200 * 5)


class TestTerminalReport(unittest.TestCase):
    def test_tables_render_in_both_languages(self):
        from vision_station.evaluation import format_comparison, format_table
        recs = evaluate_samples(iter_samples(CFG, range(4), SCENARIOS), classical_predictor(D))
        s = summarize(recs)
        for lang in ("en", "ru"):
            txt = format_table(s, "test", "all", lang)
            for word in ("accuracy", "lid_presence", "FAR"):
                self.assertIn(word, txt)
            self.assertIn("F1", format_comparison({"a": s, "b": s}, lang))
        self.assertIn("accuracy", s["per_check"]["lid_presence"])
        self.assertEqual(s["line_level"]["accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
