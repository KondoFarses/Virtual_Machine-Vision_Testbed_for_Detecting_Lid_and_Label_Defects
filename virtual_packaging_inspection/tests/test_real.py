"""Tests of the real-dataset tooling, run on MOCK datasets in the real layouts (no internet needed)."""
import csv
import shutil
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from mock_real import make_mvtec_dataset, make_yolo_dataset  # noqa: E402
from vision_station.real_prepare import (_parse_yolo_line, load_catalog, match_dataset_key, prepare,  # noqa: E402
                                         resolve_role)
from vision_station.real_train import (eval_real_models, evaluate_task, find_model, format_task_report,  # noqa: E402
                                       predict_image, read_manifest, train_real)

CATALOG = ROOT / "real_datasets.yaml"
CAT = load_catalog(CATALOG)


def role(dataset_key, cname):
    return resolve_role(cname, CAT["datasets"].get(dataset_key, {}), CAT["rules"])


class TestRoles(unittest.TestCase):
    def test_known_dataset_classes(self):
        cases = [("bottle_defect1", "Cap_missing", "lid_absent"), ("bottle_defect1", "cap_misaligned", "lid_defective"),
                 ("bottle_defect1", "bottle-defect1", None),
                 ("water_bottles_defect", "cap missing", "lid_absent"), ("water_bottles_defect", "label", "label_present"),
                 ("water_bottles_defect", "label missing", "label_absent"), ("water_bottles_defect", "bottle cap", "lid_ok"),
                 ("water_bottles_defect", "damaged plastic", None),
                 ("bottle_cap_defect_2", "good", "lid_ok"), ("bottle_cap_defect_2", "loos-cap", "lid_defective"),
                 ("bottle_cap_iuzcs", "Broken Cap", "lid_defective"), ("bottle_cap_iuzcs", "Good Cap", "lid_ok"),
                 ("pku_goodsad", "good", "lid_ok"), ("pku_goodsad", "cap_open", "lid_defective")]
        for key, cname, expected in cases:
            self.assertEqual(role(key, cname), expected, f"{key}/{cname}")

    def test_generic_rules_for_unverified_datasets(self):
        self.assertEqual(role("bottle_defects_detection", "no_cap"), "lid_absent")
        self.assertEqual(role("bottle_defects_detection", "Label_Missing"), "label_absent")
        self.assertEqual(role("bottle_defects_detection", "scratch"), None)     # never guessed as "ok"
        self.assertEqual(role("some_unknown_folder", "tilted lid"), "lid_defective")

    def test_folder_name_matching(self):
        self.assertEqual(match_dataset_key("bottle_defect1.v1i.yolov8", CAT), "bottle_defect1")
        self.assertEqual(match_dataset_key("Bottle_Cap_Defect_2", CAT), "bottle_cap_defect_2")
        self.assertIsNone(match_dataset_key("random_stuff", CAT))

    def test_polygon_and_box_lines(self):
        self.assertEqual(_parse_yolo_line("2 0.5 0.5 0.2 0.4"), (2, (0.5, 0.5, 0.2, 0.4)))
        cls, (xc, yc, w, h) = _parse_yolo_line("1 0.1 0.1 0.5 0.1 0.5 0.5 0.1 0.5")
        self.assertEqual(cls, 1)
        self.assertAlmostEqual(xc, 0.3)
        self.assertAlmostEqual(w, 0.4)
        self.assertIsNone(_parse_yolo_line("garbage"))


class TestPrepare(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = Path(tempfile.mkdtemp(prefix="датасет_"))          # non-ASCII path, like a Russian Windows user
        cls.src = cls.td / "raw"
        make_yolo_dataset(cls.src / "bottle_defect1", ["cap_misaligned", "Cap_missing", "bottle-defect1"], duplicate_train_into_test=True)
        make_yolo_dataset(cls.src / "water_bottles_defect.v2i.yolov8",
                          ["bottle cap", "cap missing", "label", "label missing", "damaged plastic"], seed=3)
        make_mvtec_dataset(cls.src / "pku_goodsad")
        cls.out = cls.td / "real"
        cls.rep = prepare(cls.src, cls.out, CATALOG)
        cls.rows = read_manifest(cls.out)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.td, ignore_errors=True)

    def test_audit_montage_is_written(self):
        self.assertTrue((self.out / "audit_montage.png").is_file())
        self.assertEqual(self.rep["audit_montage"], str(self.out / "audit_montage.png"))

    def test_manifest_and_files(self):
        self.assertGreater(len(self.rows), 100)
        for r in self.rows[:20]:
            self.assertTrue((self.out / r["crop_path"]).is_file())
        self.assertEqual({r["task"] for r in self.rows}, {"lid", "label"})
        self.assertEqual({r["label"] for r in self.rows if r["task"] == "lid"}, {"ok", "absent", "defective"})

    def test_unmapped_classes_are_ignored_not_ok(self):
        names = {r["class_name"] for r in self.rows}
        self.assertNotIn("bottle-defect1", names)
        self.assertNotIn("damaged plastic", names)
        self.assertNotIn("drink_bottle/scratch", names)
        self.assertIn("bottle-defect1", self.rep["datasets"]["bottle_defect1"]["unmapped"])

    def test_no_photo_in_two_splits(self):
        splits = {}
        for r in self.rows:
            splits.setdefault(r["source_image"], set()).add(r["split"])
        self.assertTrue(all(len(v) == 1 for v in splits.values()))

    def test_injected_duplicate_removed_from_train(self):
        removed = [d for d in self.rep["duplicate_examples"] if d["kept"].endswith("dup_of_train.jpg")]
        self.assertTrue(any(d["removed"].endswith("train_0_0.jpg") and d["removed_split"] == "train" for d in removed))

    def test_goodsad_is_whole_image_and_resplit(self):
        whole = [r for r in self.rows if r["dataset"] == "pku_goodsad"]
        self.assertTrue(whole and all(r["source_type"] == "whole" and r["box"] == "" for r in whole))
        self.assertGreater(len({r["split"] for r in whole}), 1)

    def test_zip_input_is_extracted(self):
        td = Path(tempfile.mkdtemp())
        try:
            tmp_ds = make_yolo_dataset(td / "stage" / "bottle_defect1.v3", ["Cap_missing", "cap_misaligned"], {"train": 6, "valid": 3, "test": 3})
            (td / "raw").mkdir()
            with zipfile.ZipFile(td / "raw" / "bottle_defect1.v3.zip", "w") as z:
                for p in tmp_ds.rglob("*"):
                    if p.is_file():
                        z.write(p, p.relative_to(tmp_ds))
            rep = prepare(td / "raw", td / "out", CATALOG)
            self.assertIn("bottle_defect1", rep["datasets"])
            self.assertGreater(rep["n_crops"], 20)
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_errors_are_clear(self):
        with self.assertRaises(FileNotFoundError):
            prepare(self.td / "does_not_exist", self.td / "o", CATALOG)
        empty = self.td / "empty_raw"
        (empty / "junk").mkdir(parents=True)
        with self.assertRaises(ValueError):
            prepare(empty, self.td / "o2", CATALOG)


class TestRealTrain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = Path(tempfile.mkdtemp())
        src = cls.td / "raw"
        make_yolo_dataset(src / "bottle_defect1", ["cap_misaligned", "Cap_missing"], seed=5)
        make_yolo_dataset(src / "water_bottles_defect", ["bottle cap", "cap missing", "label", "label missing"], seed=3)
        cls.out = cls.td / "real"
        prepare(src, cls.out, CATALOG)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.td, ignore_errors=True)

    def test_train_eval_predict_hog(self):
        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        with redirect_stdout(buf):
            res = train_real(self.out, "hog", ("lid", "label"), lang="ru")
        text = buf.getvalue()
        self.assertIn("accuracy", text)
        self.assertIn("Матрица ошибок", text)
        for task in ("lid", "label"):
            self.assertIn("test", res[task])
            t = res[task]["test"]
            self.assertGreater(t["accuracy"], t["majority_baseline"], task)         # beats the lazy answer
            self.assertTrue(find_model(self.out, task).is_file())
        with redirect_stdout(io.StringIO()):
            again = eval_real_models(self.out, "test", lang="en")
        self.assertAlmostEqual(again["label"]["accuracy"], res["label"]["test"]["accuracy"], places=6)
        img = np.full((200, 200, 3), 120, np.uint8)
        probs = predict_image(self.out, img, box=(40, 40, 100, 100))
        self.assertAlmostEqual(sum(probs["label"].values()), 1.0, places=5)

    def test_single_class_task_is_skipped_not_crashing(self):
        td = Path(tempfile.mkdtemp())
        try:
            make_yolo_dataset(td / "raw" / "bottle_cap_iuzcs", ["Good Cap"], seed=2)
            prepare(td / "raw", td / "o", CATALOG)
            import io
            from contextlib import redirect_stdout
            with redirect_stdout(io.StringIO()) as buf:
                res = train_real(td / "o", "hog", ("lid",))
            self.assertTrue(res["lid"]["skipped"])
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_lazy_model_warning(self):
        y = ["ok"] * 9 + ["absent"]
        res = evaluate_task("lid", ["ok", "absent", "defective"], y, ["ok"] * 10, ["d"] * 10)
        txt = format_task_report(res, "test", "en")
        self.assertIn("no better than always answering", txt)
        self.assertAlmostEqual(res["binary"]["false_accept_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
