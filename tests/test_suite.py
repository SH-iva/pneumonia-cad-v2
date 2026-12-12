"""Automated Verification Suite for Pneumonia CAD v2."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.data_split import (
    SampleRecord,
    assert_no_patient_leakage,
    compute_balanced_class_weights,
    extract_patient_id,
    infer_three_class_label,
    patient_grouped_stratified_split,
)
from src.email_notifier import compose_safe_result_email, send_result_email
from src.error_analysis import analyze_bacterial_viral_errors
from src.external_validation import (
    compute_domain_shift_summary,
    evaluate_external_binary_cohort,
    load_rsna_manifest,
    load_xray_as_rgb_255,
)
from src.gradcam import array_to_base64_png, overlay_heatmap_on_image
from src.metrics import (
    bootstrap_macro_f1_ci,
    expected_calibration_error,
    mcnemar_test,
    multiclass_ovr_auc,
    select_recall_focused_threshold,
)
from src.reproducibility import config_fingerprint, load_config, set_global_seed
from src.safety import build_safe_screening_payload, check_text_safety
from src.thesis_baseline import get_reconstructed_original_baseline


class TestPneumoniaCADV2(unittest.TestCase):
    def test_patient_id_extraction_and_leakage_free_split(self):
        self.assertEqual(extract_patient_id("person1234_bacteria_3189.jpeg"), "person1234")
        self.assertEqual(extract_patient_id("person88_virus_165.jpeg"), "person88")
        self.assertEqual(extract_patient_id("NORMAL2-IM-0315-0001.jpeg"), "NORMAL2-IM-0315")
        self.assertEqual(infer_three_class_label("train/PNEUMONIA/person1_bacteria_1.jpeg"), "Pneumonia-Bacterial")
        self.assertEqual(infer_three_class_label("train/PNEUMONIA/person2_virus_2.jpeg"), "Pneumonia-Viral")
        self.assertEqual(infer_three_class_label("train/NORMAL/IM-0115-0001.jpeg"), "Normal")

        records = []
        for pid in range(60):
            cls_idx = pid % 3
            cls_name = ["Normal", "Pneumonia-Bacterial", "Pneumonia-Viral"][cls_idx]
            for img_i in range(3):
                records.append(SampleRecord(f"/tmp/p{pid}_{img_i}.jpg", cls_name, cls_idx, f"person{pid}"))

        tr, va, te = patient_grouped_stratified_split(records, 0.70, 0.15, 0.15, seed=42)
        self.assertEqual(len(tr) + len(va) + len(te), len(records))
        assert_no_patient_leakage(tr, va, te)

        w = compute_balanced_class_weights([0, 0, 1, 1, 1, 1, 2, 2])
        self.assertAlmostEqual(w[0], 8 / (3 * 2))
        self.assertAlmostEqual(w[1], 8 / (3 * 4))

    def test_reconstructed_thesis_baseline_math(self):
        baseline = get_reconstructed_original_baseline()
        self.assertAlmostEqual(baseline["MobileNet (Thesis Fig 7.2)"]["accuracy"], 140 / 150, places=4)
        self.assertAlmostEqual(baseline["Hybrid MobileNet+LSTM (Thesis Fig 7.4)"]["accuracy"], 138 / 150, places=4)
        eff = baseline["EfficientNet-V2 (Thesis Fig 7.6)"]
        self.assertAlmostEqual(eff["accuracy"], 77 / 150, places=4)
        self.assertEqual(eff["thesis_table_7_13_reported_acc"], 0.80)

    def test_metrics_auc_calibration_mcnemar_and_threshold(self):
        y_true = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2]
        y_prob = np.array(
            [
                [0.90, 0.05, 0.05],
                [0.85, 0.10, 0.05],
                [0.80, 0.10, 0.10],
                [0.75, 0.15, 0.10],
                [0.60, 0.20, 0.20],
                [0.05, 0.85, 0.10],
                [0.10, 0.80, 0.10],
                [0.10, 0.70, 0.20],
                [0.15, 0.40, 0.45],
                [0.20, 0.65, 0.15],
                [0.05, 0.10, 0.85],
                [0.10, 0.15, 0.75],
                [0.10, 0.55, 0.35],
                [0.15, 0.15, 0.70],
                [0.55, 0.20, 0.25],
            ]
        )
        aucs = multiclass_ovr_auc(y_true, y_prob)
        self.assertGreater(aucs["macro_ovr_auc"], 0.90)
        ece = expected_calibration_error(y_true, y_prob)
        self.assertGreaterEqual(ece, 0.0)
        self.assertLessEqual(ece, 1.0)

        thr = select_recall_focused_threshold(y_true, y_prob, min_specificity=0.80)
        self.assertGreaterEqual(thr["specificity"], 0.80)
        self.assertGreaterEqual(thr["sensitivity"], 0.90)

        y_pred = np.argmax(y_prob, axis=1)
        lo, hi = bootstrap_macro_f1_ci(y_true, y_pred, n_boot=200, seed=42)
        self.assertLessEqual(lo, hi)

        mc = mcnemar_test(y_true, y_pred, [0] * len(y_true))
        self.assertIn("p_value", mc)

        ea = analyze_bacterial_viral_errors([f"img_{i}.jpg" for i in range(len(y_true))], y_true, y_prob)
        self.assertEqual(ea["bacterial_predicted_as_viral_count"], 1)
        self.assertEqual(ea["viral_predicted_as_bacterial_count"], 1)
        self.assertEqual(ea["missed_pneumonia_as_normal_count"], 1)

        ext = evaluate_external_binary_cohort([0, 0, 0, 0, 0] + [1] * 10, y_prob, pneumonia_threshold=0.35)
        self.assertGreater(ext["roc_auc"], 0.90)

    def test_rsna_manifest_deduplication_and_domain_shift(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            img_dir = tmp_path / "imgs"
            img_dir.mkdir()
            for pid in ("p001", "p002", "p003"):
                Image.new("L", (32, 32), color=120).save(img_dir / f"{pid}.png")

            # p001 has two bounding-box rows; must deduplicate to 1 patient with label=1
            csv_path = tmp_path / "stage_2_train_labels.csv"
            csv_path.write_text(
                "patientId,x,y,width,height,Target\n"
                "p001,10,10,50,50,1\n"
                "p001,20,20,40,40,1\n"
                "p002,,,,,0\n"
                "p003,,,,,0\n",
                encoding="utf-8",
            )
            manifest = load_rsna_manifest(csv_path, img_dir)
            self.assertEqual(len(manifest), 3)
            by_pid = {r["patient_id"]: r["label"] for r in manifest}
            self.assertEqual(by_pid, {"p001": 1, "p002": 0, "p003": 0})

            arr = load_xray_as_rgb_255(manifest[0]["filepath"], target_size=(64, 64))
            self.assertEqual(arr.shape, (64, 64, 3))
            self.assertEqual(arr.dtype, np.float32)

            shift = compute_domain_shift_summary(
                {"ovr_auc": {"Normal": 0.991}, "binary_pneumonia_sensitivity": 0.9181, "binary_normal_specificity": 0.9788},
                {"roc_auc": 0.841, "sensitivity": 0.85, "specificity": 0.80},
            )
            self.assertAlmostEqual(shift["delta_roc_auc"], -0.15, places=4)

    def test_gradcam_overlay_and_base64_encoding(self):
        img = np.full((64, 64, 3), 128, dtype=np.uint8)
        hm = np.zeros((8, 8), dtype=np.float32)
        hm[3:5, 3:5] = 1.0
        blended = overlay_heatmap_on_image(img, hm)
        self.assertEqual(blended.shape, (64, 64, 3))
        b64 = array_to_base64_png(blended)
        self.assertGreater(len(b64), 100)

    def test_clinical_safety_and_email_guardrails(self):
        ok, v = check_text_safety("Consult a qualified physician for formal clinical evaluation.")
        self.assertTrue(ok)
        self.assertEqual(v, [])

        ok2, v2 = check_text_safety("You definitely have pneumonia, take antibiotics 500 mg daily.")
        self.assertFalse(ok2)
        self.assertGreaterEqual(len(v2), 2)

        payload = build_safe_screening_payload(
            "densenet121",
            {"Normal": 0.03, "Pneumonia-Bacterial": 0.78, "Pneumonia-Viral": 0.19},
            pneumonia_threshold=0.10,
        )
        self.assertTrue(payload["high_sensitivity_flag"])

        with self.assertRaises(ValueError):
            compose_safe_result_email("student@example.edu", "CASE-1", payload, safety_acknowledged=False)

        with self.assertRaises(ValueError):
            compose_safe_result_email("not-an-email", "CASE-1", payload, safety_acknowledged=True)

        res = send_result_email("student@example.edu", "CASE-1", payload, safety_acknowledged=True, dry_run=True)
        self.assertEqual(res["status"], "dry_run_validated")
        self.assertIn("RESEARCH PROTOTYPE ONLY", res["preview"])

    def test_config_and_notebook_validity(self):
        set_global_seed(42)
        root = Path(__file__).resolve().parent.parent
        cfg = load_config(root / "configs/experiment.yaml")
        self.assertEqual(cfg["project"]["seed"], 42)
        self.assertEqual(len(config_fingerprint(cfg)), 12)

        for nb_name in ("train_and_evaluate_colab_kaggle.ipynb", "external_validation_rsna_kaggle.ipynb"):
            nb = json.loads((root / "notebooks" / nb_name).read_text(encoding="utf-8"))
            self.assertEqual(nb["nbformat"], 4)
            self.assertGreaterEqual(len(nb["cells"]), 4)

    def test_frontend_dashboard_assets_and_safety_elements(self):
        from bs4 import BeautifulSoup

        root = Path(__file__).resolve().parent.parent
        html_path = root / "templates/index.html"
        css_path = root / "static/css/style.css"
        js_path = root / "static/js/app.js"
        self.assertTrue(html_path.exists())
        self.assertTrue(css_path.exists())
        self.assertTrue(js_path.exists())

        html = html_path.read_text(encoding="utf-8")
        soup = BeautifulSoup(html, "html.parser")
        self.assertIn("RESEARCH PROTOTYPE ONLY", html)
        for elem_id in (
            "cxr-file",
            "gradcam-toggle",
            "gradcam-opacity",
            "model-select",
            "email-form",
            "safety-ack",
            "tab-analyze",
            "tab-comparison",
            "tab-benchmarks",
            "tab-errors",
        ):
            self.assertIsNotNone(soup.find(id=elem_id), f"Missing required UI element #{elem_id}")


if __name__ == "__main__":
    unittest.main()
