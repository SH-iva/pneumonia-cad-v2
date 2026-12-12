"""External Validation Harness for Out-of-Distribution Generalization (Problem Statement #9)."""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from src.metrics import binary_roc_auc, wilson_ci


def evaluate_external_binary_cohort(
    y_true_binary: Sequence[int],
    y_prob_three_class: np.ndarray,
    pneumonia_threshold: float = 0.35,
    cohort_name: str = "RSNA Pneumonia External Cohort",
) -> Dict[str, object]:
    """
    Evaluate a 3-class model on an external binary pneumonia cohort (e.g., RSNA Pneumonia
    or NIH ChestX-ray14) by mapping P(Pneumonia) = 1 - P(Normal) and applying the
    recall-prioritized screening threshold.
    """
    y_true = np.asarray(y_true_binary, dtype=int)
    probs = np.asarray(y_prob_three_class, dtype=float)
    p_pneu = 1.0 - probs[:, 0]
    y_pred = (p_pneu >= pneumonia_threshold).astype(int)

    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))

    acc, acc_lo, acc_hi = wilson_ci(tp + tn, len(y_true))
    sens, sens_lo, sens_hi = wilson_ci(tp, tp + fn)
    spec, spec_lo, spec_hi = wilson_ci(tn, tn + fp)
    auc = binary_roc_auc(y_true, p_pneu)

    return {
        "cohort_name": cohort_name,
        "n_samples": int(len(y_true)),
        "pneumonia_threshold": float(pneumonia_threshold),
        "roc_auc": round(auc, 4),
        "accuracy": round(acc, 4),
        "accuracy_ci95": [round(acc_lo, 4), round(acc_hi, 4)],
        "sensitivity": round(sens, 4),
        "sensitivity_ci95": [round(sens_lo, 4), round(sens_hi, 4)],
        "specificity": round(spec, 4),
        "specificity_ci95": [round(spec_lo, 4), round(spec_hi, 4)],
        "confusion_matrix_binary": [[tn, fp], [fn, tp]],
    }


def load_rsna_manifest(
    labels_csv: str | Path,
    images_dir: str | Path,
    max_samples: Optional[int] = None,
    seed: int = 42,
) -> List[Dict[str, object]]:
    """
    Parse RSNA Pneumonia `stage_2_train_labels.csv` into a patient-deduplicated binary manifest.

    RSNA contains multiple bounding-box rows per `patientId`; this collapses duplicate rows
    via max(Target) so every patient appears at most once (zero duplicate-patient inflation),
    and resolves `.dcm`, `.png`, `.jpg`, or `.jpeg` image files automatically.
    """
    labels_path = Path(labels_csv)
    img_root = Path(images_dir)

    patient_targets: Dict[str, int] = {}
    with labels_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pid = (row.get("patientId") or "").strip()
            if not pid:
                continue
            target = int(float(row.get("Target", 0)))
            patient_targets[pid] = max(patient_targets.get(pid, 0), 1 if target > 0 else 0)

    # Index available image files once for O(1) lookup across .dcm / .png / .jpg / .jpeg
    allowed_exts = {".dcm", ".png", ".jpg", ".jpeg"}
    file_index: Dict[str, Path] = {}
    for p in img_root.rglob("*"):
        if p.is_file() and p.suffix.lower() in allowed_exts and not p.name.startswith("."):
            file_index.setdefault(p.stem, p)

    pos_records: List[Dict[str, object]] = []
    neg_records: List[Dict[str, object]] = []
    for pid, target in sorted(patient_targets.items()):
        fp = file_index.get(pid)
        if fp is None:
            continue
        rec = {"patient_id": pid, "filepath": str(fp), "label": int(target)}
        if target == 1:
            pos_records.append(rec)
        else:
            neg_records.append(rec)

    all_records = pos_records + neg_records
    if max_samples is not None and max_samples < len(all_records):
        rng = random.Random(seed)
        rng.shuffle(pos_records)
        rng.shuffle(neg_records)
        pos_ratio = len(pos_records) / max(len(all_records), 1)
        n_pos = max(1, min(len(pos_records), round(max_samples * pos_ratio)))
        n_neg = max(1, min(len(neg_records), max_samples - n_pos))
        all_records = pos_records[:n_pos] + neg_records[:n_neg]
        rng.shuffle(all_records)

    return all_records


def load_xray_as_rgb_255(filepath: str | Path, target_size: Tuple[int, int] = (224, 224)) -> np.ndarray:
    """
    Load a DICOM (`.dcm`) or standard image (`.png`/`.jpg`) as a float32 RGB array in [0, 255].
    Handles MONOCHROME1 DICOM photometric inversion automatically.
    """
    path = Path(filepath)
    if path.suffix.lower() == ".dcm":
        import pydicom  # type: ignore

        ds = pydicom.dcmread(str(path))
        arr = ds.pixel_array.astype(np.float32)
        if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
            arr = arr.max() - arr
        lo, hi = float(arr.min()), float(arr.max())
        if hi > lo:
            arr = (arr - lo) / (hi - lo) * 255.0
        else:
            arr = np.zeros_like(arr)
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGB").resize(target_size)
        return np.asarray(img, dtype=np.float32)

    img = Image.open(path).convert("RGB").resize(target_size)
    return np.asarray(img, dtype=np.float32)


def compute_domain_shift_summary(
    internal_model_metrics: Dict[str, object],
    external_model_metrics: Dict[str, object],
) -> Dict[str, object]:
    """
    Quantify cross-cohort domain shift between the internal pediatric test set
    and an external binary pneumonia cohort (e.g., adult RSNA chest X-rays).
    """
    internal_auc = float(internal_model_metrics.get("ovr_auc", {}).get("Normal", 0.0))
    internal_sens = float(internal_model_metrics.get("binary_pneumonia_sensitivity", 0.0))
    internal_spec = float(internal_model_metrics.get("binary_normal_specificity", 0.0))

    ext_auc = float(external_model_metrics.get("roc_auc", 0.0))
    ext_sens = float(external_model_metrics.get("sensitivity", 0.0))
    ext_spec = float(external_model_metrics.get("specificity", 0.0))

    delta_auc = round(ext_auc - internal_auc, 4)
    delta_sens = round(ext_sens - internal_sens, 4)
    delta_spec = round(ext_spec - internal_spec, 4)

    return {
        "internal_binary_roc_auc": round(internal_auc, 4),
        "external_binary_roc_auc": round(ext_auc, 4),
        "delta_roc_auc": delta_auc,
        "delta_sensitivity": delta_sens,
        "delta_specificity": delta_spec,
        "domain_shift_note": (
            "Cross-cohort evaluation from pediatric Guangzhou chest X-rays to an external cohort "
            "quantifies real-world generalization drop caused by scanner, patient age, and labeling differences."
        ),
    }
