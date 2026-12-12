"""Bacterial vs. Viral Misclassification & Confidence Error Analysis (Problem Statement #7)."""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from src.metrics import CLASSES


def analyze_bacterial_viral_errors(
    filepaths: Sequence[str],
    y_true: Sequence[int],
    y_prob: np.ndarray,
    top_k: int = 10,
) -> Dict[str, object]:
    """
    Quantify Bacterial <-> Viral confusion and surface the highest-confidence
    misclassifications for clinical review with Grad-CAM++.
    """
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = np.argmax(y_prob, axis=1)

    bact_to_viral: List[Dict[str, object]] = []
    viral_to_bact: List[Dict[str, object]] = []
    missed_pneumonia: List[Dict[str, object]] = []

    for fp, t, p, probs in zip(filepaths, y_true, y_pred, y_prob):
        t, p = int(t), int(p)
        if t == p:
            continue
        rec = {
            "filepath": fp,
            "true_class": CLASSES[t],
            "pred_class": CLASSES[p],
            "pred_confidence": round(float(probs[p]), 4),
            "true_class_prob": round(float(probs[t]), 4),
            "margin": round(float(probs[p] - probs[t]), 4),
        }
        if t == 1 and p == 2:
            bact_to_viral.append(rec)
        elif t == 2 and p == 1:
            viral_to_bact.append(rec)
        elif t in (1, 2) and p == 0:
            missed_pneumonia.append(rec)

    bact_to_viral.sort(key=lambda r: r["pred_confidence"], reverse=True)
    viral_to_bact.sort(key=lambda r: r["pred_confidence"], reverse=True)
    missed_pneumonia.sort(key=lambda r: r["pred_confidence"], reverse=True)

    bv_all = bact_to_viral + viral_to_bact
    avg_bv_conf = float(np.mean([r["pred_confidence"] for r in bv_all])) if bv_all else 0.0

    return {
        "bacterial_predicted_as_viral_count": len(bact_to_viral),
        "viral_predicted_as_bacterial_count": len(viral_to_bact),
        "missed_pneumonia_as_normal_count": len(missed_pneumonia),
        "avg_confidence_on_bv_errors": round(avg_bv_conf, 4),
        "top_bacterial_to_viral_errors": bact_to_viral[:top_k],
        "top_viral_to_bacterial_errors": viral_to_bact[:top_k],
        "missed_pneumonia_cases": missed_pneumonia[:top_k],
        "clinical_interpretation_note": (
            "Bacterial pneumonia typically presents as focal lobar consolidation, whereas "
            "viral pneumonia shows diffuse interstitial patterns; early or mixed infections "
            "overlap radiographically, explaining why Bacterial <-> Viral dominates errors."
        ),
    }
