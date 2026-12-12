"""Verified Baseline Metrics Reconstructed from the Unaltered 2025 Thesis (Problems #1, #13)."""

from __future__ import annotations

from typing import Dict

import numpy as np

from src.metrics import metrics_from_confusion_matrix

# Exact confusion matrices from Chapter 7 of the unaltered 2025 B.Tech Thesis (N=150, 50/class)
ORIGINAL_THESIS_CONFUSION_MATRICES = {
    "MobileNet (Thesis Fig 7.2)": np.array(
        [
            [50, 0, 0],
            [0, 46, 4],
            [1, 5, 44],
        ]
    ),
    "Hybrid MobileNet+LSTM (Thesis Fig 7.4)": np.array(
        [
            [50, 0, 0],
            [1, 46, 3],
            [1, 7, 42],
        ]
    ),
    "EfficientNet-V2 (Thesis Fig 7.6)": np.array(
        [
            [31, 9, 10],
            [7, 32, 11],
            [5, 31, 14],
        ]
    ),
}

ORIGINAL_THESIS_TABLE_7_13_REPORTED_ACC = {
    "MobileNet (Thesis Fig 7.2)": 0.93,
    "Hybrid MobileNet+LSTM (Thesis Fig 7.4)": 0.92,
    "EfficientNet-V2 (Thesis Fig 7.6)": 0.80,  # Contradicts Fig 7.6 diagonal (77/150 = 0.5133)
}


def get_reconstructed_original_baseline() -> Dict[str, Dict[str, object]]:
    """Return full reconstructed metrics for the unaltered original thesis models."""
    out: Dict[str, Dict[str, object]] = {}
    for name, cm in ORIGINAL_THESIS_CONFUSION_MATRICES.items():
        m = metrics_from_confusion_matrix(cm)
        m["thesis_table_7_13_reported_acc"] = ORIGINAL_THESIS_TABLE_7_13_REPORTED_ACC[name]
        out[name] = m
    return out
