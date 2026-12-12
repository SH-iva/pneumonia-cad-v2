"""Comprehensive Clinical Metrics, Confidence Intervals, Calibration & Thresholds (Problems #1, #2, #6, #11)."""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Dict, List, Sequence, Tuple

import numpy as np

CLASSES = ["Normal", "Pneumonia-Bacterial", "Pneumonia-Viral"]


def wilson_ci(successes: int, total: int, alpha: float = 0.05) -> Tuple[float, float, float]:
    """Return (proportion, lower, upper) using the Wilson score interval."""
    if total <= 0:
        return 0.0, 0.0, 0.0
    z = NormalDist().inv_cdf(1.0 - alpha / 2.0)
    p = successes / total
    denom = 1.0 + (z**2) / total
    center = (p + (z**2) / (2.0 * total)) / denom
    half = z * math.sqrt((p * (1.0 - p) + (z**2) / (4.0 * total)) / total) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def confusion_matrix_np(y_true: Sequence[int], y_pred: Sequence[int], n_classes: int = 3) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def metrics_from_confusion_matrix(
    cm: np.ndarray, class_names: Sequence[str] = CLASSES
) -> Dict[str, object]:
    """Compute exact accuracy, per-class P/R/F1, macro/weighted averages, and 95% Wilson CIs."""
    cm = np.asarray(cm, dtype=int)
    total = int(cm.sum())
    correct = int(np.trace(cm))
    acc, acc_lo, acc_hi = wilson_ci(correct, total)

    per_class = {}
    precs, recs, f1s, supports = [], [], [], []
    for i, name in enumerate(class_names):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        support = int(cm[i, :].sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec, rec_lo, rec_hi = wilson_ci(tp, support)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[name] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "recall_ci95": [round(rec_lo, 4), round(rec_hi, 4)],
            "f1": round(f1, 4),
            "support": support,
        }
        precs.append(prec)
        recs.append(rec)
        f1s.append(f1)
        supports.append(support)

    weights = np.array(supports, dtype=float) / max(total, 1)

    # Binary Pneumonia (Bacterial + Viral) vs Normal sensitivity & specificity
    pneu_tp = int(cm[1:, 1:].sum())
    pneu_total = int(cm[1:, :].sum())
    pneu_sens, pneu_sens_lo, pneu_sens_hi = wilson_ci(pneu_tp, pneu_total)

    norm_tn = int(cm[0, 0])
    norm_total = int(cm[0, :].sum())
    norm_spec, norm_spec_lo, norm_spec_hi = wilson_ci(norm_tn, norm_total)

    bv_errors = int(cm[1, 2] + cm[2, 1]) if cm.shape[0] >= 3 else 0
    total_errors = total - correct

    return {
        "n_samples": total,
        "accuracy": round(acc, 4),
        "accuracy_ci95": [round(acc_lo, 4), round(acc_hi, 4)],
        "macro_precision": round(float(np.mean(precs)), 4),
        "macro_recall": round(float(np.mean(recs)), 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "weighted_f1": round(float(np.sum(weights * np.array(f1s))), 4),
        "binary_pneumonia_sensitivity": round(pneu_sens, 4),
        "binary_pneumonia_sensitivity_ci95": [round(pneu_sens_lo, 4), round(pneu_sens_hi, 4)],
        "binary_normal_specificity": round(norm_spec, 4),
        "binary_normal_specificity_ci95": [round(norm_spec_lo, 4), round(norm_spec_hi, 4)],
        "bacterial_viral_error_count": bv_errors,
        "total_error_count": total_errors,
        "bacterial_viral_error_share": round(bv_errors / total_errors, 4) if total_errors > 0 else 0.0,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def binary_roc_auc(y_true_bin: np.ndarray, y_score: np.ndarray) -> float:
    """Exact ROC-AUC via Mann-Whitney U statistic (zero external ML deps)."""
    y_true_bin = np.asarray(y_true_bin, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    pos = y_score[y_true_bin == 1]
    neg = y_score[y_true_bin == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    scores = np.concatenate([pos, neg])
    order = np.argsort(scores, kind="mergesort")
    s = scores[order]
    ranks = np.empty(len(scores), dtype=float)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((float(np.sum(ranks[: len(pos)])) - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def multiclass_ovr_auc(y_true: Sequence[int], y_prob: np.ndarray, class_names: Sequence[str] = CLASSES) -> Dict[str, float]:
    """Compute One-vs-Rest ROC-AUC per class and Macro OvR AUC."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    aucs = {}
    vals = []
    for i, name in enumerate(class_names):
        auc = binary_roc_auc((y_true_arr == i).astype(int), y_prob[:, i])
        aucs[name] = round(auc, 4)
        if not math.isnan(auc):
            vals.append(auc)
    aucs["macro_ovr_auc"] = round(float(np.mean(vals)), 4) if vals else float("nan")
    return aucs


def expected_calibration_error(y_true: Sequence[int], y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute multi-class Expected Calibration Error (ECE)."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    confidences = np.max(y_prob, axis=1)
    predictions = np.argmax(y_prob, axis=1)
    accuracies = (predictions == y_true_arr).astype(float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true_arr)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confidences > lo) & (confidences <= hi) if lo > 0 else (confidences >= lo) & (confidences <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(accuracies[mask])) - float(np.mean(confidences[mask])))
    return round(float(ece), 4)


def select_recall_focused_threshold(
    y_true: Sequence[int],
    y_prob: np.ndarray,
    min_specificity: float = 0.80,
) -> Dict[str, float]:
    """
    Select a clinical-safety operating threshold on P(Pneumonia) = 1 - P(Normal)
    that maximizes Pneumonia Sensitivity (recall) while keeping Normal Specificity >= min_specificity.
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    is_pneumonia = (y_true_arr > 0).astype(int)
    p_pneumonia = 1.0 - np.asarray(y_prob, dtype=float)[:, 0]

    best = {"threshold": 0.50, "sensitivity": 0.0, "specificity": 0.0}
    for thr in np.linspace(0.10, 0.90, 81):
        preds = (p_pneumonia >= thr).astype(int)
        tp = int(np.sum((preds == 1) & (is_pneumonia == 1)))
        fn = int(np.sum((preds == 0) & (is_pneumonia == 1)))
        tn = int(np.sum((preds == 0) & (is_pneumonia == 0)))
        fp = int(np.sum((preds == 1) & (is_pneumonia == 0)))
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        if spec >= min_specificity:
            if sens > best["sensitivity"] or (math.isclose(sens, best["sensitivity"]) and spec > best["specificity"]):
                best = {
                    "threshold": round(float(thr), 3),
                    "sensitivity": round(sens, 4),
                    "specificity": round(spec, 4),
                }
    return best


def mcnemar_test(y_true: Sequence[int], pred_a: Sequence[int], pred_b: Sequence[int]) -> Dict[str, float]:
    """Paired McNemar's test comparing two models on the exact same test set (Problem #6)."""
    y_true_arr = np.asarray(y_true)
    corr_a = np.asarray(pred_a) == y_true_arr
    corr_b = np.asarray(pred_b) == y_true_arr
    b = int(np.sum(corr_a & ~corr_b))  # A right, B wrong
    c = int(np.sum(~corr_a & corr_b))  # A wrong, B right
    n_disc = b + c
    if n_disc == 0:
        return {"b": b, "c": c, "p_value": 1.0, "significant_0_05": False}
    # Exact binomial test for small discordant counts, continuity-corrected chi2 otherwise
    if n_disc < 25:
        k = min(b, c)
        p_val = min(1.0, 2.0 * sum(math.comb(n_disc, i) for i in range(k + 1)) * (0.5 ** n_disc))
    else:
        z = (abs(b - c) - 1.0) / math.sqrt(n_disc)
        p_val = math.erfc(max(z, 0.0) / math.sqrt(2.0))
    return {"b": b, "c": c, "p_value": round(p_val, 5), "significant_0_05": p_val < 0.05}


def bootstrap_macro_f1_ci(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    n_boot: int = 1000,
    seed: int = 42,
) -> Tuple[float, float]:
    """Non-parametric bootstrap 95% CI for Macro F1."""
    rng = np.random.default_rng(seed)
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)
    n = len(y_t)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        cm = confusion_matrix_np(y_t[idx], y_p[idx])
        scores.append(metrics_from_confusion_matrix(cm)["macro_f1"])
    return round(float(np.percentile(scores, 2.5)), 4), round(float(np.percentile(scores, 97.5)), 4)
