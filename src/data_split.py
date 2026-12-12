"""Patient-ID extraction, leakage-free splitting, and class weighting (Problems #2, #3, #4)."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

CLASSES = ["Normal", "Pneumonia-Bacterial", "Pneumonia-Viral"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

# Kermany / Kaggle Chest X-Ray filename patterns:
# - person1234_bacteria_3189.jpeg  -> patient_id = "person1234"
# - person88_virus_165.jpeg        -> patient_id = "person88"
# - IM-0115-0001.jpeg              -> patient_id = "IM-0115"
# - NORMAL2-IM-0315-0001.jpeg      -> patient_id = "NORMAL2-IM-0315"
_PERSON_RE = re.compile(r"(person\d+)", re.IGNORECASE)
_NORMAL_IM_RE = re.compile(r"((?:NORMAL2-)?IM-\d+)", re.IGNORECASE)


@dataclass(frozen=True)
class SampleRecord:
    filepath: str
    label_name: str
    label_idx: int
    patient_id: str


def extract_patient_id(filename: str) -> str:
    """Extract canonical patient identifier from Kermany Chest X-Ray filenames."""
    stem = Path(filename).stem
    m = _PERSON_RE.search(stem)
    if m:
        return m.group(1).lower()
    m = _NORMAL_IM_RE.search(stem)
    if m:
        return m.group(1).upper()
    # Fallback: strip trailing numeric slice suffix like -0001 or _1
    return re.sub(r"[-_]\d+$", "", stem)


def infer_three_class_label(filepath: str) -> str:
    """Infer 3-class label (Normal, Pneumonia-Bacterial, Pneumonia-Viral) from path/filename."""
    lower = str(filepath).lower()
    if "bacteria" in lower:
        return "Pneumonia-Bacterial"
    if "virus" in lower:
        return "Pneumonia-Viral"
    if "normal" in lower or "im-" in Path(filepath).stem.lower():
        return "Normal"
    raise ValueError(f"Cannot infer 3-class label from path: {filepath}")


def scan_dataset(root_dir: str | Path) -> List[SampleRecord]:
    """Recursively scan all image files under root_dir, unifying train/val/test before re-splitting."""
    exts = {".jpg", ".jpeg", ".png"}
    records: List[SampleRecord] = []
    for path in sorted(Path(root_dir).rglob("*")):
        if path.is_file() and path.suffix.lower() in exts:
            label_name = infer_three_class_label(str(path))
            records.append(
                SampleRecord(
                    filepath=str(path),
                    label_name=label_name,
                    label_idx=CLASS_TO_IDX[label_name],
                    patient_id=extract_patient_id(path.name),
                )
            )
    return records


def patient_grouped_stratified_split(
    records: Sequence[SampleRecord],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[SampleRecord], List[SampleRecord], List[SampleRecord]]:
    """
    Split records into train/val/test with ZERO patient overlap across splits,
    while preserving class proportions via greedy stratified group assignment.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-6):
        raise ValueError("Split ratios must sum to 1.0")

    rng = np.random.default_rng(seed)

    # Group records by patient_id
    by_patient: Dict[str, List[SampleRecord]] = defaultdict(list)
    for rec in records:
        by_patient[rec.patient_id].append(rec)

    # Determine primary class per patient for stratification
    patient_groups = list(by_patient.items())
    rng.shuffle(patient_groups)
    # Sort descending by group size for balanced bin packing
    patient_groups.sort(key=lambda kv: len(kv[1]), reverse=True)

    total_per_class = Counter(r.label_idx for r in records)
    ratios = {"train": train_ratio, "val": val_ratio, "test": test_ratio}
    targets = {
        split: {c: total_per_class[c] * r for c in range(len(CLASSES))}
        for split, r in ratios.items()
    }
    current = {split: Counter() for split in ratios}
    buckets: Dict[str, List[SampleRecord]] = {"train": [], "val": [], "test": []}

    for _pid, grp in patient_groups:
        grp_counts = Counter(r.label_idx for r in grp)
        best_split = None
        best_score = float("inf")
        for split in ("train", "val", "test"):
            # Score = sum of squared relative deficits after adding this patient group
            score = 0.0
            for c, cnt in grp_counts.items():
                denom = max(targets[split][c], 1.0)
                after = current[split][c] + cnt
                # Penalize overshooting target proportion
                score += ((after - targets[split][c]) / denom) ** 2
            # Small tie-breaker favoring splits furthest below total target
            total_target = len(records) * ratios[split]
            score += 0.05 * ((len(buckets[split]) + len(grp) - total_target) / max(total_target, 1.0)) ** 2
            if score < best_score:
                best_score = score
                best_split = split
        assert best_split is not None
        buckets[best_split].extend(grp)
        current[best_split].update(grp_counts)

    assert_no_patient_leakage(buckets["train"], buckets["val"], buckets["test"])
    return buckets["train"], buckets["val"], buckets["test"]


def assert_no_patient_leakage(
    train: Iterable[SampleRecord],
    val: Iterable[SampleRecord],
    test: Iterable[SampleRecord],
) -> None:
    """Raise AssertionError if any patient_id appears in more than one split."""
    p_train = {r.patient_id for r in train}
    p_val = {r.patient_id for r in val}
    p_test = {r.patient_id for r in test}

    tv = p_train & p_val
    tt = p_train & p_test
    vt = p_val & p_test
    if tv or tt or vt:
        raise AssertionError(
            f"Patient leakage detected! train∩val={len(tv)}, train∩test={len(tt)}, val∩test={len(vt)}"
        )


def compute_balanced_class_weights(labels: Sequence[int], n_classes: int = 3) -> Dict[int, float]:
    """Compute inverse-frequency balanced class weights: N / (K * N_c)."""
    counts = Counter(labels)
    total = len(labels)
    weights: Dict[int, float] = {}
    for c in range(n_classes):
        n_c = counts.get(c, 0)
        if n_c == 0:
            weights[c] = 1.0
        else:
            weights[c] = float(total) / (n_classes * n_c)
    return weights
