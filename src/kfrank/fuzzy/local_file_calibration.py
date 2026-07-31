"""Deterministic bounded local correction for protected file decisions."""

from __future__ import annotations

import numpy as np


def compose_file_branch_metrics(
    auc_metrics: dict[str, float],
    class_metrics: dict[str, float],
) -> dict[str, float]:
    """Compose independent continuous and decision metric branches."""
    required_auc = ("v54_AUC", "AUC", "delta_AUC")
    required_class = ("v54_BA", "BA", "delta_BA", "v54_MCC", "MCC", "delta_MCC")
    missing = [
        field
        for field in (*required_auc, *required_class)
        if field not in (auc_metrics if field in required_auc else class_metrics)
    ]
    if missing:
        raise KeyError(f"missing branch metrics: {missing}")
    return {
        **{field: float(auc_metrics[field]) for field in required_auc},
        **{field: float(class_metrics[field]) for field in required_class},
    }


def apply_local_file_policy(
    anchor: np.ndarray,
    threshold: float,
    fn_probability: np.ndarray,
    fp_probability: np.ndarray,
    *,
    direction: str,
    band: float,
    positive_threshold: float,
    negative_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply a local FN/FP correction and preserve exact fallback elsewhere."""
    anchor = np.asarray(anchor, dtype=float)
    fn_probability = np.asarray(fn_probability, dtype=float)
    fp_probability = np.asarray(fp_probability, dtype=float)
    if not (anchor.shape == fn_probability.shape == fp_probability.shape):
        raise ValueError("anchor and error probabilities must have identical shapes")
    decisions = anchor >= float(threshold)
    local = np.abs(anchor - float(threshold)) <= float(band)
    positive = local & ~decisions & (fn_probability >= float(positive_threshold))
    negative = local & decisions & (fp_probability >= float(negative_threshold))
    if direction == "positive":
        negative[:] = False
    elif direction == "negative":
        positive[:] = False
    elif direction != "bidirectional":
        raise ValueError(f"unsupported correction direction: {direction}")
    changed = decisions.copy()
    changed[positive] = True
    changed[negative] = False
    return changed, positive | negative
