"""Train-only fuzzy membership functions for KFRank-AIFR."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from .io_utils import fmt
from .schema import EPS, FEATURE_FIELDS, TERMS_3, TERMS_5

@dataclass(frozen=True)
class FeatureBoundary:
    q10: float
    q25: float
    q50: float
    q75: float
    q90: float
    mean: float
    std: float
    boundary_1: float | None = None
    boundary_2: float | None = None
    fallback_used: bool = False
    fallback_reason: str = ""



class QuantileFuzzifier:
    def __init__(self, membership: str = "quantile3", random_state: int = 0) -> None:
        if membership not in {"quantile3", "quantile5", "gaussian3", "supervised_tree3"}:
            raise ValueError(f"Unknown membership: {membership}")
        self.membership = membership
        self.random_state = random_state
        self.feature_names: List[str] = []
        self.boundaries: List[FeatureBoundary] = []
        self.terms = TERMS_5 if membership == "quantile5" else TERMS_3
        self.term_to_index = {term: index for index, term in enumerate(self.terms)}

    def fit(self, x: np.ndarray, feature_names: Sequence[str], y: np.ndarray | None = None) -> "QuantileFuzzifier":
        if self.membership == "supervised_tree3" and y is None:
            raise ValueError("y is required for supervised_tree3")
        self.feature_names = list(feature_names)
        quantiles = np.nanpercentile(x, [10, 25, 50, 75, 90], axis=0)
        means = np.nanmean(x, axis=0)
        stds = np.nanstd(x, axis=0)
        supervised = self._supervised_boundaries(x, y) if self.membership == "supervised_tree3" else None
        self.boundaries = []
        for idx in range(x.shape[1]):
            b1 = b2 = None
            fallback = False
            reason = ""
            if supervised is not None:
                b1, b2, fallback, reason = supervised[idx]
            self.boundaries.append(
                FeatureBoundary(
                    q10=float(quantiles[0, idx]),
                    q25=float(quantiles[1, idx]),
                    q50=float(quantiles[2, idx]),
                    q75=float(quantiles[3, idx]),
                    q90=float(quantiles[4, idx]),
                    mean=float(means[idx]),
                    std=float(max(stds[idx], EPS)),
                    boundary_1=b1,
                    boundary_2=b2,
                    fallback_used=fallback,
                    fallback_reason=reason,
                )
            )
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        result = np.zeros((x.shape[0], x.shape[1], len(self.terms)), dtype=float)
        for feature_idx, boundary in enumerate(self.boundaries):
            col = x[:, feature_idx]
            q10, q25, q50, q75, q90 = monotonic5(
                boundary.q10, boundary.q25, boundary.q50, boundary.q75, boundary.q90
            )
            if self.membership == "quantile5":
                result[:, feature_idx, self.term_to_index["VERY_LOW"]] = left_shoulder(col, q10, q25)
                result[:, feature_idx, self.term_to_index["LOW"]] = triangle(col, q10, q25, q50)
                result[:, feature_idx, self.term_to_index["MEDIUM"]] = triangle(col, q25, q50, q75)
                result[:, feature_idx, self.term_to_index["HIGH"]] = triangle(col, q50, q75, q90)
                result[:, feature_idx, self.term_to_index["VERY_HIGH"]] = right_shoulder(col, q75, q90)
            elif self.membership == "gaussian3":
                result[:, feature_idx, self.term_to_index["LOW"]] = gaussian(col, q25, max(q50 - q25, EPS))
                result[:, feature_idx, self.term_to_index["MEDIUM"]] = gaussian(col, q50, max((q75 - q25) / 2.0, EPS))
                result[:, feature_idx, self.term_to_index["HIGH"]] = gaussian(col, q75, max(q75 - q50, EPS))
            elif self.membership == "supervised_tree3":
                b1 = boundary.boundary_1 if boundary.boundary_1 is not None else q25
                b2 = boundary.boundary_2 if boundary.boundary_2 is not None else q75
                b1, bmid, b2 = monotonic3(b1, (b1 + b2) / 2.0, b2)
                result[:, feature_idx, self.term_to_index["LOW"]] = left_shoulder(col, b1, bmid)
                result[:, feature_idx, self.term_to_index["MEDIUM"]] = triangle(col, b1, bmid, b2)
                result[:, feature_idx, self.term_to_index["HIGH"]] = right_shoulder(col, bmid, b2)
            else:
                result[:, feature_idx, self.term_to_index["LOW"]] = left_shoulder(col, q25, q50)
                result[:, feature_idx, self.term_to_index["MEDIUM"]] = triangle(col, q25, q50, q75)
                result[:, feature_idx, self.term_to_index["HIGH"]] = right_shoulder(col, q50, q75)
        return np.clip(result, 0.0, 1.0)

    def term_for_threshold(self, feature_index: int, operator: str, threshold: float) -> str:
        boundary = self.boundaries[feature_index]
        q10, q25, q50, q75, q90 = monotonic5(
            boundary.q10, boundary.q25, boundary.q50, boundary.q75, boundary.q90
        )
        if self.membership == "quantile5":
            if operator == "<=":
                if threshold <= q25:
                    return "VERY_LOW"
                if threshold <= q50:
                    return "LOW"
                return "MEDIUM"
            if threshold >= q75:
                return "VERY_HIGH"
            if threshold >= q50:
                return "HIGH"
            return "MEDIUM"
        if self.membership == "supervised_tree3":
            b1 = boundary.boundary_1 if boundary.boundary_1 is not None else q25
            b2 = boundary.boundary_2 if boundary.boundary_2 is not None else q75
            _left, bmid, _right = monotonic3(b1, (b1 + b2) / 2.0, b2)
            if operator == "<=":
                return "LOW" if threshold <= bmid else "MEDIUM"
            return "HIGH" if threshold >= bmid else "MEDIUM"
        if operator == "<=":
            return "LOW" if threshold <= q50 else "MEDIUM"
        return "HIGH" if threshold >= q50 else "MEDIUM"

    def boundary_records(self, relative_csv: str) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for name, boundary in zip(self.feature_names, self.boundaries):
            rows.append(
                {
                    "relative_csv": relative_csv,
                    "membership": self.membership,
                    "feature": name,
                    "q10": fmt(boundary.q10),
                    "q25": fmt(boundary.q25),
                    "q50": fmt(boundary.q50),
                    "q75": fmt(boundary.q75),
                    "q90": fmt(boundary.q90),
                    "boundary_1": fmt(boundary.boundary_1 if boundary.boundary_1 is not None else boundary.q25),
                    "boundary_2": fmt(boundary.boundary_2 if boundary.boundary_2 is not None else boundary.q75),
                    "fallback_used": "True" if boundary.fallback_used else "False",
                    "fallback_reason": boundary.fallback_reason,
                }
            )
        return rows

    def _supervised_boundaries(
        self, x: np.ndarray, y: np.ndarray | None
    ) -> List[Tuple[float, float, bool, str]]:
        assert y is not None
        rows: List[Tuple[float, float, bool, str]] = []
        min_leaf = max(5, int(0.05 * x.shape[0]))
        q = np.nanpercentile(x, [25, 75], axis=0)
        for idx in range(x.shape[1]):
            fallback = (float(q[0, idx]), float(q[1, idx]), True, "")
            col = x[:, idx]
            if len(np.unique(col)) < 3 or len(np.unique(y)) < 2:
                rows.append((*fallback[:2], True, "too_few_unique_values"))
                continue
            try:
                tree = DecisionTreeClassifier(
                    max_leaf_nodes=3,
                    min_samples_leaf=min_leaf,
                    class_weight="balanced",
                    random_state=self.random_state + idx,
                )
                tree.fit(col.reshape(-1, 1), y)
                thresholds = sorted(
                    float(value)
                    for value in tree.tree_.threshold
                    if np.isfinite(value) and value != -2.0
                )
            except Exception:
                rows.append((*fallback[:2], True, "tree_fit_failed"))
                continue
            if len(thresholds) < 2:
                rows.append((*fallback[:2], True, "insufficient_splits"))
                continue
            if thresholds[-1] - thresholds[0] <= EPS:
                rows.append((*fallback[:2], True, "boundaries_too_close"))
                continue
            rows.append((thresholds[0], thresholds[-1], False, ""))
        return rows


def monotonic3(left: float, center: float, right: float) -> Tuple[float, float, float]:
    if center <= left:
        center = left + EPS
    if right <= center:
        right = center + EPS
    return left, center, right


def monotonic5(q10: float, q25: float, q50: float, q75: float, q90: float) -> Tuple[float, float, float, float, float]:
    values = [float(q10), float(q25), float(q50), float(q75), float(q90)]
    for idx in range(1, len(values)):
        if values[idx] <= values[idx - 1]:
            values[idx] = values[idx - 1] + EPS
    return tuple(values)  # type: ignore[return-value]


def left_shoulder(x: np.ndarray, left: float, right: float) -> np.ndarray:
    den = max(right - left, EPS)
    return np.where(x <= left, 1.0, np.where(x >= right, 0.0, (right - x) / den)).astype(float)


def right_shoulder(x: np.ndarray, left: float, right: float) -> np.ndarray:
    den = max(right - left, EPS)
    return np.where(x <= left, 0.0, np.where(x >= right, 1.0, (x - left) / den)).astype(float)


def triangle(x: np.ndarray, left: float, center: float, right: float) -> np.ndarray:
    left_den = max(center - left, EPS)
    right_den = max(right - center, EPS)
    return np.maximum(0.0, np.minimum((x - left) / left_den, (right - x) / right_den)).astype(float)


def gaussian(x: np.ndarray, center: float, sigma: float) -> np.ndarray:
    sigma = max(float(sigma), EPS)
    return np.exp(-0.5 * ((x - center) / sigma) ** 2).astype(float)

