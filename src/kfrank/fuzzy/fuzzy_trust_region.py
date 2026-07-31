"""Geometry-aware and fuzzy trust-region controls for v5.24.

The module is deliberately independent from the protected v5.4 optimizer.  It
only chooses among already generated v5.22 boundary-swap actions and scales a
file-probability logit residual.  No target label is consumed by inference.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from .anchored_residual_line import LineActionPrediction, LineBoundaryAction


EPS = 1e-12
FIXED_LINE_CANDIDATES: tuple[str, ...] = (
    "L0_original",
    "L1_top05_nearest",
    "L2_top10_nearest",
    "L3_top20_nearest",
    "L4_reg025",
    "L5_reg050",
    "L6_reg100",
)
LAMBDA_BY_CANDIDATE: Mapping[str, float] = {
    "L4_reg025": 0.25,
    "L5_reg050": 0.50,
    "L6_reg100": 1.00,
}


def _stable_order(scores: Sequence[float]) -> np.ndarray:
    values = np.asarray(scores, dtype=float)
    return np.lexsort((np.arange(len(values)), -values)).astype(np.int64)


def _percentile(values: np.ndarray) -> np.ndarray:
    """Stable [0, 1] percentiles; larger input always receives larger output."""
    values = np.asarray(values, dtype=float)
    if not len(values):
        return np.empty(0, dtype=float)
    order = np.lexsort((np.arange(len(values)), values))
    result = np.empty(len(values), dtype=float)
    result[order] = np.arange(len(values), dtype=float) / max(len(values) - 1, 1)
    return result


def scale_logit_residual(anchor_probability: Sequence[float], bounded_residual: Sequence[float], gamma: float) -> np.ndarray:
    """Apply a bounded residual on the logit scale with exact gamma=0 fallback."""
    anchor = np.clip(np.asarray(anchor_probability, dtype=float), 1e-7, 1.0 - 1e-7)
    residual = np.asarray(bounded_residual, dtype=float)
    if anchor.shape != residual.shape:
        raise ValueError("anchor probability and residual must align")
    gamma = float(gamma)
    if gamma < 0.0 or gamma > 1.0:
        raise ValueError("gamma must be in [0, 1]")
    if gamma == 0.0:
        return anchor.copy()
    logits = np.log(anchor / (1.0 - anchor)) + gamma * residual
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))


@dataclass(frozen=True)
class ActionGeometry:
    outside_depth: int
    inside_depth: int
    boundary_width: int
    normalized_span: float
    maximum_rank_displacement: int


@dataclass(frozen=True)
class SelectedTrustAction:
    action: LineBoundaryAction
    prediction: LineActionPrediction
    geometry: ActionGeometry
    predicted_utility: float
    utility_percentile: float
    selection_score: float


def action_geometries(actions: Sequence[LineBoundaryAction], anchor_scores: Sequence[float]) -> list[ActionGeometry]:
    anchor = np.asarray(anchor_scores, dtype=float)
    order = _stable_order(anchor)
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(len(order), dtype=np.int64)
    k = max(1, int(math.ceil(0.20 * len(anchor))))
    raw: list[tuple[int, int]] = []
    for action in actions:
        outside = int(rank[action.promote_index]) - k + 1
        inside = k - int(rank[action.demote_index])
        if outside < 1 or inside < 1:
            raise ValueError("action does not cross the 20% LOC boundary")
        raw.append((outside, inside))
    width = max((max(a, b) for a, b in raw), default=1)
    return [
        ActionGeometry(a, b, width, float((a + b - 1) / max(2 * width, 1)), a + b - 1)
        for a, b in raw
    ]


def _eligible(
    actions: Sequence[LineBoundaryAction],
    predictions: Sequence[LineActionPrediction],
    anchor_scores: Sequence[float],
) -> list[SelectedTrustAction]:
    if len(actions) != len(predictions):
        raise ValueError("actions and predictions must align")
    geometries = action_geometries(actions, anchor_scores)
    utilities = np.asarray([p.utility_center for p in predictions], dtype=float)
    percentiles = _percentile(utilities)
    result = []
    for action, prediction, geometry, utility, percentile in zip(actions, predictions, geometries, utilities, percentiles):
        recall = 0.5 * (prediction.recall_lower + prediction.recall_upper)
        effort = 0.5 * (prediction.effort_lower + prediction.effort_upper)
        if recall >= 0.0 and effort <= 0.0 and utility > 1e-8:
            result.append(SelectedTrustAction(action, prediction, geometry, float(utility), float(percentile), float(utility)))
    return result


def select_trust_action(
    actions: Sequence[LineBoundaryAction],
    predictions: Sequence[LineActionPrediction],
    anchor_scores: Sequence[float],
    candidate_id: str,
    *,
    fuzzy_lambda: float | None = None,
) -> SelectedTrustAction | None:
    """Choose at most one action with the preregistered deterministic tie-break."""
    eligible = _eligible(actions, predictions, anchor_scores)
    if not eligible:
        return None

    if candidate_id == "L0_original":
        score = lambda x: x.predicted_utility
        pool = eligible
    elif candidate_id in {"L1_top05_nearest", "L2_top10_nearest", "L3_top20_nearest"}:
        fraction = {"L1_top05_nearest": 0.05, "L2_top10_nearest": 0.10, "L3_top20_nearest": 0.20}[candidate_id]
        cutoff = float(np.quantile([x.predicted_utility for x in eligible], 1.0 - fraction, method="lower"))
        pool = [x for x in eligible if x.predicted_utility >= cutoff - EPS]
        score = lambda x: -x.geometry.normalized_span
    elif candidate_id in LAMBDA_BY_CANDIDATE or candidate_id == "LF_fuzzy_trust_region":
        lam = float(fuzzy_lambda if candidate_id == "LF_fuzzy_trust_region" else LAMBDA_BY_CANDIDATE[candidate_id])
        if lam < 0.25 - EPS or lam > 1.0 + EPS:
            raise ValueError("trust-region lambda must be in [0.25, 1.0]")
        pool = eligible
        score = lambda x: x.utility_percentile - lam * x.geometry.normalized_span
    else:
        raise ValueError(f"unknown line candidate {candidate_id!r}")

    chosen = max(
        pool,
        key=lambda x: (
            float(score(x)),
            -x.geometry.normalized_span,
            x.predicted_utility,
            -x.action.promote_index,
            -x.action.demote_index,
        ),
    )
    return SelectedTrustAction(
        chosen.action, chosen.prediction, chosen.geometry, chosen.predicted_utility,
        chosen.utility_percentile, float(score(chosen)),
    )


def rank_disagreement(first: Sequence[float], second: Sequence[float]) -> float:
    a = np.asarray(first, dtype=float); b = np.asarray(second, dtype=float)
    if a.shape != b.shape or not len(a):
        raise ValueError("rank disagreement inputs must be aligned and non-empty")
    ra = np.empty(len(a), dtype=float); rb = np.empty(len(b), dtype=float)
    ra[_stable_order(a)] = np.arange(len(a), dtype=float) / max(len(a) - 1, 1)
    rb[_stable_order(b)] = np.arange(len(b), dtype=float) / max(len(b) - 1, 1)
    return float(np.mean(np.abs(ra - rb)))


def file_trust_axes(
    anchor_scores: Sequence[float],
    fuzzy_scores: Sequence[float],
    predicted_utilities: Sequence[float],
    source_support: float,
) -> np.ndarray:
    anchor = np.asarray(anchor_scores, dtype=float)
    fuzzy = np.asarray(fuzzy_scores, dtype=float)
    utility = np.asarray(predicted_utilities, dtype=float)
    if len(anchor) < 2:
        return np.asarray([0.0, 0.0, 0.0, 0.0, float(source_support)], dtype=float)
    order = _stable_order(anchor); k = max(1, int(math.ceil(0.20 * len(anchor))))
    gap = abs(float(anchor[order[k - 1]] - anchor[order[k]])) if k < len(anchor) else 0.0
    scale = float(np.std(anchor)) + EPS
    congestion = float(np.exp(-gap / scale))
    dispersion = float(np.std(utility) / (np.mean(np.abs(utility)) + EPS)) if len(utility) else 0.0
    disagreement = rank_disagreement(anchor, fuzzy)
    shifted = anchor - float(np.max(anchor)); weights = np.exp(np.clip(shifted, -40.0, 0.0)); weights /= max(float(np.sum(weights)), EPS)
    entropy = float(-np.sum(weights * np.log(weights + EPS)) / max(math.log(len(anchor)), EPS))
    return np.asarray([congestion, dispersion, disagreement, entropy, float(source_support)], dtype=float)


class Type1FuzzyTrustController:
    """Small quantile-3 fuzzy controller whose consequent is a trust penalty."""

    LABELS = ("LOW", "MEDIUM", "HIGH")

    def __init__(self, minimum_projects: int = 3, minimum_records: int = 200) -> None:
        self.minimum_projects = int(minimum_projects)
        self.minimum_records = int(minimum_records)
        self.project_quantiles: dict[str, np.ndarray] = {}
        self.rules: dict[tuple[int, str], tuple[float, int, int]] = {}
        self.fallback_lambda = 0.50
        self.feature_count = 0

    @staticmethod
    def _membership(value: float, q: np.ndarray) -> np.ndarray:
        q25, q50, q75 = map(float, q)
        low = np.clip((q50 - value) / max(q50 - q25, EPS), 0.0, 1.0)
        high = np.clip((value - q50) / max(q75 - q50, EPS), 0.0, 1.0)
        medium = np.clip(1.0 - max(low, high), 0.0, 1.0)
        return np.asarray([low, medium, high], dtype=float)

    def fit(self, axes: np.ndarray, best_lambda: Sequence[float], projects: Sequence[str]) -> "Type1FuzzyTrustController":
        x = np.asarray(axes, dtype=float); y = np.asarray(best_lambda, dtype=float); p = np.asarray(projects, dtype=object)
        if x.ndim != 2 or len(x) != len(y) or len(y) != len(p):
            raise ValueError("fuzzy trust training arrays must align")
        self.feature_count = x.shape[1]
        unique = sorted(set(p.tolist()))
        for project in unique:
            mask = p == project
            self.project_quantiles[project] = np.quantile(x[mask], [0.25, 0.50, 0.75], axis=0).T
        self.fallback_lambda = float(np.median(y))
        pooled = np.median(np.stack(list(self.project_quantiles.values())), axis=0)
        for feature in range(self.feature_count):
            memberships = np.vstack([self._membership(v, pooled[feature]) for v in x[:, feature]])
            labels = np.argmax(memberships, axis=1)
            for label_index, label in enumerate(self.LABELS):
                mask = labels == label_index
                count = int(np.sum(mask)); project_count = len(set(p[mask].tolist()))
                if count >= self.minimum_records and project_count >= self.minimum_projects:
                    weights = memberships[mask, label_index] + EPS
                    consequent = float(np.average(y[mask], weights=weights))
                    self.rules[(feature, label)] = (float(np.clip(consequent, 0.25, 1.0)), count, project_count)
        return self

    def predict_lambda(self, axes: Sequence[float]) -> tuple[float, str | None]:
        x = np.asarray(axes, dtype=float)
        if x.shape != (self.feature_count,):
            raise ValueError("fuzzy trust feature count changed")
        if not self.rules:
            return self.fallback_lambda, "insufficient_rule_support"
        pooled = np.median(np.stack(list(self.project_quantiles.values())), axis=0)
        numerator = denominator = 0.0
        for feature in range(self.feature_count):
            membership = self._membership(float(x[feature]), pooled[feature])
            for label_index, label in enumerate(self.LABELS):
                rule = self.rules.get((feature, label))
                if rule is None:
                    continue
                strength = float(membership[label_index])
                numerator += strength * rule[0]; denominator += strength
        if denominator <= EPS:
            return self.fallback_lambda, "zero_membership_support"
        return float(np.clip(numerator / denominator, 0.25, 1.0)), None

    def audit(self) -> dict[str, object]:
        return {
            "membership": "project_quantile3",
            "feature_count": self.feature_count,
            "membership_projects": sorted(self.project_quantiles),
            "minimum_projects": self.minimum_projects,
            "minimum_records": self.minimum_records,
            "fallback_lambda": self.fallback_lambda,
            "rule_count": len(self.rules),
            "rules": [
                {"feature": key[0], "label": key[1], "lambda": value[0], "records": value[1], "projects": value[2]}
                for key, value in sorted(self.rules.items())
            ],
        }
