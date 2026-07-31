"""Budget-aware hierarchical DR-IT2 utilities for v5.20L.

This module contains the label-independent inference algebra and the
project-balanced training utilities.  The expensive nested experiment runner
is deliberately kept separate so these safety-critical calculations can be
unit tested without reading the frozen LineCodeGSeq corpus.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Mapping, Sequence

import numpy as np

from .io_utils import clamp
from .line_pairwise_ranker import rank_percentile
from .robust_fuzzy_rule_utility import (
    ProjectRuleUtility,
    RobustRuleConfig,
    RobustRuleScore,
    score_rule_utility,
)


# Fixed semantic bundles are part of the preregistered hypothesis.  They are
# intentionally small and language-agnostic; no outer data can add/remove a
# feature or rename a bundle.
SEMANTIC_BUNDLES: Mapping[str, tuple[str, ...]] = {
    "attention": (
        "base-risk-normalized",
        "fuzzy-score",
        "final-line-risk",
        "attention-rank-score",
        "file-risk-rank-percentile",
    ),
    "neighborhood": (
        "neighbor-risk-score",
        "neighbor-max-risk",
        "neighbor-delta-risk",
        "local-risk-peak-score",
        "same-file-high-risk-context",
    ),
    "suspicious_control": (
        "suspicious-score",
        "control-score",
        "lexical-bug-token-score",
        "exception-error-score",
        "null-boundary-score",
        "branch-condition-score",
    ),
    "structure": (
        "boundary-check-structural-score",
        "exception-path-structural-score",
        "mutation-structural-score",
        "variable-definition-score",
        "variable-use-score",
        "def-use-balance-score",
    ),
    "non_code": (
        "non-code-score",
        "comment-blank-penalty",
        "annotation-score",
        "punctuation-density-score",
        "identifier-density-score",
    ),
}


@dataclass(frozen=True)
class BudgetPairConfig:
    """Preregistered weighting around the 20% LOC inspection boundary."""

    boundary_percentile: float = 0.80
    boundary_band: float = 0.15
    missed_defect_multiplier: float = 4.0
    occupying_clean_multiplier: float = 3.0
    defect_importance_multiplier: float = 1.0
    loc_cost_multiplier: float = 0.5
    max_pair_weight: float = 12.0

    def __post_init__(self) -> None:
        if not 0.0 < self.boundary_percentile < 1.0:
            raise ValueError("boundary_percentile must be in (0, 1)")
        if not 0.0 < self.boundary_band <= 1.0:
            raise ValueError("boundary_band must be in (0, 1]")
        if self.max_pair_weight <= 0.0:
            raise ValueError("max_pair_weight must be positive")


@dataclass(frozen=True)
class HierarchicalUtilityConfig:
    """Partial-pooling and robust-safety settings for a semantic bundle."""

    shrinkage_pseudo_support: float = 8.0
    min_source_projects: int = 4
    min_direction_consistency: float = 0.75
    max_project_loss: float = 0.003
    robust: RobustRuleConfig = RobustRuleConfig(
        beta=0.50,
        cvar_alpha=0.80,
        gamma=0.02,
        complexity_lambda=0.0005,
        lower_utility_quantile=0.10,
        min_project_support=4,
        min_activation_support=0.0,
        max_mean_fou=0.50,
        max_project_loss=0.003,
    )

    def __post_init__(self) -> None:
        if self.shrinkage_pseudo_support < 0.0:
            raise ValueError("shrinkage_pseudo_support must be non-negative")
        if self.min_source_projects < 1:
            raise ValueError("min_source_projects must be positive")
        if not 0.0 <= self.min_direction_consistency <= 1.0:
            raise ValueError("min_direction_consistency must be in [0, 1]")


@dataclass(frozen=True)
class BundleProjectEvidence:
    project: str
    delta_recall: float
    delta_effort: float
    support: float
    mean_fou: float
    evidence_count: float

    @property
    def utility(self) -> float:
        return float(self.delta_recall - self.delta_effort)


@dataclass(frozen=True)
class HierarchicalBundleScore:
    bundle_id: str
    project_evidence: tuple[BundleProjectEvidence, ...]
    pooled_project_utility: Mapping[str, float]
    direction_consistency: float
    robust_score: RobustRuleScore
    eligible: bool
    rejection_reason: str


@dataclass(frozen=True)
class RankCorrection:
    scores: np.ndarray
    corrected: np.ndarray
    promotion_strength: np.ndarray
    demotion_strength: np.ndarray
    fou_confidence: np.ndarray


@dataclass(frozen=True)
class FilePairEndpoints:
    """Deterministic within-file pair endpoints for one training objective."""

    positive_indices: np.ndarray
    negative_indices: np.ndarray
    positive_rank_percentile: np.ndarray
    negative_rank_percentile: np.ndarray
    boundary_distance: np.ndarray


def construct_file_pair_endpoints(
    labels: Sequence[int],
    anchor_scores: Sequence[float],
    *,
    budget_aware: bool,
    boundary_band: float = 0.15,
    negatives_per_positive: int = 3,
) -> FilePairEndpoints:
    """Construct current-anchor error pairs inside one eligible buggy file.

    Budget-aware pairs retain defects outside or near the exact 20% LOC cutoff
    and clean lines occupying or near that cutoff. Ordinary pairs use every
    defect and hard clean competitors without a budget filter.
    """

    y = np.asarray(labels, dtype=np.int8)
    scores = np.asarray(anchor_scores, dtype=float)
    if y.ndim != 1 or y.shape != scores.shape:
        raise ValueError("labels and anchor_scores must be aligned vectors")
    if not 0.0 < boundary_band <= 1.0:
        raise ValueError("boundary_band must be in (0, 1]")
    if negatives_per_positive < 1:
        raise ValueError("negatives_per_positive must be positive")
    n = len(y)
    if n == 0 or int(y.sum()) == 0 or int((y == 0).sum()) == 0:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=float)
        return FilePairEndpoints(empty_i, empty_i.copy(), empty_f, empty_f.copy(), empty_f.copy())
    order = np.argsort(-scores, kind="stable")
    position = np.empty(n, dtype=np.int64)
    position[order] = np.arange(n)
    percentile = 1.0 - position / max(n - 1, 1)
    top_k = max(1, int(math.ceil(0.20 * n)))
    boundary_position = top_k - 1
    band = max(1, int(math.ceil(boundary_band * n)))
    positives = np.flatnonzero(y == 1)
    negatives = np.flatnonzero(y == 0)
    if budget_aware:
        positives = positives[position[positives] >= max(0, boundary_position - band)]
        boundary_negatives = negatives[
            position[negatives] <= min(n - 1, boundary_position + band)
        ]
        # Very small or pathological files can have no clean line in the band;
        # retain the closest clean competitors instead of constructing an
        # invalid empty pool.
        if len(boundary_negatives):
            negatives = boundary_negatives
    positive_rows: list[int] = []
    negative_rows: list[int] = []
    distances: list[float] = []
    for positive in positives.tolist():
        pool = negatives
        ahead = pool[position[pool] < position[positive]]
        if budget_aware and len(ahead):
            pool = ahead
        proposed = sorted(
            pool.tolist(),
            key=lambda index: (
                abs(int(position[index]) - boundary_position),
                abs(int(position[index]) - int(position[positive])),
                int(position[index]),
                index,
            ),
        )
        priority = [
            min(pool.tolist(), key=lambda index: (int(position[index]), index)),
            min(pool.tolist(), key=lambda index: (abs(scores[index] - scores[positive]), index)),
            *proposed,
        ]
        chosen: list[int] = []
        for negative in priority:
            if negative not in chosen:
                chosen.append(negative)
            if len(chosen) >= negatives_per_positive:
                break
        for negative in chosen:
            positive_rows.append(positive)
            negative_rows.append(negative)
            distances.append(
                min(
                    abs(int(position[positive]) - boundary_position),
                    abs(int(position[negative]) - boundary_position),
                ) / max(n, 1)
            )
    p = np.asarray(positive_rows, dtype=np.int64)
    q = np.asarray(negative_rows, dtype=np.int64)
    return FilePairEndpoints(
        positive_indices=p,
        negative_indices=q,
        positive_rank_percentile=percentile[p],
        negative_rank_percentile=percentile[q],
        boundary_distance=np.asarray(distances, dtype=float),
    )


def budget_aware_pair_weights(
    positive_rank_percentile: Sequence[float],
    negative_rank_percentile: Sequence[float],
    file_loc_score: Sequence[float],
    *,
    defect_importance: Sequence[float] | None = None,
    base_weights: Sequence[float] | None = None,
    config: BudgetPairConfig | None = None,
) -> np.ndarray:
    """Weight pairs by boundary distance and the current ranking error.

    Rank percentiles use one for the top-ranked line.  The most important pair
    therefore has a defective endpoint below 0.80 and/or a clean endpoint at
    or above 0.80.  A triangular boundary kernel gives extra weight to pairs
    close enough to change Recall20LOC with a bounded correction.
    """

    cfg = config or BudgetPairConfig()
    positive = np.asarray(positive_rank_percentile, dtype=float)
    negative = np.asarray(negative_rank_percentile, dtype=float)
    loc = np.asarray(file_loc_score, dtype=float)
    if positive.shape != negative.shape or positive.shape != loc.shape:
        raise ValueError("pair arrays must have equal shapes")
    if positive.ndim != 1:
        raise ValueError("pair arrays must be one-dimensional")
    importance = (
        np.ones_like(positive)
        if defect_importance is None
        else np.asarray(defect_importance, dtype=float)
    )
    base = (
        np.ones_like(positive)
        if base_weights is None
        else np.asarray(base_weights, dtype=float)
    )
    if importance.shape != positive.shape or base.shape != positive.shape:
        raise ValueError("optional pair arrays must align")

    boundary = cfg.boundary_percentile
    positive_near = np.maximum(0.0, 1.0 - np.abs(positive - boundary) / cfg.boundary_band)
    negative_near = np.maximum(0.0, 1.0 - np.abs(negative - boundary) / cfg.boundary_band)
    missed_defect = (positive < boundary).astype(float)
    occupying_clean = (negative >= boundary).astype(float)
    ranking_error = (negative >= positive).astype(float)
    # Larger files have more possible wasted inspection lines; file-loc-score
    # is already clipped to [0, 1] by the frozen feature builder.
    loc_cost = np.clip(loc, 0.0, 1.0)
    multiplier = (
        1.0
        + cfg.missed_defect_multiplier * missed_defect * (0.5 + 0.5 * positive_near)
        + cfg.occupying_clean_multiplier * occupying_clean * (0.5 + 0.5 * negative_near)
        + ranking_error * (positive_near + negative_near)
        + cfg.defect_importance_multiplier * np.clip(importance, 0.0, 1.0)
        + cfg.loc_cost_multiplier * loc_cost
    )
    return np.clip(base * multiplier, 0.0, cfg.max_pair_weight * np.maximum(base, 1e-12))


def score_hierarchical_bundle(
    bundle_id: str,
    evidence: Sequence[BundleProjectEvidence],
    *,
    complexity: int,
    config: HierarchicalUtilityConfig | None = None,
) -> HierarchicalBundleScore:
    """Shrink sparse project effects, then apply CVaR/FOU safety scoring."""

    cfg = config or HierarchicalUtilityConfig()
    records = tuple(evidence)
    if not records:
        raise ValueError("bundle evidence cannot be empty")
    if len({item.project for item in records}) != len(records):
        raise ValueError("bundle evidence must contain one row per project")
    utilities = np.asarray([item.utility for item in records], dtype=float)
    # The cluster-level prior is an equal-project mean. Evidence counts control
    # only how strongly each project shrinks toward that prior; they must not
    # let a large project dominate the cross-project rule-cluster utility.
    grand = float(np.mean(utilities))
    pooled: Dict[str, float] = {}
    project_rows: list[ProjectRuleUtility] = []
    for item in records:
        reliability = item.evidence_count / (
            item.evidence_count + cfg.shrinkage_pseudo_support
        ) if item.evidence_count > 0.0 else 0.0
        value = float(reliability * item.utility + (1.0 - reliability) * grand)
        pooled[item.project] = value
        project_rows.append(
            ProjectRuleUtility(
                project=item.project,
                metric_gain=value,
                support=float(item.support),
                mean_fou=float(item.mean_fou),
                worst_metric_delta=min(float(item.delta_recall), -float(item.delta_effort)),
            )
        )
    nonzero = [value for value in pooled.values() if abs(value) > 1e-12]
    if nonzero:
        direction = 1.0 if float(np.median(nonzero)) > 0.0 else -1.0
        consistency = float(np.mean([direction * value > 0.0 for value in nonzero]))
    else:
        consistency = 0.0
    robust = score_rule_utility(bundle_id, project_rows, complexity, cfg.robust)
    supported = sum(item.support > 0.0 for item in records)
    unsafe = any(
        item.delta_recall < -cfg.max_project_loss
        or item.delta_effort > cfg.max_project_loss
        for item in records
    )
    if supported < cfg.min_source_projects:
        reason = "insufficient_project_support"
    elif consistency < cfg.min_direction_consistency:
        reason = "inconsistent_project_direction"
    elif unsafe:
        reason = "inner_project_safety_violation"
    elif not robust.eligible:
        reason = "nonpositive_or_unsafe_robust_lower_utility"
    else:
        reason = ""
    return HierarchicalBundleScore(
        bundle_id=bundle_id,
        project_evidence=records,
        pooled_project_utility=pooled,
        direction_consistency=consistency,
        robust_score=robust,
        eligible=not reason,
        rejection_reason=reason,
    )


def integrate_budget_aware_ranks(
    anchor_scores: Sequence[float],
    utility_scores: Sequence[float],
    fou_width: Sequence[float],
    *,
    robust_lower_utility: float,
    project_support_fraction: float,
    eta_positive: float,
    eta_negative: float,
    correction_cap: float,
    fallback_enabled: bool = True,
) -> RankCorrection:
    """Apply bounded promote/demote corrections around the v5.4 anchor.

    The transformation is label-free and rank based.  Negative or unsupported
    evidence deterministically returns the protected anchor when fallback is
    enabled.  FOU confidence can only reduce, never amplify, a correction.
    """

    anchor = np.asarray(anchor_scores, dtype=float)
    utility = np.asarray(utility_scores, dtype=float)
    fou = np.asarray(fou_width, dtype=float)
    if anchor.shape != utility.shape or anchor.shape != fou.shape or anchor.ndim != 1:
        raise ValueError("anchor, utility, and FOU arrays must be aligned vectors")
    if correction_cap < 0.0 or eta_positive < 0.0 or eta_negative < 0.0:
        raise ValueError("correction magnitudes must be non-negative")
    anchor_rank = rank_percentile(anchor)
    utility_rank = rank_percentile(utility)
    fou_confidence = np.clip(1.0 - fou, 0.0, 1.0)
    positive_evidence = float(robust_lower_utility) > 0.0
    support_gate = clamp(project_support_fraction)
    if fallback_enabled and not positive_evidence:
        zeros = np.zeros_like(anchor_rank)
        return RankCorrection(anchor.copy(), np.zeros(len(anchor), dtype=bool), zeros, zeros, fou_confidence)
    # The robust lower utility is a safety gate, not an amplitude knob: metric
    # utilities around 1e-3 must not be numerically erased.  Cross-project
    # support and per-sample FOU determine strength after the gate opens.
    gate = support_gate
    promote = np.maximum(utility_rank - anchor_rank, 0.0) * fou_confidence
    demote = np.maximum(anchor_rank - utility_rank, 0.0) * fou_confidence
    delta = gate * (eta_positive * promote - eta_negative * demote)
    delta = np.clip(delta, -correction_cap, correction_cap)
    scores = np.clip(anchor + delta, 0.0, 1.0)
    return RankCorrection(
        scores=scores,
        corrected=np.abs(delta) > 1e-12,
        promotion_strength=gate * eta_positive * promote,
        demotion_strength=gate * eta_negative * demote,
        fou_confidence=fou_confidence,
    )
