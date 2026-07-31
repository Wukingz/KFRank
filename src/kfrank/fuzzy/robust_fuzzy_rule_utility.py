"""Distributionally robust rule utility and safe IT2 activation.

Utilities are aggregated with one vote per source project.  The objective
combines mean utility, empirical downside CVaR, FOU width, and rule complexity.
Eligibility is stricter than a positive mean: the lower project-utility
quantile must remain positive after uncertainty penalties, project support
must be sufficient, and no source project may exceed the preregistered loss.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

from .project_interval_type2 import IntervalMembership


@dataclass(frozen=True)
class ProjectRuleUtility:
    project: str
    metric_gain: float
    safety_penalty: float = 0.0
    support: float = 1.0
    mean_fou: float = 0.0
    worst_metric_delta: float | None = None

    @property
    def utility(self) -> float:
        return float(self.metric_gain) - float(self.safety_penalty)


@dataclass(frozen=True)
class RobustRuleConfig:
    beta: float = 1.0
    cvar_alpha: float = 0.80
    gamma: float = 0.10
    complexity_lambda: float = 0.001
    lower_utility_quantile: float = 0.10
    min_project_support: int = 4
    min_activation_support: float = 0.0
    max_mean_fou: float = 0.40
    max_project_loss: float = 0.01

    def __post_init__(self) -> None:
        if self.beta < 0 or self.gamma < 0 or self.complexity_lambda < 0:
            raise ValueError("utility penalties must be non-negative")
        if not 0.0 <= self.cvar_alpha < 1.0:
            raise ValueError("cvar_alpha must be in [0, 1)")
        if not 0.0 <= self.lower_utility_quantile <= 1.0:
            raise ValueError("lower_utility_quantile must be in [0, 1]")
        if self.min_project_support < 1:
            raise ValueError("min_project_support must be positive")
        if not 0.0 <= self.min_activation_support <= 1.0:
            raise ValueError("min_activation_support must be in [0, 1]")
        if not 0.0 <= self.max_mean_fou <= 1.0:
            raise ValueError("max_mean_fou must be in [0, 1]")
        if self.max_project_loss < 0:
            raise ValueError("max_project_loss must be non-negative")


@dataclass(frozen=True)
class RobustRuleScore:
    rule_id: str
    mean_utility: float
    downside_cvar: float
    lower_project_utility: float
    mean_fou: float
    complexity: int
    robust_score: float
    robust_lower_utility: float
    project_count: int
    supported_project_count: int
    worst_project_utility: float
    eligible: bool
    rejection_reasons: Tuple[str, ...]

    def as_record(self) -> Dict[str, object]:
        return {
            "rule_id": self.rule_id,
            "mean_utility": self.mean_utility,
            "downside_cvar": self.downside_cvar,
            "lower_project_utility": self.lower_project_utility,
            "mean_fou": self.mean_fou,
            "complexity": self.complexity,
            "robust_score": self.robust_score,
            "robust_lower_utility": self.robust_lower_utility,
            "project_count": self.project_count,
            "supported_project_count": self.supported_project_count,
            "worst_project_utility": self.worst_project_utility,
            "eligible": self.eligible,
            "rejection_reasons": ";".join(self.rejection_reasons),
        }


def empirical_upper_cvar(losses: Sequence[float], alpha: float = 0.80) -> float:
    """Return the exact empirical upper-tail CVaR with fractional tail mass."""
    values = np.asarray(losses, dtype=float)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("losses must be a non-empty one-dimensional sequence")
    if np.any(~np.isfinite(values)):
        raise ValueError("losses must be finite")
    if not 0.0 <= alpha < 1.0:
        raise ValueError("alpha must be in [0, 1)")
    descending = np.sort(values)[::-1]
    tail_mass = max((1.0 - alpha) * len(descending), np.finfo(float).eps)
    whole = int(np.floor(tail_mass))
    fraction = tail_mass - whole
    weighted_sum = float(np.sum(descending[:whole]))
    if fraction > 0.0:
        weighted_sum += fraction * float(descending[min(whole, len(descending) - 1)])
    return weighted_sum / tail_mass


def aggregate_project_utilities(
    rows: Sequence[ProjectRuleUtility],
) -> List[ProjectRuleUtility]:
    """Average repeated observations inside a project before robust scoring."""
    if not rows:
        raise ValueError("project utility rows cannot be empty")
    grouped: Dict[str, List[ProjectRuleUtility]] = defaultdict(list)
    for row in rows:
        values = (row.metric_gain, row.safety_penalty, row.support, row.mean_fou)
        if any(not np.isfinite(value) for value in values):
            raise ValueError("project utility values must be finite")
        if row.worst_metric_delta is not None and not np.isfinite(row.worst_metric_delta):
            raise ValueError("worst_metric_delta must be finite when provided")
        if not 0.0 <= row.support <= 1.0 or not 0.0 <= row.mean_fou <= 1.0:
            raise ValueError("support and mean_fou must be in [0, 1]")
        grouped[str(row.project)].append(row)
    result: List[ProjectRuleUtility] = []
    for project in sorted(grouped):
        project_rows = grouped[project]
        result.append(
            ProjectRuleUtility(
                project=project,
                metric_gain=float(np.mean([row.metric_gain for row in project_rows])),
                safety_penalty=float(np.mean([row.safety_penalty for row in project_rows])),
                support=float(np.mean([row.support for row in project_rows])),
                mean_fou=float(np.mean([row.mean_fou for row in project_rows])),
                worst_metric_delta=min(
                    (
                        row.worst_metric_delta
                        for row in project_rows
                        if row.worst_metric_delta is not None
                    ),
                    default=None,
                ),
            )
        )
    return result


def score_rule_utility(
    rule_id: str,
    project_utilities: Sequence[ProjectRuleUtility],
    complexity: int,
    config: RobustRuleConfig,
) -> RobustRuleScore:
    if complexity < 1:
        raise ValueError("rule complexity must be positive")
    rows = aggregate_project_utilities(project_utilities)
    utilities = np.asarray([row.utility for row in rows], dtype=float)
    mean_utility = float(np.mean(utilities))
    downside_losses = np.maximum(-utilities, 0.0)
    downside_cvar = empirical_upper_cvar(downside_losses, config.cvar_alpha)
    mean_fou = float(np.mean([row.mean_fou for row in rows]))
    uncertainty_penalty = config.gamma * mean_fou
    complexity_penalty = config.complexity_lambda * complexity
    robust_score = (
        mean_utility
        - config.beta * downside_cvar
        - uncertainty_penalty
        - complexity_penalty
    )
    lower_project_utility = float(
        np.quantile(utilities, config.lower_utility_quantile)
    )
    robust_lower = min(
        robust_score,
        lower_project_utility - uncertainty_penalty - complexity_penalty,
    )
    supported = sum(row.support > config.min_activation_support for row in rows)
    worst = float(np.min(utilities))
    reasons: List[str] = []
    if robust_lower <= 0.0:
        reasons.append("non_positive_robust_lower_utility")
    if supported < config.min_project_support:
        reasons.append("insufficient_project_support")
    if mean_fou > config.max_mean_fou:
        reasons.append("fou_too_wide")
    metric_safety_violation = any(
        row.worst_metric_delta is not None
        and row.worst_metric_delta < -config.max_project_loss
        for row in rows
    )
    if worst < -config.max_project_loss or metric_safety_violation:
        reasons.append("project_safety_violation")
    return RobustRuleScore(
        rule_id=str(rule_id),
        mean_utility=mean_utility,
        downside_cvar=float(downside_cvar),
        lower_project_utility=lower_project_utility,
        mean_fou=mean_fou,
        complexity=int(complexity),
        robust_score=float(robust_score),
        robust_lower_utility=float(robust_lower),
        project_count=len(rows),
        supported_project_count=supported,
        worst_project_utility=worst,
        eligible=not reasons,
        rejection_reasons=tuple(reasons),
    )


def score_rule_set(
    rules: Mapping[str, Sequence[ProjectRuleUtility]],
    complexities: Mapping[str, int],
    config: RobustRuleConfig,
) -> List[RobustRuleScore]:
    missing = sorted(set(rules) - set(complexities))
    if missing:
        raise ValueError(f"missing rule complexities: {missing}")
    return [
        score_rule_utility(rule_id, rules[rule_id], complexities[rule_id], config)
        for rule_id in sorted(rules)
    ]


def interval_rule_firing(
    memberships: IntervalMembership,
    conditions: Sequence[Tuple[int, int]],
    *,
    t_norm: str = "min",
) -> IntervalMembership:
    """Compute lower/upper firing intervals for indexed rule conditions.

    The returned tensors use shape ``(samples, 1, 1)`` so they retain the same
    validated interval container as ordinary memberships.
    """
    if not conditions:
        raise ValueError("a rule must contain at least one condition")
    if t_norm not in {"min", "product"}:
        raise ValueError("t_norm must be 'min' or 'product'")
    lower_parts: List[np.ndarray] = []
    upper_parts: List[np.ndarray] = []
    for feature_index, term_index in conditions:
        if not 0 <= feature_index < memberships.lower.shape[1]:
            raise IndexError("rule feature index is out of range")
        if not 0 <= term_index < memberships.lower.shape[2]:
            raise IndexError("rule term index is out of range")
        lower_parts.append(memberships.lower[:, feature_index, term_index])
        upper_parts.append(memberships.upper[:, feature_index, term_index])
    lower_stack = np.stack(lower_parts, axis=1)
    upper_stack = np.stack(upper_parts, axis=1)
    if t_norm == "min":
        lower = np.min(lower_stack, axis=1)
        upper = np.min(upper_stack, axis=1)
    else:
        lower = np.prod(lower_stack, axis=1)
        upper = np.prod(upper_stack, axis=1)
    return IntervalMembership(lower[:, None, None], upper[:, None, None])


def safe_rule_gate(
    score: RobustRuleScore,
    firing: IntervalMembership,
    *,
    max_sample_fou: float,
    min_upper_firing: float = 0.0,
) -> np.ndarray:
    """Return the deterministic per-sample gate for an already scored rule."""
    if not 0.0 <= max_sample_fou <= 1.0:
        raise ValueError("max_sample_fou must be in [0, 1]")
    if not 0.0 <= min_upper_firing <= 1.0:
        raise ValueError("min_upper_firing must be in [0, 1]")
    upper = firing.upper.reshape(len(firing.upper), -1)[:, 0]
    width = firing.fou.reshape(len(firing.fou), -1)[:, 0]
    if not score.eligible:
        return np.zeros(len(upper), dtype=bool)
    return (upper > min_upper_firing) & (width <= max_sample_fou)


def bounded_anchor_correction(
    anchor: Sequence[float],
    correction: Sequence[float],
    gate: Sequence[bool],
    *,
    max_abs_correction: float,
    output_bounds: Tuple[float, float] | None = (0.0, 1.0),
) -> np.ndarray:
    """Apply a bounded correction and otherwise return the protected anchor."""
    anchor_array = np.asarray(anchor, dtype=float)
    correction_array = np.asarray(correction, dtype=float)
    gate_array = np.asarray(gate, dtype=bool)
    if anchor_array.shape != correction_array.shape or anchor_array.shape != gate_array.shape:
        raise ValueError("anchor, correction, and gate must have equal shapes")
    if max_abs_correction < 0:
        raise ValueError("max_abs_correction must be non-negative")
    if np.any(~np.isfinite(anchor_array)) or np.any(~np.isfinite(correction_array)):
        raise ValueError("anchor and correction must be finite")
    bounded = np.clip(correction_array, -max_abs_correction, max_abs_correction)
    result = anchor_array + np.where(gate_array, bounded, 0.0)
    if output_bounds is not None:
        lower, upper = output_bounds
        if lower > upper:
            raise ValueError("output_bounds must be ordered")
        result = np.clip(result, lower, upper)
    return result
