"""Hierarchically pooled DR-IT2 file decision head for v5.20F."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np

from .interval_file_error_expert import (
    IntervalFileHeadConfig,
    IntervalFileDecisionHead,
    _macro_decision_metrics,
)
from .robust_fuzzy_rule_utility import ProjectRuleUtility, RobustRuleScore, score_rule_utility


@dataclass(frozen=True)
class HierarchicalPooledFileConfig(IntervalFileHeadConfig):
    """v5.20F partial-pooling and bounded continuous correction settings."""

    shrinkage_pseudo_support: float = 8.0
    correction_cap: float = 0.02

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.shrinkage_pseudo_support < 0.0:
            raise ValueError("shrinkage_pseudo_support must be non-negative")
        if self.correction_cap <= 0.0:
            raise ValueError("correction_cap must be positive")


@dataclass(frozen=True)
class HierarchicalFileDecisionOutput:
    anchor_scores: np.ndarray
    anchor_decisions: np.ndarray
    decision_scores: np.ndarray
    decisions: np.ndarray
    fn_gate: np.ndarray
    fp_gate: np.ndarray
    fallback: np.ndarray
    correction_strength: np.ndarray
    fired_rule_ids: tuple[tuple[str, ...], ...]
    max_fou: np.ndarray


def pool_project_utilities(
    rows: Sequence[ProjectRuleUtility],
    evidence_counts: Sequence[int],
    pseudo_support: float,
) -> List[ProjectRuleUtility]:
    """Shrink sparse project utilities toward an equal-project cluster prior."""

    if len(rows) != len(evidence_counts) or not rows:
        raise ValueError("rows and evidence_counts must be non-empty and aligned")
    if pseudo_support < 0.0:
        raise ValueError("pseudo_support must be non-negative")
    grand = float(np.mean([row.utility for row in rows]))
    output = []
    for row, count in zip(rows, evidence_counts):
        count = max(int(count), 0)
        reliability = count / (count + pseudo_support) if count > 0 else 0.0
        pooled = reliability * row.utility + (1.0 - reliability) * grand
        output.append(ProjectRuleUtility(
            project=row.project,
            metric_gain=pooled,
            support=row.support,
            mean_fou=row.mean_fou,
            # Raw BA/MCC safety remains unpooled so shrinkage cannot hide harm.
            worst_metric_delta=row.worst_metric_delta,
        ))
    return output


class HierarchicalPooledFileDecisionHead(IntervalFileDecisionHead):
    """Use partial-pool rule evidence and continuous, bounded decision repair."""

    def __init__(
        self,
        config: HierarchicalPooledFileConfig | None = None,
        random_state: int = 5200,
    ) -> None:
        super().__init__(config or HierarchicalPooledFileConfig(), random_state)
        self.config: HierarchicalPooledFileConfig
        self.hierarchical_audit: Dict[str, Dict[str, object]] = {}

    def _score_mask(
        self,
        rule_id: str,
        gate: str,
        mask: np.ndarray,
        fou: np.ndarray,
        labels: np.ndarray,
        anchor_decisions: np.ndarray,
        projects: np.ndarray,
        releases: np.ndarray | None,
        complexity: int,
    ) -> RobustRuleScore:
        raw_rows: List[ProjectRuleUtility] = []
        evidence_counts: List[int] = []
        for project in sorted(set(projects.tolist())):
            project_mask = projects == project
            project_releases = None if releases is None else releases[project_mask]
            before = _macro_decision_metrics(
                labels[project_mask], anchor_decisions[project_mask], project_releases
            )
            after_decisions = anchor_decisions[project_mask].copy()
            local_flip = mask[project_mask]
            after_decisions[local_flip] = gate == "fn"
            after = _macro_decision_metrics(
                labels[project_mask], after_decisions, project_releases
            )
            delta_ba = after["BA"] - before["BA"]
            delta_mcc = after["MCC"] - before["MCC"]
            gain = (
                self.config.ba_weight * delta_ba
                + self.config.mcc_weight * delta_mcc
            ) / (self.config.ba_weight + self.config.mcc_weight)
            raw_rows.append(ProjectRuleUtility(
                project=project,
                metric_gain=gain,
                support=float(np.mean(local_flip)),
                mean_fou=float(np.mean(fou[project_mask][local_flip])) if np.any(local_flip) else 0.0,
                worst_metric_delta=min(delta_ba, delta_mcc),
            ))
            evidence_counts.append(int(np.sum(local_flip)))
        pooled = pool_project_utilities(
            raw_rows, evidence_counts, self.config.shrinkage_pseudo_support
        )
        score = score_rule_utility(rule_id, pooled, complexity, self.config.robust)
        self.hierarchical_audit[rule_id] = {
            "rule_id": rule_id,
            "gate": gate,
            "evidence_counts": dict(zip([row.project for row in raw_rows], evidence_counts)),
            "raw_project_utility": {row.project: row.utility for row in raw_rows},
            "pooled_project_utility": {row.project: row.utility for row in pooled},
            "equal_project_cluster_prior": float(np.mean([row.utility for row in raw_rows])),
            **score.as_record(),
        }
        return score

    def predict(
        self, x: np.ndarray, anchor_scores: Sequence[float]
    ) -> HierarchicalFileDecisionOutput:
        if self.fuzzifier is None:
            raise RuntimeError("HierarchicalPooledFileDecisionHead is not fitted")
        anchor = np.asarray(anchor_scores, dtype=float)
        memberships = self._memberships(np.asarray(x, dtype=float))
        anchor_decisions = anchor >= 0.5
        correction = np.zeros(len(anchor), dtype=float)
        max_fou = np.zeros(len(anchor), dtype=float)
        fired: List[List[str]] = [[] for _ in range(len(anchor))]
        for rule in self.rules:
            mask, fou = self._activation(rule.conditions, memberships)
            mask &= ~anchor_decisions if rule.gate == "fn" else anchor_decisions
            support = rule.utility.supported_project_count / max(rule.utility.project_count, 1)
            strength = np.clip(
                rule.utility.robust_lower_utility
                * support
                * np.clip(1.0 - fou, 0.0, 1.0),
                0.0,
                self.config.correction_cap,
            )
            correction += np.where(mask, strength if rule.gate == "fn" else -strength, 0.0)
            max_fou[mask] = np.maximum(max_fou[mask], fou[mask])
            for index in np.flatnonzero(mask):
                fired[int(index)].append(rule.rule_id)
        correction = np.clip(correction, -self.config.correction_cap, self.config.correction_cap)
        decision_scores = np.clip(anchor + correction, 0.0, 1.0)
        decisions = decision_scores >= 0.5
        return HierarchicalFileDecisionOutput(
            anchor_scores=anchor.copy(),
            anchor_decisions=anchor_decisions,
            decision_scores=decision_scores,
            decisions=decisions,
            fn_gate=(~anchor_decisions) & decisions,
            fp_gate=anchor_decisions & (~decisions),
            fallback=np.abs(correction) <= 1e-15,
            correction_strength=correction,
            fired_rule_ids=tuple(tuple(values) for values in fired),
            max_fou=max_fou,
        )
