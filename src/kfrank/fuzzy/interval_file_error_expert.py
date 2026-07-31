"""Interval Type-2 FN/FP decision head anchored to protected v5.4 scores.

This module never changes the continuous anchor probability.  It learns only
classification corrections for false-negative and false-positive risk, so AUC
remains exactly the protected anchor AUC.  Rules are retained only when their
project-balanced robust utility passes CVaR, FOU, support, and per-project
safety gates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .metrics import ba_score, confusion, mcc_score
from .project_interval_type2 import (
    IntervalMembership,
    ProjectIntervalType2Fuzzifier,
)
from .robust_fuzzy_rule_utility import (
    ProjectRuleUtility,
    RobustRuleConfig,
    RobustRuleScore,
    interval_rule_firing,
    score_rule_utility,
)


@dataclass(frozen=True)
class IntervalFileHeadConfig:
    membership_mode: str = "it2"
    membership: str = "quantile3"
    lower_quantile: float = 0.10
    upper_quantile: float = 0.90
    min_lower_firing: float = 0.50
    max_sample_fou: float = 0.25
    max_rules_per_gate: int = 4
    pair_seed_rules_per_gate: int = 4
    safety_fallback_enabled: bool = True
    ba_weight: float = 0.25
    mcc_weight: float = 0.75
    robust: RobustRuleConfig = field(
        default_factory=lambda: RobustRuleConfig(
            beta=1.0,
            cvar_alpha=0.80,
            gamma=0.10,
            complexity_lambda=0.001,
            lower_utility_quantile=0.10,
            min_project_support=4,
            min_activation_support=0.0,
            max_mean_fou=0.40,
            max_project_loss=0.01,
        )
    )

    def __post_init__(self) -> None:
        if self.membership_mode not in {"it2", "type1"}:
            raise ValueError("membership_mode must be 'it2' or 'type1'")
        if not 0.0 <= self.min_lower_firing <= 1.0:
            raise ValueError("min_lower_firing must be in [0, 1]")
        if not 0.0 <= self.max_sample_fou <= 1.0:
            raise ValueError("max_sample_fou must be in [0, 1]")
        if self.max_rules_per_gate < 1:
            raise ValueError("max_rules_per_gate must be positive")
        if self.pair_seed_rules_per_gate < 0:
            raise ValueError("pair_seed_rules_per_gate must be non-negative")
        if self.ba_weight < 0 or self.mcc_weight < 0:
            raise ValueError("metric weights must be non-negative")
        if self.ba_weight + self.mcc_weight <= 0:
            raise ValueError("at least one metric weight must be positive")


@dataclass(frozen=True)
class FileIntervalRule:
    rule_id: str
    gate: str
    conditions: Tuple[Tuple[int, int], ...]
    condition_text: str
    utility: RobustRuleScore
    training_flip_count: int


@dataclass(frozen=True)
class FileDecisionOutput:
    anchor_scores: np.ndarray
    anchor_decisions: np.ndarray
    decisions: np.ndarray
    fn_gate: np.ndarray
    fp_gate: np.ndarray
    fallback: np.ndarray
    fired_rule_ids: Tuple[Tuple[str, ...], ...]
    max_fou: np.ndarray


@dataclass(frozen=True)
class _Candidate:
    rule: FileIntervalRule
    mask: np.ndarray
    fou: np.ndarray


def _decision_metrics(labels: np.ndarray, decisions: np.ndarray) -> Dict[str, float]:
    tp, tn, fp, fn = confusion(
        labels.astype(int).tolist(), decisions.astype(float).tolist(), 0.5
    )
    return {"BA": ba_score(tp, tn, fp, fn), "MCC": mcc_score(tp, tn, fp, fn)}


def _macro_decision_metrics(
    labels: np.ndarray,
    decisions: np.ndarray,
    releases: np.ndarray | None,
) -> Dict[str, float]:
    """Evaluate release metrics first, then macro-average within a project."""
    if releases is None:
        return _decision_metrics(labels, decisions)
    values = []
    for release in sorted(set(releases.tolist())):
        mask = releases == release
        values.append(_decision_metrics(labels[mask], decisions[mask]))
    if not values:
        return {"BA": 0.0, "MCC": 0.0}
    return {
        metric: float(np.mean([row[metric] for row in values]))
        for metric in ("BA", "MCC")
    }


class IntervalFileDecisionHead:
    """Learn auditable IT2 rules that correct v5.4 classification decisions."""

    def __init__(
        self,
        config: IntervalFileHeadConfig | None = None,
        random_state: int = 5190,
    ) -> None:
        self.config = config or IntervalFileHeadConfig()
        self.random_state = int(random_state)
        self.fuzzifier: ProjectIntervalType2Fuzzifier | None = None
        self.feature_names: List[str] = []
        self.rules: List[FileIntervalRule] = []
        self.candidate_rules: List[FileIntervalRule] = []
        self.gate_scores: Dict[str, RobustRuleScore] = {}
        self.outer_target: str | None = None

    def fit(
        self,
        x: np.ndarray,
        labels: Sequence[int],
        anchor_scores: Sequence[float],
        projects: Sequence[str],
        feature_names: Sequence[str],
        *,
        outer_target: str,
        release_ids: Sequence[str] | None = None,
    ) -> "IntervalFileDecisionHead":
        x = np.asarray(x, dtype=float)
        y = np.asarray(labels, dtype=int)
        anchor = np.asarray(anchor_scores, dtype=float)
        project_array = np.asarray([str(value) for value in projects], dtype=object)
        if x.ndim != 2 or len(x) != len(y) or len(x) != len(anchor):
            raise ValueError("x, labels, and anchor_scores must have aligned rows")
        if len(project_array) != len(x):
            raise ValueError("projects and x must have aligned rows")
        release_array = None
        if release_ids is not None:
            release_array = np.asarray([str(value) for value in release_ids], dtype=object)
            if len(release_array) != len(x):
                raise ValueError("release_ids and x must have aligned rows")
        if np.any((y != 0) & (y != 1)):
            raise ValueError("labels must be binary")
        if np.any(~np.isfinite(anchor)) or np.any((anchor < 0.0) | (anchor > 1.0)):
            raise ValueError("anchor scores must be finite probabilities")
        self.feature_names = list(feature_names)
        self.outer_target = str(outer_target)
        self.fuzzifier = ProjectIntervalType2Fuzzifier(
            membership=self.config.membership,
            lower_quantile=self.config.lower_quantile,
            upper_quantile=self.config.upper_quantile,
            min_source_projects=max(2, min(self.config.robust.min_project_support, len(set(project_array)))),
            min_project_rows=2,
            random_state=self.random_state,
        ).fit(
            x,
            project_array.tolist(),
            self.feature_names,
            y,
            outer_target=self.outer_target,
        )
        memberships = self._memberships(x)
        anchor_decisions = anchor >= 0.5
        single_candidates: Dict[str, List[_Candidate]] = {"fn": [], "fp": []}
        for gate in ("fn", "fp"):
            for feature_index, feature_name in enumerate(self.feature_names):
                for term_index, term in enumerate(self.fuzzifier.terms):
                    candidate = self._candidate(
                        gate,
                        ((feature_index, term_index),),
                        f"{feature_name} is {term}",
                        memberships,
                        y,
                        anchor_decisions,
                        project_array,
                        release_array,
                    )
                    single_candidates[gate].append(candidate)

        all_candidates: Dict[str, List[_Candidate]] = {"fn": [], "fp": []}
        for gate in ("fn", "fp"):
            singles = sorted(
                single_candidates[gate],
                key=lambda item: (
                    item.rule.utility.eligible,
                    item.rule.utility.robust_lower_utility,
                    item.rule.utility.robust_score,
                    item.rule.rule_id,
                ),
                reverse=True,
            )
            all_candidates[gate].extend(singles)
            seeds = [item for item in singles if item.rule.utility.eligible][
                : self.config.pair_seed_rules_per_gate
            ]
            for left, right in combinations(seeds, 2):
                conditions = tuple(sorted(set(left.rule.conditions + right.rule.conditions)))
                if len(conditions) != 2 or conditions[0][0] == conditions[1][0]:
                    continue
                text = f"{left.rule.condition_text} AND {right.rule.condition_text}"
                all_candidates[gate].append(
                    self._candidate(
                        gate,
                        conditions,
                        text,
                        memberships,
                        y,
                        anchor_decisions,
                        project_array,
                        release_array,
                    )
                )

        selected: List[FileIntervalRule] = []
        gate_scores: Dict[str, RobustRuleScore] = {}
        for gate in ("fn", "fp"):
            gate_rules, gate_score = self._select_safe_union(
                gate,
                all_candidates[gate],
                y,
                anchor_decisions,
                project_array,
                release_array,
            )
            selected.extend(gate_rules)
            if gate_score is not None:
                gate_scores[gate] = gate_score
        self.rules = selected
        self.candidate_rules = [
            candidate.rule
            for gate in ("fn", "fp")
            for candidate in all_candidates[gate]
        ]
        self.gate_scores = gate_scores
        return self

    def predict(self, x: np.ndarray, anchor_scores: Sequence[float]) -> FileDecisionOutput:
        if self.fuzzifier is None:
            raise RuntimeError("IntervalFileDecisionHead is not fitted")
        anchor = np.asarray(anchor_scores, dtype=float)
        if len(anchor) != len(x):
            raise ValueError("x and anchor_scores must have aligned rows")
        memberships = self._memberships(np.asarray(x, dtype=float))
        anchor_decisions = anchor >= 0.5
        fn_gate = np.zeros(len(anchor), dtype=bool)
        fp_gate = np.zeros(len(anchor), dtype=bool)
        max_fou = np.zeros(len(anchor), dtype=float)
        fired: List[List[str]] = [[] for _ in range(len(anchor))]
        for rule in self.rules:
            mask, fou = self._activation(rule.conditions, memberships)
            if self.config.safety_fallback_enabled and not rule.utility.eligible:
                continue
            if rule.gate == "fn":
                mask &= ~anchor_decisions
                fn_gate |= mask
            else:
                mask &= anchor_decisions
                fp_gate |= mask
            max_fou[mask] = np.maximum(max_fou[mask], fou[mask])
            for index in np.flatnonzero(mask):
                fired[int(index)].append(rule.rule_id)
        decisions = anchor_decisions.copy()
        decisions[fn_gate] = True
        decisions[fp_gate] = False
        changed = fn_gate | fp_gate
        return FileDecisionOutput(
            anchor_scores=anchor.copy(),
            anchor_decisions=anchor_decisions,
            decisions=decisions,
            fn_gate=fn_gate,
            fp_gate=fp_gate,
            fallback=~changed,
            fired_rule_ids=tuple(tuple(values) for values in fired),
            max_fou=max_fou,
        )

    def rule_records(self) -> List[Dict[str, object]]:
        return [
            {
                "outer_target": self.outer_target or "",
                "gate": rule.gate,
                "conditions": rule.condition_text,
                "training_flip_count": rule.training_flip_count,
                **rule.utility.as_record(),
            }
            for rule in self.rules
        ]

    def candidate_records(self) -> List[Dict[str, object]]:
        return [
            {
                "outer_target": self.outer_target or "",
                "gate": rule.gate,
                "conditions": rule.condition_text,
                "training_flip_count": rule.training_flip_count,
                "selected": rule in self.rules,
                **rule.utility.as_record(),
            }
            for rule in self.candidate_rules
        ]

    def _memberships(self, x: np.ndarray) -> IntervalMembership:
        assert self.fuzzifier is not None
        if self.config.membership_mode == "type1":
            membership = self.fuzzifier.transform_type1(x)
            return IntervalMembership(membership, membership.copy())
        return self.fuzzifier.transform(x)

    def _candidate(
        self,
        gate: str,
        conditions: Tuple[Tuple[int, int], ...],
        text: str,
        memberships: IntervalMembership,
        labels: np.ndarray,
        anchor_decisions: np.ndarray,
        projects: np.ndarray,
        releases: np.ndarray | None,
    ) -> _Candidate:
        mask, fou = self._activation(conditions, memberships)
        mask &= ~anchor_decisions if gate == "fn" else anchor_decisions
        rule_id = f"file-{gate}-" + "-".join(f"f{f}t{t}" for f, t in conditions)
        utility = self._score_mask(
            rule_id, gate, mask, fou, labels, anchor_decisions, projects, releases,
            len(conditions)
        )
        return _Candidate(
            FileIntervalRule(rule_id, gate, conditions, text, utility, int(np.sum(mask))),
            mask,
            fou,
        )

    def _activation(
        self,
        conditions: Tuple[Tuple[int, int], ...],
        memberships: IntervalMembership,
    ) -> Tuple[np.ndarray, np.ndarray]:
        firing = interval_rule_firing(memberships, conditions)
        lower = firing.lower.reshape(len(firing.lower), -1)[:, 0]
        fou = firing.fou.reshape(len(firing.fou), -1)[:, 0]
        active = lower >= self.config.min_lower_firing
        if self.config.safety_fallback_enabled:
            active &= fou <= self.config.max_sample_fou
        return active, fou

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
        project_rows: List[ProjectRuleUtility] = []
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
            metric_gain = (
                self.config.ba_weight * delta_ba
                + self.config.mcc_weight * delta_mcc
            ) / (self.config.ba_weight + self.config.mcc_weight)
            project_rows.append(
                ProjectRuleUtility(
                    project=project,
                    metric_gain=metric_gain,
                    support=float(np.mean(local_flip)),
                    mean_fou=float(np.mean(fou[project_mask][local_flip]))
                    if np.any(local_flip)
                    else 0.0,
                    worst_metric_delta=min(delta_ba, delta_mcc),
                )
            )
        return score_rule_utility(rule_id, project_rows, complexity, self.config.robust)

    def _select_safe_union(
        self,
        gate: str,
        candidates: Sequence[_Candidate],
        labels: np.ndarray,
        anchor_decisions: np.ndarray,
        projects: np.ndarray,
        releases: np.ndarray | None,
    ) -> Tuple[List[FileIntervalRule], RobustRuleScore | None]:
        ordered = sorted(
            (
                item for item in candidates
                if item.rule.utility.eligible
                or (
                    not self.config.safety_fallback_enabled
                    and item.rule.utility.robust_score > 0.0
                )
            ),
            key=lambda item: (
                item.rule.utility.robust_lower_utility,
                item.rule.utility.robust_score,
                item.rule.rule_id,
            ),
            reverse=True,
        )
        selected: List[FileIntervalRule] = []
        union_mask = np.zeros(len(labels), dtype=bool)
        union_fou = np.zeros(len(labels), dtype=float)
        union_score: RobustRuleScore | None = None
        for candidate in ordered:
            proposed_mask = union_mask | candidate.mask
            proposed_fou = np.maximum(union_fou, candidate.fou * candidate.mask)
            score = self._score_mask(
                f"file-{gate}-selected-union",
                gate,
                proposed_mask,
                proposed_fou,
                labels,
                anchor_decisions,
                projects,
                releases,
                sum(len(rule.conditions) for rule in selected) + len(candidate.rule.conditions),
            )
            if self.config.safety_fallback_enabled and not score.eligible:
                continue
            if union_score is not None and score.robust_lower_utility <= union_score.robust_lower_utility + 1e-12:
                continue
            selected.append(candidate.rule)
            union_mask = proposed_mask
            union_fou = proposed_fou
            union_score = score
            if len(selected) >= self.config.max_rules_per_gate:
                break
        return selected, union_score
