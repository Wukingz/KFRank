"""Non-fuzzy CVaR file decision head used as a required ablation baseline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression

from .file_anchor_error_expert import project_error_balanced_weights
from .interval_file_error_expert import FileDecisionOutput, _macro_decision_metrics
from .project_interval_type2 import TargetLeakageError
from .robust_fuzzy_rule_utility import (
    ProjectRuleUtility,
    RobustRuleConfig,
    RobustRuleScore,
    score_rule_utility,
)


@dataclass(frozen=True)
class NonFuzzyCVaRConfig:
    c_value: float = 0.10
    gate_thresholds: Tuple[float, ...] = (0.50, 0.65, 0.80)
    margin_bands: Tuple[float, ...] = (0.02, 0.05, 0.10)
    ba_weight: float = 0.25
    mcc_weight: float = 0.75
    robust: RobustRuleConfig = field(
        default_factory=lambda: RobustRuleConfig(
            beta=0.25,
            cvar_alpha=0.80,
            gamma=0.0,
            complexity_lambda=0.0,
            lower_utility_quantile=0.10,
            min_project_support=4,
            max_mean_fou=1.0,
            max_project_loss=0.01,
        )
    )

    def __post_init__(self) -> None:
        if self.c_value <= 0.0:
            raise ValueError("c_value must be positive")
        if not self.gate_thresholds or any(not 0.0 <= value <= 1.0 for value in self.gate_thresholds):
            raise ValueError("gate thresholds must be non-empty probabilities")
        if not self.margin_bands or any(not 0.0 <= value <= 0.5 for value in self.margin_bands):
            raise ValueError("margin bands must be in [0, 0.5]")


@dataclass(frozen=True)
class NonFuzzyGate:
    gate: str
    threshold: float
    margin_band: float
    utility: RobustRuleScore


class NonFuzzyCVaRFileDecisionHead:
    """Project-balanced logistic error gates selected by robust CVaR utility."""

    def __init__(self, config: NonFuzzyCVaRConfig | None = None, random_state: int = 5192) -> None:
        self.config = config or NonFuzzyCVaRConfig()
        self.random_state = int(random_state)
        self.impute_values: np.ndarray | None = None
        self.models: Dict[str, LogisticRegression] = {}
        self.gates: Dict[str, NonFuzzyGate] = {}
        self.candidate_gates: List[NonFuzzyGate] = []
        self.outer_target: str | None = None

    def fit(
        self,
        x: np.ndarray,
        labels: Sequence[int],
        anchor_scores: Sequence[float],
        projects: Sequence[str],
        *,
        outer_target: str,
        release_ids: Sequence[str] | None = None,
    ) -> "NonFuzzyCVaRFileDecisionHead":
        x = np.asarray(x, dtype=float)
        y = np.asarray(labels, dtype=int)
        anchor = np.asarray(anchor_scores, dtype=float)
        project_array = np.asarray([str(value) for value in projects], dtype=object)
        if x.ndim != 2 or len(x) != len(y) or len(x) != len(anchor) or len(x) != len(project_array):
            raise ValueError("file arrays must have aligned rows")
        if str(outer_target) in set(project_array.tolist()):
            raise TargetLeakageError("outer target is present in non-fuzzy gate training rows")
        releases = None
        if release_ids is not None:
            releases = np.asarray([str(value) for value in release_ids], dtype=object)
            if len(releases) != len(x):
                raise ValueError("release_ids and x must have aligned rows")
        clean = x.copy()
        clean[~np.isfinite(clean)] = np.nan
        self.impute_values = np.nanmedian(clean, axis=0)
        if np.any(~np.isfinite(self.impute_values)):
            raise ValueError("non-fuzzy features contain an all-missing column")
        clean = self._transform(x)
        anchor_positive = anchor >= 0.5
        models: Dict[str, LogisticRegression] = {}
        gates: Dict[str, NonFuzzyGate] = {}
        all_candidates: List[NonFuzzyGate] = []
        for gate, side, target in (
            ("fn", ~anchor_positive, y),
            ("fp", anchor_positive, 1 - y),
        ):
            gate_y = target[side]
            if len(gate_y) == 0 or len(np.unique(gate_y)) != 2:
                continue
            weights, _audit = project_error_balanced_weights(
                project_array[side].tolist(), gate_y, 0.50
            )
            model = LogisticRegression(
                C=self.config.c_value,
                class_weight=None,
                solver="liblinear",
                max_iter=400,
                random_state=self.random_state + (1 if gate == "fn" else 2),
            )
            model.fit(clean[side], gate_y, sample_weight=weights)
            probability = model.predict_proba(clean)[:, 1]
            candidates: List[NonFuzzyGate] = []
            for threshold in self.config.gate_thresholds:
                for margin in self.config.margin_bands:
                    mask = side & (np.abs(anchor - 0.5) <= margin) & (probability >= threshold)
                    score = self._score_mask(
                        f"nonfuzzy-{gate}-t{threshold:.2f}-b{margin:.2f}",
                        gate,
                        mask,
                        y,
                        anchor_positive,
                        project_array,
                        releases,
                    )
                    candidates.append(NonFuzzyGate(gate, threshold, margin, score))
            all_candidates.extend(candidates)
            safe = [candidate for candidate in candidates if candidate.utility.eligible]
            if safe:
                gates[gate] = max(
                    safe,
                    key=lambda item: (
                        item.utility.robust_lower_utility,
                        item.utility.robust_score,
                        -item.threshold,
                        -item.margin_band,
                    ),
                )
                models[gate] = model
        self.models = models
        self.gates = gates
        self.candidate_gates = all_candidates
        self.outer_target = str(outer_target)
        return self

    def predict(self, x: np.ndarray, anchor_scores: Sequence[float]) -> FileDecisionOutput:
        if self.impute_values is None:
            raise RuntimeError("NonFuzzyCVaRFileDecisionHead is not fitted")
        clean = self._transform(np.asarray(x, dtype=float))
        anchor = np.asarray(anchor_scores, dtype=float)
        if len(clean) != len(anchor):
            raise ValueError("x and anchor_scores must align")
        anchor_decisions = anchor >= 0.5
        fn_gate = np.zeros(len(anchor), dtype=bool)
        fp_gate = np.zeros(len(anchor), dtype=bool)
        fired: List[List[str]] = [[] for _ in range(len(anchor))]
        for gate, selected in self.gates.items():
            probability = self.models[gate].predict_proba(clean)[:, 1]
            side = ~anchor_decisions if gate == "fn" else anchor_decisions
            mask = (
                side
                & (np.abs(anchor - 0.5) <= selected.margin_band)
                & (probability >= selected.threshold)
            )
            if gate == "fn":
                fn_gate = mask
            else:
                fp_gate = mask
            for index in np.flatnonzero(mask):
                fired[int(index)].append(selected.utility.rule_id)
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
            max_fou=np.zeros(len(anchor), dtype=float),
        )

    def gate_records(self) -> List[Dict[str, object]]:
        return [
            {
                "outer_target": self.outer_target or "",
                "gate": gate,
                "threshold": selected.threshold,
                "margin_band": selected.margin_band,
                **selected.utility.as_record(),
            }
            for gate, selected in sorted(self.gates.items())
        ]

    def candidate_records(self) -> List[Dict[str, object]]:
        selected = set(self.gates.values())
        return [
            {
                "outer_target": self.outer_target or "",
                "gate": candidate.gate,
                "threshold": candidate.threshold,
                "margin_band": candidate.margin_band,
                "selected": candidate in selected,
                **candidate.utility.as_record(),
            }
            for candidate in self.candidate_gates
        ]

    def _transform(self, x: np.ndarray) -> np.ndarray:
        assert self.impute_values is not None
        result = np.asarray(x, dtype=float).copy()
        bad = ~np.isfinite(result)
        if np.any(bad):
            result[bad] = np.broadcast_to(self.impute_values, result.shape)[bad]
        return result

    def _score_mask(self, rule_id, gate, mask, labels, anchor_decisions, projects, releases):
        rows: List[ProjectRuleUtility] = []
        for project in sorted(set(projects.tolist())):
            project_mask = projects == project
            project_releases = None if releases is None else releases[project_mask]
            before = _macro_decision_metrics(
                labels[project_mask], anchor_decisions[project_mask], project_releases
            )
            after_decisions = anchor_decisions[project_mask].copy()
            local = mask[project_mask]
            after_decisions[local] = gate == "fn"
            after = _macro_decision_metrics(labels[project_mask], after_decisions, project_releases)
            delta_ba = after["BA"] - before["BA"]
            delta_mcc = after["MCC"] - before["MCC"]
            gain = (
                self.config.ba_weight * delta_ba
                + self.config.mcc_weight * delta_mcc
            ) / (self.config.ba_weight + self.config.mcc_weight)
            rows.append(
                ProjectRuleUtility(
                    project=project,
                    metric_gain=gain,
                    support=float(np.mean(local)),
                    mean_fou=0.0,
                    worst_metric_delta=min(delta_ba, delta_mcc),
                )
            )
        return score_rule_utility(rule_id, rows, 1, self.config.robust)
