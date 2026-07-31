"""Project-conditioned, rejectable single-action selector for KFRank v5.28."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

from .dual_horizon_sequential import (
    EPS,
    IT2ContinuationController,
    SequentialAction,
    apply_swap,
)


DESCRIPTOR_FEATURE_INDEXES = (4, 5, 6, 7, 8, 9, 10, 11, 14, 15, 16)


def hierarchical_action_weights(actions: Sequence[SequentialAction]) -> np.ndarray:
    """Project/release/file equal weights, normalized to mean one."""
    if not actions:
        return np.empty(0)
    projects = sorted({action.project for action in actions})
    weights = np.zeros(len(actions), dtype=float)
    for project in projects:
        pidx = [i for i, action in enumerate(actions) if action.project == project]
        releases = sorted({actions[i].release for i in pidx})
        for release in releases:
            ridx = [i for i in pidx if actions[i].release == release]
            files = sorted({actions[i].filename for i in ridx})
            for filename in files:
                indexes = [i for i in ridx if actions[i].filename == filename]
                value = 1.0 / max(len(projects) * len(releases) * len(files) * len(indexes), 1)
                weights[indexes] = value
    return weights / max(float(np.mean(weights)), EPS)


def beneficial_labels(actions: Sequence[SequentialAction]) -> np.ndarray:
    return np.asarray([
        int(
            float(action.delta_recall or 0.0) >= 0.0
            and float(action.delta_effort or 0.0) <= 0.0
            and (
                float(action.delta_recall or 0.0) > 0.0
                or float(action.delta_effort or 0.0) < 0.0
            )
        )
        for action in actions
    ], dtype=np.int8)


class UnlabeledProjectDescriptor:
    """Distribution descriptor using candidate features only; never reads labels."""

    def __init__(self, feature_indexes: Sequence[int] = DESCRIPTOR_FEATURE_INDEXES) -> None:
        self.feature_indexes = tuple(map(int, feature_indexes))
        self.source_descriptors: dict[str, np.ndarray] = {}
        self.center: np.ndarray | None = None; self.scale: np.ndarray | None = None
        self.bandwidth = 1.0; self.ood_threshold = float("inf")

    def describe(self, actions: Sequence[SequentialAction]) -> np.ndarray:
        if not actions:
            return np.zeros(len(self.feature_indexes) * 5, dtype=float)
        x = np.vstack([action.features for action in actions])[:, self.feature_indexes]
        return np.concatenate((
            np.mean(x, axis=0), np.std(x, axis=0),
            np.quantile(x, 0.10, axis=0), np.quantile(x, 0.50, axis=0),
            np.quantile(x, 0.90, axis=0),
        )).astype(float)

    def fit(self, actions: Sequence[SequentialAction], ood_quantile: float = 0.95) -> "UnlabeledProjectDescriptor":
        projects = sorted({action.project for action in actions})
        if len(projects) < 2:
            raise ValueError("project conditioning requires at least two source projects")
        self.source_descriptors = {
            project: self.describe([action for action in actions if action.project == project])
            for project in projects
        }
        matrix = np.vstack(list(self.source_descriptors.values()))
        self.center = np.median(matrix, axis=0)
        iqr = np.quantile(matrix, 0.75, axis=0) - np.quantile(matrix, 0.25, axis=0)
        # A descriptor axis that is nearly constant across seven source projects
        # must not dominate distance because of floating-point noise.
        self.scale = np.maximum.reduce((iqr, np.std(matrix, axis=0), np.full(matrix.shape[1], 1e-4)))
        standardized = (matrix - self.center) / self.scale
        distances = []
        for i in range(len(standardized)):
            others = np.delete(standardized, i, axis=0)
            distances.append(float(np.min(np.sqrt(np.mean((others - standardized[i]) ** 2, axis=1)))))
        self.bandwidth = max(float(np.median(distances)), 1e-6)
        self.ood_threshold = max(float(np.quantile(distances, ood_quantile)), self.bandwidth)
        return self

    def distances(self, descriptor: Sequence[float]) -> dict[str, float]:
        if self.center is None or self.scale is None:
            raise RuntimeError("descriptor model is not fitted")
        target = (np.asarray(descriptor, dtype=float) - self.center) / self.scale
        return {
            project: float(np.sqrt(np.mean(
                (((value - self.center) / self.scale) - target) ** 2,
            )))
            for project, value in self.source_descriptors.items()
        }

    def similarity_weights(self, descriptor: Sequence[float]) -> dict[str, float]:
        distances = self.distances(descriptor)
        energies = {
            project: -0.5 * (distance / self.bandwidth) ** 2
            for project, distance in distances.items()
        }
        maximum = max(energies.values())
        raw = {project: np.exp(energy - maximum) for project, energy in energies.items()}
        total = max(float(sum(raw.values())), EPS)
        return {project: float(value / total) for project, value in raw.items()}

    def minimum_distance(self, descriptor: Sequence[float]) -> float:
        return min(self.distances(descriptor).values())


class _ConstantProbability:
    def __init__(self, probability: float) -> None:
        self.probability = float(probability)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        p = np.full(len(x), self.probability, dtype=float)
        return np.column_stack((1.0 - p, p))


class _ActionModelBundle:
    def __init__(self, random_state: int) -> None:
        common = dict(
            learning_rate=0.04, max_iter=160, max_leaf_nodes=15, max_depth=3,
            min_samples_leaf=80, l2_regularization=0.75, early_stopping=True,
        )
        self.recall = HistGradientBoostingRegressor(**common, random_state=random_state + 1)
        self.effort = HistGradientBoostingRegressor(**common, random_state=random_state + 2)
        self.beneficial = HistGradientBoostingClassifier(**common, random_state=random_state + 3)

    def fit(self, actions: Sequence[SequentialAction], weights: np.ndarray) -> "_ActionModelBundle":
        x = np.vstack([action.features for action in actions])
        recall = np.asarray([action.delta_recall for action in actions], dtype=float)
        effort = np.asarray([action.delta_effort for action in actions], dtype=float)
        labels = beneficial_labels(actions)
        self.recall.fit(x, recall, sample_weight=weights)
        self.effort.fit(x, effort, sample_weight=weights)
        if len(set(labels.tolist())) < 2:
            self.beneficial = _ConstantProbability(float(np.mean(labels)))
        else:
            self.beneficial.fit(x, labels, sample_weight=weights)
        return self

    def predict(self, actions: Sequence[SequentialAction]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = np.vstack([action.features for action in actions])
        return (
            np.asarray(self.recall.predict(x), dtype=float),
            np.asarray(self.effort.predict(x), dtype=float),
            np.asarray(self.beneficial.predict_proba(x)[:, 1], dtype=float),
        )


class ProjectConditionedCandidateSelector:
    """Global model plus similarity-weighted source-project experts."""

    def __init__(self, random_state: int = 528000, global_weight: float = 0.50) -> None:
        self.random_state = int(random_state); self.global_weight = float(global_weight)
        self.global_model: _ActionModelBundle | None = None
        self.source_models: dict[str, _ActionModelBundle] = {}
        self.descriptor_model = UnlabeledProjectDescriptor()

    def fit(self, actions: Sequence[SequentialAction]) -> "ProjectConditionedCandidateSelector":
        usable = [
            action for action in actions
            if action.delta_recall is not None and action.delta_effort is not None and action.project
        ]
        if not usable:
            raise ValueError("no labeled source actions")
        weights = hierarchical_action_weights(usable)
        self.global_model = _ActionModelBundle(self.random_state).fit(usable, weights)
        for offset, project in enumerate(sorted({action.project for action in usable}), 1):
            local = [action for action in usable if action.project == project]
            self.source_models[project] = _ActionModelBundle(self.random_state + 100 * offset).fit(
                local, hierarchical_action_weights(local),
            )
        self.descriptor_model.fit(usable)
        return self

    def predict(
        self, actions: Sequence[SequentialAction], target_descriptor: Sequence[float],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, Mapping[str, float]]:
        if self.global_model is None:
            raise RuntimeError("selector is not fitted")
        if not actions:
            return np.empty(0), np.empty(0), np.empty(0), {}
        gr, ge, gp = self.global_model.predict(actions)
        similarity = self.descriptor_model.similarity_weights(target_descriptor)
        er = np.zeros(len(actions)); ee = np.zeros(len(actions)); ep = np.zeros(len(actions))
        for project, weight in similarity.items():
            pr, pe, pp = self.source_models[project].predict(actions)
            er += weight * pr; ee += weight * pe; ep += weight * pp
        local_weight = 1.0 - self.global_weight
        return (
            self.global_weight * gr + local_weight * er,
            self.global_weight * ge + local_weight * ee,
            self.global_weight * gp + local_weight * ep,
            similarity,
        )


@dataclass(frozen=True)
class CandidateDecision:
    accepted: bool
    selected_index: int | None
    reason: str
    score: float
    predicted_recall: float
    predicted_effort: float
    beneficial_probability: float
    width_recall: float
    width_effort: float
    ood_distance: float


class RejectableIT2CandidateController:
    def __init__(
        self, rho: float, beneficial_probability_min: float,
        lower_quantile: float = 0.20, upper_quantile: float = 0.80,
    ) -> None:
        self.rho = float(rho); self.beneficial_probability_min = float(beneficial_probability_min)
        self.it2 = IT2ContinuationController(lower_quantile, upper_quantile, 3, 200)
        self.descriptor_model: UnlabeledProjectDescriptor | None = None

    def fit(
        self, actions: Sequence[SequentialAction], predicted_recall: Sequence[float],
        predicted_effort: Sequence[float], descriptor_model: UnlabeledProjectDescriptor,
    ) -> "RejectableIT2CandidateController":
        self.it2.fit(actions, predicted_recall, predicted_effort)
        self.descriptor_model = descriptor_model
        return self

    def select(
        self, actions: Sequence[SequentialAction], predicted_recall: Sequence[float],
        predicted_effort: Sequence[float], beneficial_probability: Sequence[float],
        target_descriptor: Sequence[float],
    ) -> CandidateDecision:
        if self.descriptor_model is None:
            raise RuntimeError("controller is not fitted")
        if not actions:
            return CandidateDecision(False, None, "no_candidate", 0, 0, 0, 0, 0, 0, float("inf"))
        distance = self.descriptor_model.minimum_distance(target_descriptor)
        if distance > self.descriptor_model.ood_threshold:
            return CandidateDecision(False, None, "target_distribution_ood", 0, 0, 0, 0, 0, 0, distance)
        pr = np.asarray(predicted_recall); pe = np.asarray(predicted_effort); pp = np.asarray(beneficial_probability)
        q, audit = self.it2.score(actions, pr, pe, self.rho)
        lower_r = pr - self.rho * audit["width_recall"]
        upper_e = pe + self.rho * audit["width_effort"]
        eligible = np.flatnonzero(
            (lower_r >= 0.0) & (upper_e <= 0.0)
            & (pp >= self.beneficial_probability_min) & (q > 0.0)
        )
        if not len(eligible):
            return CandidateDecision(False, None, "no_conservative_candidate", 0, 0, 0, 0, 0, 0, distance)
        index = max(
            eligible.tolist(),
            key=lambda i: (
                q[i], pp[i], -actions[i].normalized_span,
                -actions[i].promote_index, -actions[i].demote_index,
            ),
        )
        return CandidateDecision(
            True, index, "accepted", float(q[index]), float(pr[index]), float(pe[index]),
            float(pp[index]), float(audit["width_recall"][index]),
            float(audit["width_effort"][index]), distance,
        )


def apply_candidate_decision(
    scores: Sequence[float], actions: Sequence[SequentialAction], decision: CandidateDecision,
) -> np.ndarray:
    if not decision.accepted or decision.selected_index is None:
        return np.asarray(scores, dtype=float).copy()
    action = actions[decision.selected_index]
    return apply_swap(scores, action.promote_index, action.demote_index)


def action_signal_metrics(
    actions: Sequence[SequentialAction], scores: Sequence[float],
    accepted: Sequence[bool] | None = None,
) -> dict[str, float]:
    truth = beneficial_labels(actions); score = np.asarray(scores, dtype=float)
    auc = float("nan") if len(set(truth.tolist())) < 2 else float(roc_auc_score(truth, score))
    count = max(1, int(np.ceil(0.10 * len(actions))))
    top = np.argsort(-score, kind="stable")[:count]
    utility = np.asarray([action.true_utility for action in actions], dtype=float)
    lift = float(np.mean(utility[top]) / max(abs(float(np.mean(utility))), EPS))
    result = {"beneficial_action_auc": auc, "top_decile_utility_lift": lift}
    if accepted is not None:
        mask = np.asarray(accepted, dtype=bool)
        result["accepted_action_precision"] = float(np.mean(truth[mask])) if np.any(mask) else 0.0
    return result
