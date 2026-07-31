"""Dual-horizon sequential reranking for frozen v5.4 line predictions."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from .anchored_residual_line import semantic_line_axes


EPS = 1e-12


def stable_order(scores: Sequence[float]) -> np.ndarray:
    values = np.asarray(scores, dtype=float)
    return np.lexsort((np.arange(len(values)), -values)).astype(np.int64)


def metric_pair(labels: Sequence[int], scores: Sequence[float]) -> tuple[float, float]:
    return metric_pair_order(labels, stable_order(scores))


def metric_pair_order(labels: Sequence[int], order: Sequence[int]) -> tuple[float, float]:
    y = np.asarray(labels, dtype=np.int8); order = np.asarray(order, dtype=np.int64)
    defects = int(np.sum(y > 0))
    if defects <= 0:
        return 0.0, 0.0
    k = max(1, int(math.ceil(0.20 * len(y))))
    recall = float(np.sum(y[order[:k]] > 0) / defects)
    target = max(1, int(math.ceil(0.20 * defects)))
    hit = int(np.flatnonzero(np.cumsum(y[order] > 0) >= target)[0]) + 1
    return recall, float(hit / len(y))


def rank_scores_from_order(order: Sequence[int], anchor: Sequence[float]) -> np.ndarray:
    order = np.asarray(order, dtype=np.int64); anchor = np.asarray(anchor, dtype=float)
    result = np.empty(len(order), dtype=float)
    for rank, index in enumerate(order.tolist()):
        result[index] = float(len(order) - rank) + 1e-9 * anchor[index]
    return result


def apply_swap(scores: Sequence[float], promote: int, demote: int) -> np.ndarray:
    order = stable_order(scores).tolist()
    left, right = order.index(int(promote)), order.index(int(demote))
    order[left], order[right] = order[right], order[left]
    return rank_scores_from_order(order, scores)


def risk_horizon(scores: Sequence[float], probabilities: Sequence[float], fraction: float = 0.20) -> int:
    order = stable_order(scores); probability = np.clip(np.asarray(probabilities, dtype=float), 0.0, 1.0)
    if len(order) < 2:
        return len(order)
    total = float(np.sum(probability))
    if total <= EPS:
        return max(1, int(math.ceil(fraction * len(order))))
    index = int(np.searchsorted(np.cumsum(probability[order]), fraction * total, side="left"))
    return min(max(index + 1, 1), len(order) - 1)


def project_class_equal_weights(projects: Sequence[str], labels: Sequence[int]) -> np.ndarray:
    p = np.asarray(projects, dtype=object); y = np.asarray(labels, dtype=np.int8)
    weights = np.zeros(len(y), dtype=float); unique = sorted(set(p.tolist()))
    for project in unique:
        pmask = p == project
        for label in (0, 1):
            mask = pmask & (y == label); count = int(np.sum(mask))
            if count:
                weights[mask] = len(y) / max(len(unique) * 2 * count, 1)
    return weights


class SourceLineRiskCalibrator:
    """Project-balanced spline logistic calibration of frozen line risk."""

    def __init__(self, random_state: int = 526000, c_value: float = 0.30) -> None:
        self.random_state = int(random_state); self.c_value = float(c_value); self.model = None

    @staticmethod
    def features(x: np.ndarray, scores: Sequence[float]) -> np.ndarray:
        axes = semantic_line_axes(x, scores)
        return np.column_stack((axes, np.abs(axes[:, -1] - 0.5))).astype(np.float32)

    def fit(self, x: np.ndarray, scores: Sequence[float], labels: Sequence[int], projects: Sequence[str]) -> "SourceLineRiskCalibrator":
        features = self.features(x, scores); y = np.asarray(labels, dtype=np.int8)
        self.model = make_pipeline(
            SplineTransformer(n_knots=3, degree=2, include_bias=False),
            StandardScaler(),
            LogisticRegression(C=self.c_value, max_iter=400, solver="liblinear", random_state=self.random_state),
        )
        self.model.fit(features, y, logisticregression__sample_weight=project_class_equal_weights(projects, y))
        return self

    def predict(self, x: np.ndarray, scores: Sequence[float]) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("risk calibrator is not fitted")
        return self.model.predict_proba(self.features(x, scores))[:, 1]


@dataclass(frozen=True)
class SequentialAction:
    promote_index: int
    demote_index: int
    features: np.ndarray
    delta_recall: float | None
    delta_effort: float | None
    loc_supported: bool
    risk_supported: bool
    normalized_span: float
    step: int
    project: str = ""
    release: str = ""
    filename: str = ""

    @property
    def true_utility(self) -> float:
        return float(self.delta_recall or 0.0) - float(self.delta_effort or 0.0)


class DualHorizonCandidateGenerator:
    def __init__(
        self, *, loc_fraction: float = 0.20, risk_fraction: float = 0.20,
        boundary_fraction: float = 0.05, boundary_min: int = 5,
        boundary_max: int = 30, max_actions: int = 256,
    ) -> None:
        self.loc_fraction = float(loc_fraction); self.risk_fraction = float(risk_fraction)
        self.boundary_fraction = float(boundary_fraction); self.boundary_min = int(boundary_min)
        self.boundary_max = int(boundary_max); self.max_actions = int(max_actions)

    def generate(
        self, scores: Sequence[float], risk_probability: Sequence[float], line_features: np.ndarray,
        *, labels: Sequence[int] | None = None, used_lines: Iterable[int] = (), step: int = 0,
        cumulative_recall: float = 0.0, cumulative_effort: float = 0.0,
        project: str = "", release: str = "", filename: str = "",
    ) -> list[SequentialAction]:
        scores = np.asarray(scores, dtype=float); risk = np.asarray(risk_probability, dtype=float)
        n = len(scores)
        if n < 2 or len(risk) != n:
            return []
        order = stable_order(scores); positions = np.empty(n, dtype=np.int64); positions[order] = np.arange(n)
        k = min(max(1, int(math.ceil(self.loc_fraction * n))), n - 1)
        h = risk_horizon(scores, risk, self.risk_fraction)
        width = min(self.boundary_max, max(self.boundary_min, int(math.ceil(self.boundary_fraction * n))))
        used = set(map(int, used_lines)); pairs: dict[tuple[int, int], list[bool]] = {}
        for horizon, kind in ((k, 0), (h, 1)):
            inside = order[max(0, horizon - width):horizon]
            outside = order[horizon:min(n, horizon + width)]
            for promote in outside.tolist():
                for demote in inside.tolist():
                    if promote in used or demote in used:
                        continue
                    flags = pairs.setdefault((promote, demote), [False, False]); flags[kind] = True
        axes = semantic_line_axes(line_features, scores)
        current_metric = metric_pair_order(labels, order) if labels is not None else None
        file_entropy = self._entropy(risk); top_mass = float(np.sum(risk[order[:k]]) / max(np.sum(risk), EPS))
        h_mass = float(np.sum(risk[order[:h]]) / max(np.sum(risk), EPS))
        k_gap = self._gap(scores, order, k); h_gap = self._gap(scores, order, h)
        actions: list[SequentialAction] = []
        for (promote, demote), flags in pairs.items():
            span = abs(int(positions[promote]) - int(positions[demote])) / max(n - 1, 1)
            state = np.asarray([
                step / 3.0, (3 - step) / 3.0, k / n, h / n, k_gap, h_gap,
                top_mass, h_mass, file_entropy, risk[promote] - risk[demote],
                scores[promote] - scores[demote], span, cumulative_recall,
                cumulative_effort, float(flags[0]), float(flags[1]), float(flags[0] and flags[1]),
            ], dtype=np.float32)
            features = np.concatenate((state, axes[promote] - axes[demote])).astype(np.float32)
            dr = de = None
            if labels is not None:
                changed_order = order.copy()
                promote_position = int(positions[promote]); demote_position = int(positions[demote])
                changed_order[promote_position], changed_order[demote_position] = (
                    changed_order[demote_position], changed_order[promote_position],
                )
                after = metric_pair_order(labels, changed_order)
                dr, de = after[0] - current_metric[0], after[1] - current_metric[1]
            actions.append(SequentialAction(
                promote, demote, features, dr, de, flags[0], flags[1], span, step,
                project, release, filename,
            ))
        return self._limit(actions)

    def training_sample(self, actions: Sequence[SequentialAction], max_rows: int = 200, negatives_per_effective: int = 3) -> list[SequentialAction]:
        effective = [a for a in actions if self._is_effective(a)]
        other = [a for a in actions if not self._is_effective(a)]
        other.sort(key=lambda a: (abs(float(a.features[10])), a.promote_index, a.demote_index))
        rows = effective + other[:max(1, negatives_per_effective * max(len(effective), 1))]
        rows.sort(key=lambda a: (-abs(a.true_utility), a.promote_index, a.demote_index))
        return rows[:max_rows]

    def _limit(self, actions: list[SequentialAction]) -> list[SequentialAction]:
        if len(actions) <= self.max_actions:
            return actions
        effective = [a for a in actions if self._is_effective(a)]
        other = [a for a in actions if not self._is_effective(a)]
        other.sort(key=lambda a: (abs(float(a.features[10])), a.normalized_span, a.promote_index, a.demote_index))
        result = effective + other[:max(0, self.max_actions - len(effective))]
        result.sort(key=lambda a: (-abs(a.true_utility), a.promote_index, a.demote_index))
        return result[:self.max_actions]

    @staticmethod
    def _gap(scores: np.ndarray, order: np.ndarray, horizon: int) -> float:
        if horizon <= 0 or horizon >= len(order):
            return 0.0
        return float(abs(scores[order[horizon - 1]] - scores[order[horizon]]) / (np.std(scores) + EPS))

    @staticmethod
    def _entropy(probability: np.ndarray) -> float:
        p = np.clip(probability, 0.0, None); p = p / max(float(np.sum(p)), EPS)
        return float(-np.sum(p * np.log(p + EPS)) / max(math.log(len(p)), EPS))

    @staticmethod
    def _is_effective(action: SequentialAction) -> bool:
        return abs(float(action.delta_recall or 0)) + abs(float(action.delta_effort or 0)) > EPS


@dataclass(frozen=True)
class SequentialRerankResult:
    scores: np.ndarray
    actions: tuple[SequentialAction, ...]
    stop_reason: str
    cumulative_predicted_recall: float = 0.0
    cumulative_predicted_effort: float = 0.0


def oracle_rerank(
    labels: Sequence[int], scores: Sequence[float], risk_probability: Sequence[float],
    line_features: np.ndarray, generator: DualHorizonCandidateGenerator, max_steps: int,
    *, project: str = "", release: str = "", filename: str = "",
) -> SequentialRerankResult:
    current = np.asarray(scores, dtype=float).copy(); used: set[int] = set(); selected = []
    for step in range(int(max_steps)):
        actions = generator.generate(
            current, risk_probability, line_features, labels=labels, used_lines=used, step=step,
            project=project, release=release, filename=filename,
        )
        safe = [a for a in actions if float(a.delta_recall or 0) >= 0.0 and float(a.delta_effort or 0) <= 0.0 and (float(a.delta_recall or 0) > 0.0 or float(a.delta_effort or 0) < 0.0)]
        if not safe:
            return SequentialRerankResult(current, tuple(selected), "no_pareto_safe_action")
        chosen = max(safe, key=lambda a: (a.true_utility, -a.normalized_span, -a.promote_index, -a.demote_index))
        current = apply_swap(current, chosen.promote_index, chosen.demote_index)
        used.update((chosen.promote_index, chosen.demote_index)); selected.append(chosen)
    return SequentialRerankResult(current, tuple(selected), "max_steps_reached")


class SequentialActionValueModel:
    def __init__(self, random_state: int = 526000) -> None:
        self.random_state = int(random_state); self.recall_model = None; self.effort_model = None

    def _model(self, offset: int):
        return HistGradientBoostingRegressor(
            learning_rate=0.05, max_iter=120, max_leaf_nodes=15, max_depth=3,
            min_samples_leaf=100, l2_regularization=0.50, early_stopping=True,
            random_state=self.random_state + offset,
        )

    def fit(self, actions: Sequence[SequentialAction], sample_weight: Sequence[float] | None = None) -> "SequentialActionValueModel":
        usable = [a for a in actions if a.delta_recall is not None and a.delta_effort is not None]
        if not usable:
            raise ValueError("no labeled sequential actions")
        x = np.vstack([a.features for a in usable]); r = np.asarray([a.delta_recall for a in usable]); e = np.asarray([a.delta_effort for a in usable])
        weights = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
        self.recall_model = self._model(1); self.effort_model = self._model(2)
        self.recall_model.fit(x, r, sample_weight=weights); self.effort_model.fit(x, e, sample_weight=weights)
        return self

    def predict(self, actions: Sequence[SequentialAction]) -> tuple[np.ndarray, np.ndarray]:
        if self.recall_model is None or self.effort_model is None:
            raise RuntimeError("action value model is not fitted")
        if not actions:
            return np.empty(0), np.empty(0)
        x = np.vstack([a.features for a in actions])
        return np.asarray(self.recall_model.predict(x)), np.asarray(self.effort_model.predict(x))


class IT2ContinuationController:
    """Project-envelope uncertainty controller for sequential action values.

    The point regressors remain the action-value predictors. This controller only
    estimates their cross-project absolute error widths and therefore can only
    reduce an action's continuation score.
    """

    def __init__(
        self, lower_quantile: float = 0.20, upper_quantile: float = 0.80,
        minimum_projects: int = 3, minimum_records: int = 200,
    ) -> None:
        self.lower_quantile = float(lower_quantile); self.upper_quantile = float(upper_quantile)
        self.minimum_projects = int(minimum_projects); self.minimum_records = int(minimum_records)
        self.project_boundaries: dict[str, np.ndarray] = {}
        self.project_widths_r: dict[str, np.ndarray] = {}
        self.project_widths_e: dict[str, np.ndarray] = {}
        self.global_width_r = 0.0; self.global_width_e = 0.0
        self.scale_r = 1.0; self.scale_e = 1.0

    @staticmethod
    def semantic_axes(
        actions: Sequence[SequentialAction], predicted_recall: Sequence[float],
        predicted_effort: Sequence[float],
    ) -> np.ndarray:
        pr = np.asarray(predicted_recall, dtype=float); pe = np.asarray(predicted_effort, dtype=float)
        if len(actions) != len(pr) or len(actions) != len(pe):
            raise ValueError("actions and predictions must be aligned")
        if not actions:
            return np.empty((0, 7), dtype=float)
        features = np.vstack([action.features for action in actions])
        dual_support = features[:, 16]
        congestion = 1.0 / (1.0 + np.maximum(features[:, 4], 0.0) + np.maximum(features[:, 5], 0.0))
        source_support = np.maximum(features[:, 14] + features[:, 15], 1.0)
        step = np.asarray([action.step / 3.0 for action in actions], dtype=float)
        span = np.asarray([action.normalized_span for action in actions], dtype=float)
        return np.column_stack((pr, -pe, dual_support, congestion, source_support, step, span))

    @staticmethod
    def _memberships(values: np.ndarray, boundaries: np.ndarray) -> np.ndarray:
        result = np.zeros((len(values), values.shape[1], 3), dtype=float)
        for axis in range(values.shape[1]):
            q20, q50, q80 = boundaries[axis]
            left = max(q50 - q20, EPS); right = max(q80 - q50, EPS)
            low = np.clip((q50 - values[:, axis]) / left, 0.0, 1.0)
            high = np.clip((values[:, axis] - q50) / right, 0.0, 1.0)
            medium = np.clip(1.0 - np.maximum(low, high), 0.0, 1.0)
            result[:, axis, :] = np.column_stack((low, medium, high))
        return result

    def fit(
        self, actions: Sequence[SequentialAction], predicted_recall: Sequence[float],
        predicted_effort: Sequence[float],
    ) -> "IT2ContinuationController":
        usable = [
            index for index, action in enumerate(actions)
            if action.delta_recall is not None and action.delta_effort is not None and action.project
        ]
        if not usable:
            raise ValueError("IT2 calibration requires labeled project-tagged actions")
        subset = [actions[index] for index in usable]
        pr = np.asarray(predicted_recall, dtype=float)[usable]
        pe = np.asarray(predicted_effort, dtype=float)[usable]
        axes = self.semantic_axes(subset, pr, pe)
        truth_r = np.asarray([action.delta_recall for action in subset], dtype=float)
        truth_e = np.asarray([action.delta_effort for action in subset], dtype=float)
        error_r = np.abs(truth_r - pr); error_e = np.abs(truth_e - pe)
        self.global_width_r = float(np.quantile(error_r, self.upper_quantile))
        self.global_width_e = float(np.quantile(error_e, self.upper_quantile))
        absolute_r = np.abs(truth_r); absolute_e = np.abs(truth_e)
        nonzero_r = absolute_r[absolute_r > EPS]; nonzero_e = absolute_e[absolute_e > EPS]
        self.scale_r = max(float(np.median(nonzero_r)) if len(nonzero_r) else 1.0, EPS)
        self.scale_e = max(float(np.median(nonzero_e)) if len(nonzero_e) else 1.0, EPS)
        projects = sorted({action.project for action in subset})
        for project in projects:
            indexes = np.asarray([i for i, action in enumerate(subset) if action.project == project], dtype=np.int64)
            project_axes = axes[indexes]
            boundaries = np.quantile(project_axes, [0.20, 0.50, 0.80], axis=0).T
            memberships = self._memberships(project_axes, boundaries)
            widths_r = np.full((project_axes.shape[1], 3), self.global_width_r, dtype=float)
            widths_e = np.full((project_axes.shape[1], 3), self.global_width_e, dtype=float)
            for axis in range(project_axes.shape[1]):
                for fuzzy_set in range(3):
                    weights = memberships[:, axis, fuzzy_set]
                    supported = weights > 0.0
                    if int(np.sum(supported)) >= self.minimum_records:
                        widths_r[axis, fuzzy_set] = self._weighted_quantile(
                            error_r[indexes][supported], weights[supported], self.upper_quantile,
                        )
                        widths_e[axis, fuzzy_set] = self._weighted_quantile(
                            error_e[indexes][supported], weights[supported], self.upper_quantile,
                        )
            self.project_boundaries[project] = boundaries
            self.project_widths_r[project] = widths_r
            self.project_widths_e[project] = widths_e
        if len(self.project_boundaries) < self.minimum_projects:
            raise ValueError("insufficient source-project support for IT2")
        return self

    @staticmethod
    def _weighted_quantile(values: np.ndarray, weights: np.ndarray, quantile: float) -> float:
        order = np.argsort(values, kind="stable"); values = values[order]; weights = weights[order]
        cumulative = np.cumsum(weights); threshold = float(quantile) * float(cumulative[-1])
        return float(values[min(int(np.searchsorted(cumulative, threshold, side="left")), len(values) - 1)])

    def predict_widths(
        self, actions: Sequence[SequentialAction], predicted_recall: Sequence[float],
        predicted_effort: Sequence[float],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        axes = self.semantic_axes(actions, predicted_recall, predicted_effort)
        if not len(axes):
            return np.empty(0), np.empty(0), np.empty(0)
        estimates_r = []; estimates_e = []; memberships_by_project = []
        for project, boundaries in sorted(self.project_boundaries.items()):
            membership = self._memberships(axes, boundaries)
            denominator = np.maximum(np.sum(membership, axis=(1, 2)), EPS)
            estimates_r.append(np.sum(membership * self.project_widths_r[project][None, :, :], axis=(1, 2)) / denominator)
            estimates_e.append(np.sum(membership * self.project_widths_e[project][None, :, :], axis=(1, 2)) / denominator)
            memberships_by_project.append(membership)
        stacked_r = np.vstack(estimates_r); stacked_e = np.vstack(estimates_e)
        lower_r = np.quantile(stacked_r, self.lower_quantile, axis=0)
        upper_r = np.quantile(stacked_r, self.upper_quantile, axis=0)
        lower_e = np.quantile(stacked_e, self.lower_quantile, axis=0)
        upper_e = np.quantile(stacked_e, self.upper_quantile, axis=0)
        width_r = np.maximum(upper_r, self.global_width_r)
        width_e = np.maximum(upper_e, self.global_width_e)
        membership_stack = np.stack(memberships_by_project, axis=0)
        fou = np.mean(
            np.quantile(membership_stack, self.upper_quantile, axis=0)
            - np.quantile(membership_stack, self.lower_quantile, axis=0),
            axis=(1, 2),
        )
        return width_r, width_e, fou

    def score(
        self, actions: Sequence[SequentialAction], predicted_recall: Sequence[float],
        predicted_effort: Sequence[float], rho: float,
    ) -> tuple[np.ndarray, Mapping[str, np.ndarray]]:
        pr = np.asarray(predicted_recall, dtype=float); pe = np.asarray(predicted_effort, dtype=float)
        width_r, width_e, fou = self.predict_widths(actions, pr, pe)
        span = np.asarray([action.normalized_span for action in actions], dtype=float)
        step = np.asarray([action.step / 3.0 for action in actions], dtype=float)
        q = (
            pr / self.scale_r - pe / self.scale_e
            - float(rho) * (width_r / self.scale_r + width_e / self.scale_e)
            - 0.10 * span - 0.05 * step
        )
        return q, {"width_recall": width_r, "width_effort": width_e, "membership_fou": fou}


def sequential_rerank(
    scores: Sequence[float], risk_probability: Sequence[float], line_features: np.ndarray,
    generator: DualHorizonCandidateGenerator, value_model: SequentialActionValueModel,
    controller: IT2ContinuationController, max_steps: int, rho: float,
    *, project: str = "", release: str = "", filename: str = "",
) -> SequentialRerankResult:
    current = np.asarray(scores, dtype=float).copy(); used: set[int] = set(); selected = []
    cumulative_r = 0.0; cumulative_e = 0.0
    for step in range(int(max_steps)):
        actions = generator.generate(
            current, risk_probability, line_features, used_lines=used, step=step,
            cumulative_recall=cumulative_r, cumulative_effort=cumulative_e,
            project=project, release=release, filename=filename,
        )
        if not actions:
            return SequentialRerankResult(current, tuple(selected), "no_candidate_action", cumulative_r, cumulative_e)
        predicted_r, predicted_e = value_model.predict(actions)
        q, _ = controller.score(actions, predicted_r, predicted_e, rho)
        legal = [
            index for index in range(len(actions))
            if q[index] > 0.0
            and cumulative_r + predicted_r[index] >= -EPS
            and cumulative_e + predicted_e[index] <= EPS
        ]
        if not legal:
            return SequentialRerankResult(current, tuple(selected), "no_positive_safe_q", cumulative_r, cumulative_e)
        chosen_index = max(
            legal,
            key=lambda index: (
                q[index], -actions[index].normalized_span,
                -actions[index].promote_index, -actions[index].demote_index,
            ),
        )
        chosen = actions[chosen_index]
        current = apply_swap(current, chosen.promote_index, chosen.demote_index)
        used.update((chosen.promote_index, chosen.demote_index)); selected.append(chosen)
        cumulative_r += float(predicted_r[chosen_index]); cumulative_e += float(predicted_e[chosen_index])
    return SequentialRerankResult(current, tuple(selected), "max_steps_reached", cumulative_r, cumulative_e)
