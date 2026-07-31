"""Non-PDG budget-boundary residual actions with separate Recall/Effort heads."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from .counterfactual_budget_transport import swap_metric_delta


LINE_SEMANTIC_INDEX_GROUPS: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 11, 28),        # anchor and rank evidence
    (4, 25, 26, 27, 29),      # neighborhood evidence
    (6, 18, 19, 49, 50),      # control evidence
    (7, 13, 14, 15, 20),      # suspicious/exception evidence
    (16, 17, 35, 36, 45),     # call and mutation evidence
    (8, 21, 34, 54),          # non-code/declaration conflict
    (40, 41, 42, 43, 44),     # structural safety/error paths
    (46, 47, 48),              # def-use evidence
)


def _stable_order(scores: Sequence[float]) -> np.ndarray:
    values = np.asarray(scores, dtype=float)
    return np.lexsort((np.arange(len(values)), -values)).astype(np.int64)


def semantic_line_axes(x: np.ndarray, anchor_scores: Sequence[float]) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    anchor = np.asarray(anchor_scores, dtype=float)
    if x.ndim != 2 or len(x) != len(anchor) or x.shape[1] < 51:
        raise ValueError("line feature matrix is incompatible with frozen structural fields")
    axes = [np.mean(x[:, group], axis=1) for group in LINE_SEMANTIC_INDEX_GROUPS]
    order = _stable_order(anchor)
    rank = np.empty(len(anchor), dtype=float)
    rank[order] = 1.0 - np.arange(len(anchor), dtype=float) / max(len(anchor) - 1, 1)
    axes.extend((rank, anchor))
    return np.column_stack(axes)


@dataclass(frozen=True)
class LineBoundaryAction:
    promote_index: int
    demote_index: int
    features: np.ndarray
    delta_recall: float | None = None
    delta_effort: float | None = None
    project: str = ""
    release: str = ""
    filename: str = ""
    boundary_distance: float = 0.0


@dataclass(frozen=True)
class LineActionPrediction:
    recall_lower: float
    recall_upper: float
    effort_lower: float
    effort_upper: float
    confidence: float
    accepted: bool
    fallback_reason: str | None

    @property
    def utility_center(self) -> float:
        return 0.5 * (self.recall_lower + self.recall_upper) - 0.5 * (self.effort_lower + self.effort_upper)


def construct_boundary_actions(
    labels: Sequence[int] | None,
    anchor_scores: Sequence[float],
    line_features: np.ndarray,
    *,
    project: str = "",
    release: str = "",
    filename: str = "",
    boundary_fraction: float = 0.10,
    boundary_min: int = 5,
    boundary_max: int = 50,
    max_actions: int | None = None,
) -> list[LineBoundaryAction]:
    anchor = np.asarray(anchor_scores, dtype=float)
    axes = semantic_line_axes(line_features, anchor)
    if len(anchor) < 2:
        return []
    y = None if labels is None else np.asarray(labels, dtype=np.int8)
    if y is not None and len(y) != len(anchor):
        raise ValueError("labels and anchor scores must align")
    order = _stable_order(anchor)
    k = max(1, int(math.ceil(0.20 * len(anchor))))
    if k >= len(anchor):
        return []
    width = min(boundary_max, max(boundary_min, int(math.ceil(boundary_fraction * len(anchor)))))
    inside = order[max(0, k - width):k]
    outside = order[k:min(len(order), k + width)]
    actions: list[LineBoundaryAction] = []
    for outside_rank, promote in enumerate(outside, start=1):
        for inside_rank, demote in enumerate(inside[::-1], start=1):
            rank_gap = (outside_rank + inside_rank - 1) / max(2 * width, 1)
            score_gap = float(anchor[promote] - anchor[demote])
            features = np.concatenate((
                axes[promote] - axes[demote],
                np.asarray([rank_gap, score_gap, abs(score_gap)], dtype=float),
            )).astype(np.float32)
            dr = de = None
            if y is not None:
                dr, de = swap_metric_delta(y, anchor, int(promote), int(demote))
            actions.append(LineBoundaryAction(
                int(promote), int(demote), features, dr, de, project, release,
                filename, float(outside_rank / max(width, 1)),
            ))
    actions.sort(key=lambda a: (a.promote_index, a.demote_index))
    if max_actions is not None and len(actions) > max_actions:
        changing = [a for a in actions if abs(float(a.delta_recall or 0)) + abs(float(a.delta_effort or 0)) > 0]
        neutral = [a for a in actions if abs(float(a.delta_recall or 0)) + abs(float(a.delta_effort or 0)) <= 0]
        neutral.sort(key=lambda a: (abs(float(a.features[-2])), a.promote_index, a.demote_index))
        actions = (changing + neutral)[:max_actions]
    return actions


def project_equal_action_weights(projects: Sequence[str]) -> np.ndarray:
    values = np.asarray(projects, dtype=object)
    if not len(values):
        raise ValueError("no action projects")
    result = np.zeros(len(values), dtype=float)
    unique = sorted(set(values.tolist()))
    for project in unique:
        mask = values == project
        result[mask] = len(values) / len(unique) / int(np.sum(mask))
    return result


class StreamingProjectIntervalCalibrator:
    """Unbiased bounded reservoirs over the complete action stream."""

    def __init__(self, capacity: int = 20000, random_state: int = 0) -> None:
        self.capacity = int(capacity)
        self.random_state = int(random_state)
        self._values: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
        self._seen: dict[tuple[str, str], int] = defaultdict(int)
        self.records: dict[str, tuple[float, float, float, float, int, int]] = {}

    @staticmethod
    def context(boundary_distance: float, confidence: float) -> str:
        a = "near" if boundary_distance <= 1 / 3 else ("mid" if boundary_distance <= 2 / 3 else "far")
        b = "low" if confidence <= 1 / 3 else ("medium" if confidence <= 2 / 3 else "high")
        return f"{a}|{b}"

    def update(self, project: str, context: str, recall_residual: float, effort_residual: float) -> None:
        key = (str(project), str(context))
        self._seen[key] += 1
        values = self._values[key]
        item = (float(recall_residual), float(effort_residual))
        if len(values) < self.capacity:
            values.append(item)
            return
        rng = np.random.default_rng(self.random_state + self._seen[key] + sum(map(ord, key[0] + key[1])))
        replace = int(rng.integers(0, self._seen[key]))
        if replace < self.capacity:
            values[replace] = item

    def finalize(self, min_projects: int = 4, min_records: int = 500) -> None:
        context_projects: dict[str, list[tuple[np.ndarray, int]]] = defaultdict(list)
        global_projects: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for (project, context), values in self._values.items():
            if values:
                context_projects[context].append((np.asarray(values, dtype=float), self._seen[(project, context)]))
                global_projects[project].extend(values)
        def summarize(groups):
            project_bounds = []
            total = 0
            for values, count in groups:
                project_bounds.append((
                    np.quantile(values[:, 0], 0.20), np.quantile(values[:, 0], 0.80),
                    np.quantile(values[:, 1], 0.20), np.quantile(values[:, 1], 0.80),
                )); total += count
            if len(project_bounds) < min_projects or total < min_records:
                return None
            arr = np.asarray(project_bounds)
            return (
                float(np.quantile(arr[:, 0], 0.20)), float(np.quantile(arr[:, 1], 0.80)),
                float(np.quantile(arr[:, 2], 0.20)), float(np.quantile(arr[:, 3], 0.80)),
                len(project_bounds), total,
            )
        for context, groups in context_projects.items():
            value = summarize(groups)
            if value is not None:
                self.records[context] = value
        global_groups = [(np.asarray(values, dtype=float), len(values)) for _, values in sorted(global_projects.items()) if values]
        global_value = summarize(global_groups)
        if global_value is None:
            raise ValueError("global line interval calibration lacks support")
        self.records["*|*"] = global_value

    def interval(self, context: str) -> tuple[float, float, float, float, int, int]:
        if not self.records:
            raise RuntimeError("line interval calibrator is not finalized")
        return self.records.get(context, self.records["*|*"])


class DualTargetLineResidualModel:
    """Separate low-capacity regressors for counterfactual Recall and Effort effects."""

    def __init__(self, backend: str, random_state: int, *, max_leaf_nodes: int | None = None, effect_cap: float | None = None) -> None:
        if backend not in {"gam", "hgb"}:
            raise ValueError("backend must be gam or hgb")
        self.backend = backend
        self.random_state = int(random_state)
        self.max_leaf_nodes = max_leaf_nodes
        self.effect_cap = None if effect_cap is None else float(effect_cap)
        if self.effect_cap is not None and self.effect_cap <= 0:
            raise ValueError("effect_cap must be positive")
        self.recall_model = None
        self.effort_model = None
        self.feature_count = 0
        self.calibrator: StreamingProjectIntervalCalibrator | None = None

    def _make_model(self, offset: int):
        if self.backend == "gam":
            return make_pipeline(
                SplineTransformer(n_knots=3, degree=2, include_bias=False),
                StandardScaler(), Ridge(alpha=2.0),
            )
        return HistGradientBoostingRegressor(
            learning_rate=0.06, max_iter=100, max_leaf_nodes=int(self.max_leaf_nodes or 7),
            max_depth=3, min_samples_leaf=50, l2_regularization=0.50,
            early_stopping=True, random_state=self.random_state + offset,
        )

    def fit(self, actions: Sequence[LineBoundaryAction]) -> "DualTargetLineResidualModel":
        usable = [a for a in actions if a.delta_recall is not None and a.delta_effort is not None]
        if not usable:
            raise ValueError("no labeled line actions")
        x = np.vstack([a.features for a in usable]).astype(float)
        recall = np.asarray([a.delta_recall for a in usable], dtype=float)
        effort = np.asarray([a.delta_effort for a in usable], dtype=float)
        weights = project_equal_action_weights([a.project for a in usable])
        self.recall_model = self._make_model(1); self.effort_model = self._make_model(2)
        if self.backend == "gam":
            self.recall_model.fit(x, recall, ridge__sample_weight=weights)
            self.effort_model.fit(x, effort, ridge__sample_weight=weights)
        else:
            self.recall_model.fit(x, recall, sample_weight=weights)
            self.effort_model.fit(x, effort, sample_weight=weights)
        self.feature_count = x.shape[1]
        return self

    def predict_points(self, actions: Sequence[LineBoundaryAction]) -> tuple[np.ndarray, np.ndarray]:
        if self.recall_model is None or self.effort_model is None:
            raise RuntimeError("line residual model is not fitted")
        if not actions:
            return np.empty(0), np.empty(0)
        x = np.vstack([a.features for a in actions]).astype(float)
        if x.shape[1] != self.feature_count:
            raise ValueError("line action feature count changed")
        recall = np.asarray(self.recall_model.predict(x)); effort = np.asarray(self.effort_model.predict(x))
        if self.effect_cap is not None:
            recall = np.clip(recall, -self.effect_cap, self.effect_cap)
            effort = np.clip(effort, -self.effect_cap, self.effect_cap)
        return recall, effort

    def calibrate(self, actions: Iterable[LineBoundaryAction], *, reservoir_capacity: int = 20000) -> None:
        calibrator = StreamingProjectIntervalCalibrator(reservoir_capacity, self.random_state)
        batches: list[LineBoundaryAction] = []
        for action in actions:
            if action.delta_recall is None or action.delta_effort is None:
                continue
            batches.append(action)
            if len(batches) >= 4096:
                self._calibrate_batch(calibrator, batches); batches.clear()
        if batches:
            self._calibrate_batch(calibrator, batches)
        calibrator.finalize()
        self.calibrator = calibrator

    def _calibrate_batch(self, calibrator: StreamingProjectIntervalCalibrator, actions: Sequence[LineBoundaryAction]) -> None:
        pr, pe = self.predict_points(actions)
        confidence = 1.0 / (1.0 + np.abs(pr) + np.abs(pe))
        for action, r, e, c in zip(actions, pr, pe, confidence):
            context = calibrator.context(action.boundary_distance, float(c))
            calibrator.update(action.project, context, float(action.delta_recall - r), float(action.delta_effort - e))

    def predict(self, actions: Sequence[LineBoundaryAction], rho: float = 0.5) -> list[LineActionPrediction]:
        if self.calibrator is None:
            raise RuntimeError("line residual model is not calibrated on the complete stream")
        pr, pe = self.predict_points(actions)
        predictions = []
        for action, r, e in zip(actions, pr, pe):
            point_conf = float(1.0 / (1.0 + abs(r) + abs(e)))
            context = self.calibrator.context(action.boundary_distance, point_conf)
            rl, ru, el, eu, _projects, _records = self.calibrator.interval(context)
            recall_lower, recall_upper = float(r + rl), float(r + ru)
            effort_lower, effort_upper = float(e + el), float(e + eu)
            width = max(0.0, recall_upper - recall_lower) + max(0.0, effort_upper - effort_lower)
            center_utility = 0.5 * (recall_lower + recall_upper) - 0.5 * (effort_lower + effort_upper)
            confidence = max(0.0, center_utility) / (max(0.0, center_utility) + rho * width + 1e-8)
            accepted = recall_lower >= 0.0 and effort_upper <= 0.0 and center_utility > 1e-8
            reason = None if accepted else (
                "unsafe_recall_lower" if recall_lower < 0 else
                "unsafe_effort_upper" if effort_upper > 0 else "nonpositive_utility"
            )
            predictions.append(LineActionPrediction(
                recall_lower, recall_upper, effort_lower, effort_upper,
                float(np.clip(confidence, 0.0, 1.0)), accepted, reason,
            ))
        return predictions

    def select_best(self, actions: Sequence[LineBoundaryAction], rho: float = 0.5) -> tuple[LineBoundaryAction, LineActionPrediction] | None:
        predictions = self.predict(actions, rho)
        eligible = [(a, p) for a, p in zip(actions, predictions) if p.accepted]
        if not eligible:
            return None
        return max(eligible, key=lambda item: (item[1].utility_center, item[1].confidence, -item[0].promote_index, -item[0].demote_index))


def apply_single_action(anchor_scores: Sequence[float], action: LineBoundaryAction | None) -> np.ndarray:
    anchor = np.asarray(anchor_scores, dtype=float)
    if action is None:
        return anchor.copy()
    order = _stable_order(anchor).tolist()
    p = order.index(action.promote_index); d = order.index(action.demote_index)
    order[p], order[d] = order[d], order[p]
    result = np.empty(len(anchor), dtype=float)
    for rank, index in enumerate(order):
        result[index] = float(len(anchor) - rank) + 1e-9 * anchor[index]
    return result
