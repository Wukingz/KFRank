"""Bounded file-probability residuals anchored at protected v5.4 scores."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler


def _clip_probability(values: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(values, dtype=float), 1e-7, 1.0 - 1e-7)


def _logit(values: np.ndarray) -> np.ndarray:
    p = _clip_probability(values)
    return np.log(p) - np.log1p(-p)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    result = np.empty_like(x)
    positive = x >= 0
    result[positive] = 1.0 / (1.0 + np.exp(-x[positive]))
    exp_x = np.exp(x[~positive])
    result[~positive] = exp_x / (1.0 + exp_x)
    return result


def project_equal_weights(projects: Sequence[str], labels: Sequence[int]) -> np.ndarray:
    """Give each project equal total loss mass and balance classes within project."""
    project_array = np.asarray(projects, dtype=object)
    y = np.asarray(labels, dtype=np.int8)
    if len(project_array) != len(y) or not len(y):
        raise ValueError("projects and labels must be nonempty and aligned")
    unique = sorted(set(project_array.tolist()))
    result = np.zeros(len(y), dtype=float)
    total_per_project = len(y) / len(unique)
    for project in unique:
        project_mask = project_array == project
        pos = project_mask & (y == 1)
        neg = project_mask & (y == 0)
        if np.any(pos) and np.any(neg):
            result[pos] = 0.5 * total_per_project / int(np.sum(pos))
            result[neg] = 0.5 * total_per_project / int(np.sum(neg))
        elif np.any(pos):
            result[pos] = total_per_project / int(np.sum(pos))
        elif np.any(neg):
            result[neg] = total_per_project / int(np.sum(neg))
    if np.any(result <= 0) or np.any(~np.isfinite(result)):
        raise ValueError("invalid project-equal weights")
    return result


@dataclass(frozen=True)
class FileResidualPrediction:
    anchor_probability: float
    raw_residual: float
    bounded_residual: float
    it2_strength: float
    final_probability: float
    fallback_reason: str | None


@dataclass(frozen=True)
class FileResidualArrays:
    anchor_probability: np.ndarray
    raw_residual: np.ndarray
    bounded_residual: np.ndarray
    it2_strength: np.ndarray
    final_probability: np.ndarray
    active: np.ndarray


class AnchoredFileResidualModel:
    """Low-capacity auxiliary predictor converted to a bounded anchor-logit residual."""

    def __init__(
        self,
        backend: str,
        correction_cap: float,
        random_state: int,
        *,
        max_leaf_nodes: int | None = None,
        activation_quantile: float = 0.60,
    ) -> None:
        if backend not in {"gam", "hgb"}:
            raise ValueError("backend must be gam or hgb")
        if correction_cap <= 0 or not 0.0 <= activation_quantile < 1.0:
            raise ValueError("invalid residual configuration")
        self.backend = backend
        self.correction_cap = float(correction_cap)
        self.random_state = int(random_state)
        self.max_leaf_nodes = max_leaf_nodes
        self.activation_quantile = float(activation_quantile)
        self.model = None
        self.activation_threshold = float("inf")
        self.feature_count = 0

    def _make_model(self):
        if self.backend == "gam":
            return make_pipeline(
                SplineTransformer(n_knots=4, degree=2, include_bias=False),
                StandardScaler(),
                LogisticRegression(C=0.30, max_iter=600, solver="lbfgs", random_state=self.random_state),
            )
        return HistGradientBoostingClassifier(
            learning_rate=0.06,
            max_iter=120,
            max_leaf_nodes=int(self.max_leaf_nodes or 7),
            max_depth=3,
            min_samples_leaf=40,
            l2_regularization=0.50,
            early_stopping=True,
            random_state=self.random_state,
        )

    def fit(
        self,
        x: np.ndarray,
        labels: Sequence[int],
        anchor_probabilities: Sequence[float],
        projects: Sequence[str],
        sample_weight: Sequence[float] | None = None,
    ) -> "AnchoredFileResidualModel":
        x = np.asarray(x, dtype=float)
        y = np.asarray(labels, dtype=np.int8)
        anchor = _clip_probability(np.asarray(anchor_probabilities, dtype=float))
        if x.ndim != 2 or len(x) != len(y) or len(y) != len(anchor) or len(y) != len(projects):
            raise ValueError("file residual fit arrays must be aligned")
        if len(np.unique(y)) != 2:
            raise ValueError("file residual training requires both classes")
        weights = (
            project_equal_weights(projects, y)
            if sample_weight is None
            else np.asarray(sample_weight, dtype=float).copy()
        )
        if weights.shape != y.shape or np.any(~np.isfinite(weights)) or np.any(weights <= 0):
            raise ValueError("sample_weight must be finite, positive and aligned")
        weights *= len(weights) / float(np.sum(weights))
        # CVaR-style project emphasis based only on anchor training loss.
        project_array = np.asarray(projects, dtype=object)
        losses = -(y * np.log(anchor) + (1 - y) * np.log1p(-anchor))
        project_loss = {p: float(np.average(losses[project_array == p], weights=weights[project_array == p])) for p in sorted(set(projects))}
        tail_cut = float(np.quantile(list(project_loss.values()), 0.75))
        for project, value in project_loss.items():
            if value >= tail_cut:
                weights[project_array == project] *= 1.25
        weights *= len(weights) / float(np.sum(weights))
        self.model = self._make_model()
        self.model.fit(x, y, **({"sample_weight": weights} if self.backend == "hgb" else {"logisticregression__sample_weight": weights}))
        self.feature_count = x.shape[1]
        raw = self._raw_residual(x, anchor)
        self.activation_threshold = float(np.quantile(np.abs(raw), self.activation_quantile))
        return self

    def _raw_residual(self, x: np.ndarray, anchor: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("file residual model is not fitted")
        auxiliary = _clip_probability(self.model.predict_proba(np.asarray(x, dtype=float))[:, 1])
        return _logit(auxiliary) - _logit(anchor)

    def predict_arrays(
        self,
        x: np.ndarray,
        anchor_probabilities: Sequence[float],
        it2_strength: Sequence[float] | None = None,
    ) -> FileResidualArrays:
        x = np.asarray(x, dtype=float)
        anchor = _clip_probability(np.asarray(anchor_probabilities, dtype=float))
        if x.ndim != 2 or x.shape[1] != self.feature_count or len(x) != len(anchor):
            raise ValueError("file residual prediction arrays do not match fitted model")
        raw = self._raw_residual(x, anchor)
        active = np.abs(raw) >= self.activation_threshold
        eta = np.ones(len(x), dtype=float) if it2_strength is None else np.clip(np.asarray(it2_strength, dtype=float), 0.0, 1.0)
        if len(eta) != len(x):
            raise ValueError("it2_strength must match x")
        eta = eta * active.astype(float)
        bounded = self.correction_cap * np.tanh(raw)
        final = _sigmoid(_logit(anchor) + eta * bounded)
        return FileResidualArrays(anchor, raw, bounded, eta, final, active)

    def predict_probability(
        self,
        x: np.ndarray,
        anchor_probabilities: Sequence[float],
        it2_strength: Sequence[float] | None = None,
    ) -> np.ndarray:
        return self.predict_arrays(x, anchor_probabilities, it2_strength).final_probability

    def predict_residual(self, x: np.ndarray, anchor_probabilities: Sequence[float]) -> np.ndarray:
        return self.predict_arrays(x, anchor_probabilities).bounded_residual

    def predict_records(
        self, x: np.ndarray, anchor_probabilities: Sequence[float], it2_strength: Sequence[float] | None = None
    ) -> list[FileResidualPrediction]:
        arrays = self.predict_arrays(x, anchor_probabilities, it2_strength)
        return [
            FileResidualPrediction(
                float(arrays.anchor_probability[i]), float(arrays.raw_residual[i]),
                float(arrays.bounded_residual[i]), float(arrays.it2_strength[i]),
                float(arrays.final_probability[i]), None if arrays.active[i] else "below_training_activation_threshold",
            )
            for i in range(len(arrays.anchor_probability))
        ]
