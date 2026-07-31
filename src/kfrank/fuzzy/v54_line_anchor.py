"""Exact reconstruction of the protected v5.4 structural line anchor."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .fuzzifier import QuantileFuzzifier
from .line_pairwise_ranker import rank_percentile


def protected_grouped_indices(
    targets: Sequence[str], excluded_projects: Iterable[str]
) -> np.ndarray:
    """Reproduce the protected builder's target-group concatenation order.

    The v5.4 builder first inserted hard-sample rows into a dictionary keyed by
    target project and only then concatenated the non-excluded project groups.
    HistGradientBoosting's early-stopping split is order-sensitive, so a plain
    boolean mask is not an exact reconstruction even when it selects identical
    rows.
    """

    values = np.asarray(targets)
    excluded = set(excluded_projects)
    target_order: list[str] = []
    seen: set[str] = set()
    for value in values.tolist():
        project = str(value)
        if project not in seen:
            seen.add(project)
            target_order.append(project)
    groups = [np.flatnonzero(values == project) for project in target_order if project not in excluded]
    if not groups:
        return np.empty(0, dtype=np.int64)
    return np.concatenate(groups).astype(np.int64, copy=False)


@dataclass
class V54StructuralLineAnchor:
    """Frozen balanced structural HGB plus 0.30 adaptive rank union."""

    random_state: int
    fuzzifier: QuantileFuzzifier | None = None
    model: HistGradientBoostingClassifier | None = None

    def fit(
        self,
        x: np.ndarray,
        labels: Sequence[int],
        feature_names: Sequence[str],
    ) -> "V54StructuralLineAnchor":
        x = np.asarray(x, dtype=np.float32)
        y = np.asarray(labels, dtype=np.int8)
        if x.ndim != 2 or len(x) != len(y):
            raise ValueError("x and labels must be aligned")
        if x.shape[1] != len(feature_names):
            raise ValueError("feature_names must match x")
        self.fuzzifier = QuantileFuzzifier(
            membership="quantile3", random_state=self.random_state
        ).fit(x, feature_names, y)
        fuzzy_x = self.fuzzifier.transform(x).reshape(len(x), -1).astype(np.float32)
        positives = max(int(np.sum(y == 1)), 1)
        negatives = max(int(np.sum(y == 0)), 1)
        weights = np.where(
            y == 1,
            len(y) / (2.0 * positives),
            len(y) / (2.0 * negatives),
        ).astype(np.float64)
        # These are the exact protected-v5.4 "balanced" expert weights.
        # Column 12 is top20loc-indicator in STRUCTURAL_MODEL_FIELDS.
        in_top20 = x[:, 12] >= 0.5
        weights[(y == 1) & ~in_top20] *= 10.0
        weights[(y == 1) & in_top20] *= 2.0
        weights[(y == 0) & in_top20] *= 4.0
        self.model = HistGradientBoostingClassifier(
            learning_rate=0.06,
            max_iter=100,
            max_leaf_nodes=31,
            min_samples_leaf=25,
            l2_regularization=0.30,
            early_stopping=True,
            validation_fraction=0.10,
            n_iter_no_change=10,
            random_state=self.random_state,
        )
        self.model.fit(fuzzy_x, y, sample_weight=weights)
        return self

    def utility(self, x: np.ndarray) -> np.ndarray:
        if self.fuzzifier is None or self.model is None:
            raise RuntimeError("v5.4 line anchor is not fitted")
        x = np.asarray(x, dtype=np.float32)
        fuzzy_x = self.fuzzifier.transform(x).reshape(len(x), -1).astype(np.float32)
        return self.model.predict_proba(fuzzy_x)[:, 1]

    def score_file(self, x: np.ndarray, fuzzy_scores: Sequence[float]) -> np.ndarray:
        """Return the exact v5.4 l0.30 fuzzy-rank adaptive union."""

        fuzzy_rank = rank_percentile(fuzzy_scores)
        model_rank = rank_percentile(self.utility(x))
        return 0.70 * fuzzy_rank + 0.30 * np.maximum(fuzzy_rank, model_rank)

    @property
    def iterations(self) -> int:
        if self.model is None:
            raise RuntimeError("v5.4 line anchor is not fitted")
        return int(self.model.n_iter_)
