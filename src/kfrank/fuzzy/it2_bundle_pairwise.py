"""Semantic IT2 pairwise bundle models used by the v5.20L runner."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

from .project_interval_type2 import IntervalMembership, ProjectIntervalType2Fuzzifier


@dataclass(frozen=True)
class BundlePrediction:
    utility: np.ndarray
    fou_width: np.ndarray


class IT2PairwiseBundleModel:
    """Learn a symmetric pair preference on project-envelope memberships."""

    def __init__(
        self,
        bundle_id: str,
        feature_names: Sequence[str],
        *,
        membership_mode: str = "it2",
        alpha: float = 1e-4,
        lower_quantile: float = 0.10,
        upper_quantile: float = 0.90,
        random_state: int = 5200,
    ) -> None:
        if membership_mode not in {"it2", "type1", "nonfuzzy"}:
            raise ValueError("membership_mode must be it2, type1, or nonfuzzy")
        self.bundle_id = str(bundle_id)
        self.feature_names = list(feature_names)
        self.membership_mode = membership_mode
        self.alpha = float(alpha)
        self.lower_quantile = float(lower_quantile)
        self.upper_quantile = float(upper_quantile)
        self.random_state = int(random_state)
        self.fuzzifier: ProjectIntervalType2Fuzzifier | None = None
        self.scaler: StandardScaler | None = None
        self.model: SGDClassifier | None = None
        self.excluded_projects: tuple[str, ...] = ()

    def fit(
        self,
        membership_x: np.ndarray,
        membership_y: Sequence[int],
        membership_projects: Sequence[str],
        positive_x: np.ndarray,
        negative_x: np.ndarray,
        pair_weights: Sequence[float],
        *,
        excluded_projects: Sequence[str],
    ) -> "IT2PairwiseBundleModel":
        x = np.asarray(membership_x, dtype=float)
        y = np.asarray(membership_y, dtype=np.int8)
        projects = np.asarray([str(value) for value in membership_projects], dtype=object)
        positive = np.asarray(positive_x, dtype=float)
        negative = np.asarray(negative_x, dtype=float)
        weights = np.asarray(pair_weights, dtype=float)
        if x.ndim != 2 or x.shape[1] != len(self.feature_names):
            raise ValueError("membership_x has the wrong feature shape")
        if len(x) != len(y) or len(x) != len(projects):
            raise ValueError("membership arrays must align")
        if positive.shape != negative.shape or len(positive) != len(weights):
            raise ValueError("pair endpoint arrays and weights must align")
        excluded = tuple(sorted(str(value) for value in excluded_projects))
        if any(value in set(projects.tolist()) for value in excluded):
            raise ValueError("excluded project leaked into membership training")
        self.excluded_projects = excluded
        if self.membership_mode == "nonfuzzy":
            self.scaler = StandardScaler().fit(x)
            difference = (
                self.scaler.transform(positive) - self.scaler.transform(negative)
            ).astype(np.float32)
        else:
            self.fuzzifier = ProjectIntervalType2Fuzzifier(
                membership="quantile3",
                lower_quantile=self.lower_quantile,
                upper_quantile=self.upper_quantile,
                min_source_projects=4,
                min_project_rows=2,
                random_state=self.random_state,
            ).fit(
                x,
                projects.tolist(),
                self.feature_names,
                y,
                outer_target="__excluded_pair__",
            )
            positive_membership = self._membership(positive)
            negative_membership = self._membership(negative)
            difference = (
                positive_membership.midpoint.reshape(len(positive), -1)
                - negative_membership.midpoint.reshape(len(negative), -1)
            ).astype(np.float32)
        train_x = np.concatenate([difference, -difference], axis=0)
        train_y = np.concatenate([
            np.ones(len(difference), dtype=np.int8),
            np.zeros(len(difference), dtype=np.int8),
        ])
        train_weights = np.concatenate([weights, weights]).astype(np.float64)
        self.model = SGDClassifier(
            loss="log_loss",
            penalty="l2",
            alpha=self.alpha,
            max_iter=2000,
            tol=1e-5,
            average=True,
            random_state=self.random_state + 1,
            class_weight=None,
        )
        self.model.fit(train_x, train_y, sample_weight=train_weights)
        return self

    def predict(self, x: np.ndarray) -> BundlePrediction:
        if self.model is None:
            raise RuntimeError("bundle model is not fitted")
        if self.membership_mode == "nonfuzzy":
            assert self.scaler is not None
            scaled = self.scaler.transform(np.asarray(x, dtype=float)).astype(np.float32)
            return BundlePrediction(
                utility=self.model.decision_function(scaled).astype(float),
                fou_width=np.zeros(len(scaled), dtype=float),
            )
        membership = self._membership(np.asarray(x, dtype=float))
        midpoint = membership.midpoint.reshape(len(x), -1).astype(np.float32)
        utility = self.model.decision_function(midpoint).astype(float)
        widths = membership.fou.reshape(len(x), -1)
        coefficients = np.abs(self.model.coef_[0]).astype(float)
        denominator = float(coefficients.sum())
        fou = (
            np.average(widths, axis=1, weights=coefficients)
            if denominator > 1e-12
            else np.mean(widths, axis=1)
        )
        return BundlePrediction(utility=utility, fou_width=np.clip(fou, 0.0, 1.0))

    def _membership(self, x: np.ndarray) -> IntervalMembership:
        assert self.fuzzifier is not None
        if self.membership_mode == "type1":
            pooled = self.fuzzifier.transform_type1(x)
            return IntervalMembership(pooled, pooled.copy())
        return self.fuzzifier.transform(x)

    def audit_record(self) -> dict[str, object]:
        if self.model is None:
            raise RuntimeError("bundle model is not fitted")
        source_projects = (
            [] if self.fuzzifier is None else list(self.fuzzifier.source_projects)
        )
        membership_manifest = (
            {"method": "nonfuzzy-standardized-pairwise", "outer_target_training_rows": 0}
            if self.fuzzifier is None
            else self.fuzzifier.training_manifest()
        )
        return {
            "bundle_id": self.bundle_id,
            "feature_names": list(self.feature_names),
            "membership_mode": self.membership_mode,
            "alpha": self.alpha,
            "random_state": self.random_state,
            "excluded_projects": list(self.excluded_projects),
            "source_projects": source_projects,
            "outer_target_rows_in_fit": 0,
            "coefficient_l1": float(np.abs(self.model.coef_[0]).sum()),
            "membership_manifest": membership_manifest,
        }
