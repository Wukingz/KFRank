"""Project-envelope interval Type-2 memberships for KFRank-DRIT2-AIFR.

The outer target is never used to fit a membership function.  A Type-1
fuzzifier is fitted independently for every source project and every source
project receives exactly one vote in the lower/upper membership quantiles.
Consequently a large source project cannot dominate the footprint of
uncertainty (FOU) merely because it contains more rows.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .fuzzifier import QuantileFuzzifier


class TargetLeakageError(ValueError):
    """Raised when an outer target is present in membership-fitting data."""


@dataclass(frozen=True)
class IntervalMembership:
    """Lower and upper interval Type-2 membership tensors.

    Both arrays have shape ``(samples, features, linguistic_terms)``.
    """

    lower: np.ndarray
    upper: np.ndarray

    def __post_init__(self) -> None:
        if self.lower.shape != self.upper.shape:
            raise ValueError("lower and upper memberships must have equal shapes")
        if self.lower.ndim != 3:
            raise ValueError("membership tensors must be three-dimensional")
        if not np.all(np.isfinite(self.lower)) or not np.all(np.isfinite(self.upper)):
            raise ValueError("membership tensors must be finite")
        if np.any(self.lower < -1e-12) or np.any(self.upper > 1.0 + 1e-12):
            raise ValueError("membership values must be in [0, 1]")
        if np.any(self.lower > self.upper + 1e-12):
            raise ValueError("lower membership cannot exceed upper membership")

    @property
    def fou(self) -> np.ndarray:
        """Return the footprint-of-uncertainty width."""
        return self.upper - self.lower

    @property
    def midpoint(self) -> np.ndarray:
        """Return the interval midpoint used by Type-1-compatible learners."""
        return 0.5 * (self.lower + self.upper)

    def as_tuple(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.lower, self.upper


@dataclass(frozen=True)
class _ProjectFuzzifier:
    project: str
    row_count: int
    impute_values: np.ndarray
    fuzzifier: QuantileFuzzifier


def _finite_impute_values(x: np.ndarray) -> np.ndarray:
    clean = np.asarray(x, dtype=float).copy()
    clean[~np.isfinite(clean)] = np.nan
    with np.errstate(all="ignore"):
        values = np.nanmedian(clean, axis=0)
    if np.any(~np.isfinite(values)):
        bad = np.flatnonzero(~np.isfinite(values)).tolist()
        raise ValueError(f"features contain no finite training value: {bad}")
    return np.asarray(values, dtype=float)


def _impute(x: np.ndarray, values: np.ndarray) -> np.ndarray:
    result = np.asarray(x, dtype=float).copy()
    bad = ~np.isfinite(result)
    if np.any(bad):
        result[bad] = np.broadcast_to(values, result.shape)[bad]
    return result


class ProjectIntervalType2Fuzzifier:
    """Fit project-specific Type-1 sets and form an equal-project IT2 envelope."""

    def __init__(
        self,
        membership: str = "quantile3",
        lower_quantile: float = 0.10,
        upper_quantile: float = 0.90,
        min_source_projects: int = 2,
        min_project_rows: int = 2,
        random_state: int = 0,
    ) -> None:
        if not 0.0 <= lower_quantile < upper_quantile <= 1.0:
            raise ValueError("membership quantiles must satisfy 0 <= lower < upper <= 1")
        if min_source_projects < 2:
            raise ValueError("an interval project envelope needs at least two source projects")
        if min_project_rows < 1:
            raise ValueError("min_project_rows must be positive")
        self.membership = membership
        self.lower_quantile = float(lower_quantile)
        self.upper_quantile = float(upper_quantile)
        self.min_source_projects = int(min_source_projects)
        self.min_project_rows = int(min_project_rows)
        self.random_state = int(random_state)
        self.feature_names: List[str] = []
        self.source_projects: List[str] = []
        self._models: List[_ProjectFuzzifier] = []
        self._pooled_fuzzifier: QuantileFuzzifier | None = None
        self._pooled_impute_values: np.ndarray | None = None
        self.outer_target: str | None = None

    @property
    def terms(self) -> List[str]:
        self._require_fitted()
        return list(self._models[0].fuzzifier.terms)

    @property
    def term_to_index(self) -> Dict[str, int]:
        self._require_fitted()
        return dict(self._models[0].fuzzifier.term_to_index)

    def fit(
        self,
        x: np.ndarray,
        projects: Sequence[str],
        feature_names: Sequence[str],
        y: np.ndarray | None = None,
        *,
        outer_target: str | None = None,
    ) -> "ProjectIntervalType2Fuzzifier":
        x = np.asarray(x, dtype=float)
        project_array = np.asarray([str(project) for project in projects], dtype=object)
        if x.ndim != 2:
            raise ValueError("x must be a two-dimensional feature matrix")
        if len(project_array) != len(x):
            raise ValueError("projects and x must have equal row counts")
        if x.shape[1] != len(feature_names):
            raise ValueError("feature_names must match the columns of x")
        if len(x) == 0:
            raise ValueError("membership fitting data cannot be empty")
        if y is not None and len(y) != len(x):
            raise ValueError("y and x must have equal row counts")
        unique_projects = sorted(set(project_array.tolist()))
        if outer_target is not None and str(outer_target) in unique_projects:
            raise TargetLeakageError(
                f"outer target {outer_target!r} is present in membership-fitting rows"
            )
        if len(unique_projects) < self.min_source_projects:
            raise ValueError(
                f"need at least {self.min_source_projects} source projects, got {len(unique_projects)}"
            )

        labels = None if y is None else np.asarray(y)
        models: List[_ProjectFuzzifier] = []
        for project_index, project in enumerate(unique_projects):
            mask = project_array == project
            row_count = int(np.sum(mask))
            if row_count < self.min_project_rows:
                raise ValueError(
                    f"source project {project!r} has {row_count} rows; "
                    f"minimum is {self.min_project_rows}"
                )
            project_x = x[mask]
            impute_values = _finite_impute_values(project_x)
            project_x = _impute(project_x, impute_values)
            project_y = None if labels is None else labels[mask]
            fuzzifier = QuantileFuzzifier(
                self.membership, self.random_state + project_index
            ).fit(project_x, feature_names, project_y)
            models.append(_ProjectFuzzifier(project, row_count, impute_values, fuzzifier))

        pooled_impute = _finite_impute_values(x)
        pooled_x = _impute(x, pooled_impute)
        pooled = QuantileFuzzifier(self.membership, self.random_state).fit(
            pooled_x, feature_names, labels
        )
        self.feature_names = list(feature_names)
        self.source_projects = unique_projects
        self._models = models
        self._pooled_fuzzifier = pooled
        self._pooled_impute_values = pooled_impute
        self.outer_target = None if outer_target is None else str(outer_target)
        return self

    def transform_project_memberships(self, x: np.ndarray) -> np.ndarray:
        """Return one Type-1 membership tensor per source project.

        Shape is ``(projects, samples, features, linguistic_terms)``.
        """
        self._require_fitted()
        x = self._validate_transform_x(x)
        tensors = [
            model.fuzzifier.transform(_impute(x, model.impute_values))
            for model in self._models
        ]
        return np.stack(tensors, axis=0)

    def transform(self, x: np.ndarray) -> IntervalMembership:
        project_memberships = self.transform_project_memberships(x)
        lower = np.quantile(project_memberships, self.lower_quantile, axis=0)
        upper = np.quantile(project_memberships, self.upper_quantile, axis=0)
        lower = np.clip(np.minimum(lower, upper), 0.0, 1.0)
        upper = np.clip(np.maximum(lower, upper), 0.0, 1.0)
        return IntervalMembership(lower=lower, upper=upper)

    def transform_type1(self, x: np.ndarray) -> np.ndarray:
        """Return the pooled Type-1 membership used by the required ablation."""
        self._require_fitted()
        assert self._pooled_fuzzifier is not None
        assert self._pooled_impute_values is not None
        x = self._validate_transform_x(x)
        return self._pooled_fuzzifier.transform(_impute(x, self._pooled_impute_values))

    def boundary_records(self) -> List[Dict[str, Any]]:
        self._require_fitted()
        records: List[Dict[str, Any]] = []
        for model in self._models:
            for record in model.fuzzifier.boundary_records(model.project):
                records.append(
                    {
                        "source_project": model.project,
                        "source_rows": model.row_count,
                        "outer_target": self.outer_target or "",
                        "lower_quantile": self.lower_quantile,
                        "upper_quantile": self.upper_quantile,
                        **record,
                    }
                )
        return records

    def training_manifest(self) -> Dict[str, Any]:
        """Return a deterministic, JSON-serializable membership audit manifest."""
        self._require_fitted()
        records = self.boundary_records()
        encoded = json.dumps(
            records, ensure_ascii=True, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return {
            "method": "project-envelope-interval-type2",
            "membership": self.membership,
            "outer_target": self.outer_target or "",
            "outer_target_training_rows": 0,
            "source_projects": list(self.source_projects),
            "source_project_count": len(self.source_projects),
            "source_rows": {model.project: model.row_count for model in self._models},
            "lower_quantile": self.lower_quantile,
            "upper_quantile": self.upper_quantile,
            "boundary_sha256": hashlib.sha256(encoded).hexdigest(),
        }

    def _validate_transform_x(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if x.ndim != 2:
            raise ValueError("x must be a two-dimensional feature matrix")
        if x.shape[1] != len(self.feature_names):
            raise ValueError("x has a different feature count from fitted data")
        return x

    def _require_fitted(self) -> None:
        if not self._models:
            raise RuntimeError("ProjectIntervalType2Fuzzifier is not fitted")


def project_equal_membership_envelope(
    project_memberships: Mapping[str, np.ndarray],
    lower_quantile: float = 0.10,
    upper_quantile: float = 0.90,
) -> IntervalMembership:
    """Form an equal-project envelope from precomputed Type-1 memberships."""
    if not project_memberships:
        raise ValueError("project_memberships cannot be empty")
    if not 0.0 <= lower_quantile < upper_quantile <= 1.0:
        raise ValueError("membership quantiles must satisfy 0 <= lower < upper <= 1")
    ordered = [np.asarray(project_memberships[key], dtype=float) for key in sorted(project_memberships)]
    shape = ordered[0].shape
    if any(array.shape != shape for array in ordered):
        raise ValueError("all project membership tensors must have equal shapes")
    stacked = np.stack(ordered, axis=0)
    if np.any(~np.isfinite(stacked)):
        raise ValueError("project membership tensors must be finite")
    lower = np.quantile(stacked, lower_quantile, axis=0)
    upper = np.quantile(stacked, upper_quantile, axis=0)
    return IntervalMembership(np.clip(lower, 0.0, 1.0), np.clip(upper, 0.0, 1.0))
