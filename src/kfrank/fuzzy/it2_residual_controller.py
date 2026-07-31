"""Direction-consistent project-envelope IT2 control for bounded residuals."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class IT2ContextEffect:
    key: str
    center: float
    width: float
    lower: float
    upper: float
    support_projects: int
    support_records: int
    backoff_level: str


@dataclass(frozen=True)
class IT2StrengthOutput:
    strength: np.ndarray
    center: np.ndarray
    width: np.ndarray
    context_key: tuple[str, ...]
    fallback_reason: tuple[str | None, ...]


class DirectionalIT2ResidualController:
    """Pool signed residual utility across projects and continuously shrink corrections."""

    TERMS = ("low", "medium", "high")

    def __init__(
        self,
        *,
        lower_quantile: float = 0.20,
        upper_quantile: float = 0.80,
        min_source_projects: int = 4,
        min_context_records: int = 200,
        rho: float = 0.5,
        epsilon: float = 1e-8,
    ) -> None:
        if not 0 <= lower_quantile < upper_quantile <= 1:
            raise ValueError("invalid IT2 project quantiles")
        if min_source_projects < 2 or min_context_records < 1 or rho < 0:
            raise ValueError("invalid IT2 controller settings")
        self.lower_quantile = float(lower_quantile)
        self.upper_quantile = float(upper_quantile)
        self.min_source_projects = int(min_source_projects)
        self.min_context_records = int(min_context_records)
        self.rho = float(rho)
        self.epsilon = float(epsilon)
        self.project_bounds: dict[str, np.ndarray] = {}
        self.effects: dict[str, IT2ContextEffect] = {}
        self.source_projects: tuple[str, ...] = ()

    @staticmethod
    def _bounds(x: np.ndarray) -> np.ndarray:
        return np.quantile(x, [1 / 3, 2 / 3], axis=0).T

    @classmethod
    def _bin(cls, values: np.ndarray, bounds: np.ndarray) -> np.ndarray:
        result = np.zeros_like(values, dtype=np.int8)
        result[values > bounds[:, 0]] = 1
        result[values > bounds[:, 1]] = 2
        return result

    @classmethod
    def _key(cls, first: int, second: int) -> str:
        return f"{cls.TERMS[int(first)]}|{cls.TERMS[int(second)]}"

    def fit(
        self,
        context_features: np.ndarray,
        signed_effects: Sequence[float],
        projects: Sequence[str],
        *,
        outer_target: str | None = None,
    ) -> "DirectionalIT2ResidualController":
        x = np.asarray(context_features, dtype=float)
        effect = np.asarray(signed_effects, dtype=float)
        project_array = np.asarray(projects, dtype=object)
        if x.ndim != 2 or x.shape[1] != 2 or len(x) != len(effect) or len(effect) != len(project_array):
            raise ValueError("IT2 context inputs must be aligned with exactly two features")
        unique = sorted(set(project_array.tolist()))
        if outer_target is not None and outer_target in unique:
            raise ValueError("outer target leaked into IT2 controller fitting")
        if len(unique) < self.min_source_projects:
            raise ValueError("insufficient source projects for IT2 controller")
        self.project_bounds = {p: self._bounds(x[project_array == p]) for p in unique}
        self.source_projects = tuple(unique)
        project_context_values: dict[str, dict[str, tuple[float, int]]] = defaultdict(dict)
        for project in unique:
            mask = project_array == project
            bins = self._bin(x[mask], self.project_bounds[project])
            local_effect = effect[mask]
            for a in range(3):
                for b in range(3):
                    local = (bins[:, 0] == a) & (bins[:, 1] == b)
                    if np.any(local):
                        project_context_values[self._key(a, b)][project] = (float(np.mean(local_effect[local])), int(np.sum(local)))
                parent = bins[:, 0] == a
                if np.any(parent):
                    project_context_values[f"{self.TERMS[a]}|*"][project] = (float(np.mean(local_effect[parent])), int(np.sum(parent)))
            project_context_values["*|*"][project] = (float(np.mean(local_effect)), int(np.sum(mask)))
        effects: dict[str, IT2ContextEffect] = {}
        for key, per_project in sorted(project_context_values.items()):
            values = np.asarray([v[0] for _, v in sorted(per_project.items())], dtype=float)
            records = int(sum(v[1] for v in per_project.values()))
            if len(values) < self.min_source_projects or records < self.min_context_records:
                continue
            lower = float(np.quantile(values, self.lower_quantile))
            upper = float(np.quantile(values, self.upper_quantile))
            effects[key] = IT2ContextEffect(
                key, 0.5 * (lower + upper), max(0.0, upper - lower), lower, upper,
                len(values), records, "specific" if "*" not in key else ("parent" if key != "*|*" else "global"),
            )
        if "*|*" not in effects:
            raise ValueError("global IT2 context lacks support")
        self.effects = effects
        return self

    def _modal_context(self, row: np.ndarray) -> tuple[int, int]:
        assignments = np.asarray([self._bin(row.reshape(1, 2), b)[0] for _, b in sorted(self.project_bounds.items())])
        modes = []
        for col in range(2):
            counts = np.bincount(assignments[:, col], minlength=3)
            modes.append(int(np.flatnonzero(counts == np.max(counts))[0]))
        return modes[0], modes[1]

    def predict_strength(self, context_features: np.ndarray, raw_residual: Sequence[float]) -> IT2StrengthOutput:
        if not self.effects:
            raise RuntimeError("IT2 controller is not fitted")
        x = np.asarray(context_features, dtype=float)
        raw = np.asarray(raw_residual, dtype=float)
        if x.ndim != 2 or x.shape[1] != 2 or len(x) != len(raw):
            raise ValueError("IT2 prediction inputs are invalid")
        strength = np.zeros(len(x), dtype=float)
        centers = np.zeros(len(x), dtype=float)
        widths = np.zeros(len(x), dtype=float)
        keys: list[str] = []
        reasons: list[str | None] = []
        for i, row in enumerate(x):
            if np.any(~np.isfinite(row)) or not np.isfinite(raw[i]):
                keys.append("invalid"); reasons.append("nonfinite_context"); continue
            a, b = self._modal_context(row)
            candidates = (self._key(a, b), f"{self.TERMS[a]}|*", "*|*")
            key = next(k for k in candidates if k in self.effects)
            record = self.effects[key]
            aligned = max(0.0, float(np.sign(raw[i]) * record.center))
            eta = aligned / (aligned + self.rho * record.width + self.epsilon) if aligned > 0 else 0.0
            strength[i] = float(np.clip(eta, 0.0, 1.0))
            centers[i] = record.center; widths[i] = record.width; keys.append(key)
            reasons.append(None if aligned > 0 else "effect_direction_conflict")
        return IT2StrengthOutput(strength, centers, widths, tuple(keys), tuple(reasons))

    def audit_records(self) -> list[Mapping[str, object]]:
        return [record.__dict__ for _, record in sorted(self.effects.items())]

