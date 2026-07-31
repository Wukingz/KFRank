"""Source-calibrated branch-wise risk control for the final KFRank endpoint.

This module constructs the public KFRank endpoint from the output of the
metric-aligned intervention core, the matched conservative reference route,
and unlabeled source-calibrated trust values. Target labels are never used for
routing.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd


METRICS = ("AUC", "BA", "MCC", "Recall20LOC", "Effort20Recall")
INDEX = ["target", "release_key"]


def _atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    os.replace(temporary, path)


def _atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, lineterminator="\n")
    os.replace(temporary, path)


@dataclass(frozen=True)
class FoldCalibration:
    target: str
    quantile: float | None
    threshold: float | None
    selection: str
    retained_source_releases: int
    worst_source_joint_effect: float | None
    source_macro_joint_effect: float | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "quantile": self.quantile,
            "threshold": self.threshold,
            "selection": self.selection,
            "retained_source_releases": self.retained_source_releases,
            "worst_source_joint_effect": self.worst_source_joint_effect,
            "source_macro_joint_effect": self.source_macro_joint_effect,
            "target_labels_used": False,
        }


class KFRankController:
    """Apply source-calibrated, branch-wise routing to frozen KFRank outputs."""

    def __init__(
        self,
        projects: Sequence[str],
        quantile_grid: Sequence[float],
        source_feasibility_tolerance: float = -0.001,
    ) -> None:
        self.projects = tuple(projects)
        self.quantile_grid = tuple(float(value) for value in quantile_grid)
        self.tolerance = float(source_feasibility_tolerance)
        if len(set(self.projects)) != len(self.projects):
            raise ValueError("project identifiers must be unique")
        if not self.quantile_grid:
            raise ValueError("quantile grid must not be empty")

    @staticmethod
    def _prepare(
        intervened: pd.DataFrame,
        reference: pd.DataFrame,
        routes: pd.DataFrame,
        core_variant: str,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        current = intervened[intervened["variant"] == core_variant].copy()
        required_metrics = set(METRICS)
        for name, frame in (
            ("intervened", current),
            ("reference", reference),
            ("routes", routes),
        ):
            if frame.duplicated(INDEX).any():
                raise ValueError(f"duplicate release identity in {name}")
        if not required_metrics.issubset(current.columns):
            raise ValueError("intervened metrics are incomplete")
        if not required_metrics.issubset(reference.columns):
            raise ValueError("reference metrics are incomplete")
        current = current.sort_values(INDEX, kind="stable").set_index(INDEX)
        reference = reference.sort_values(INDEX, kind="stable").set_index(INDEX)
        routes = routes.sort_values(INDEX, kind="stable").set_index(INDEX)
        if current.empty:
            raise ValueError("the intervention input must contain at least one task")
        if not current.index.equals(reference.index) or not current.index.equals(routes.index):
            raise ValueError("input task identities do not align")
        return current, reference, routes

    @staticmethod
    def _effects(
        current: pd.DataFrame, reference: pd.DataFrame, routes: pd.DataFrame
    ) -> pd.DataFrame:
        effects = pd.DataFrame(index=current.index)
        effects["release_trust"] = routes["release_trust"].astype(float)
        effects["delta_recall"] = current["Recall20LOC"] - reference["Recall20LOC"]
        effects["oriented_delta_effort"] = (
            reference["Effort20Recall"] - current["Effort20Recall"]
        )
        effects["delta_joint"] = (
            effects["delta_recall"] + effects["oriented_delta_effort"]
        )
        return effects

    def calibrate_fold(
        self, outer_target: str, effects: pd.DataFrame
    ) -> tuple[FoldCalibration, list[dict[str, Any]]]:
        sources = [project for project in self.projects if project != outer_target]
        source = effects.loc[sources].copy()
        records: list[dict[str, Any]] = []
        for quantile in self.quantile_grid:
            per_project_thresholds = [
                float(source.loc[project, "release_trust"].quantile(quantile))
                for project in sources
            ]
            threshold = float(np.median(per_project_thresholds))
            retain = source["release_trust"] >= threshold
            local = source[
                ["delta_recall", "oriented_delta_effort", "delta_joint"]
            ].copy()
            for column in local.columns:
                local[column] = np.where(retain, local[column], 0.0)
            project_effects = local.groupby(level=0).mean()
            feasible = bool(
                project_effects["delta_recall"].min() >= self.tolerance
                and project_effects["oriented_delta_effort"].min() >= self.tolerance
                and project_effects["delta_joint"].min() >= self.tolerance
            )
            records.append(
                {
                    "target": outer_target,
                    "quantile": quantile,
                    "threshold": threshold,
                    "retained_source_releases": int(retain.sum()),
                    "worst_source_joint_effect": float(
                        project_effects["delta_joint"].min()
                    ),
                    "source_macro_joint_effect": float(
                        project_effects["delta_joint"].mean()
                    ),
                    "feasible": feasible,
                }
            )
        feasible = [record for record in records if record["feasible"]]
        if not feasible:
            return (
                FoldCalibration(
                    target=outer_target,
                    quantile=None,
                    threshold=None,
                    selection="CONSERVATIVE_RECOVERY",
                    retained_source_releases=0,
                    worst_source_joint_effect=None,
                    source_macro_joint_effect=None,
                ),
                records,
            )
        winner = max(
            feasible,
            key=lambda row: (
                row["worst_source_joint_effect"],
                row["source_macro_joint_effect"],
                -row["retained_source_releases"],
                row["quantile"],
            ),
        )
        return (
            FoldCalibration(
                target=outer_target,
                quantile=float(winner["quantile"]),
                threshold=float(winner["threshold"]),
                selection="SOURCE_CALIBRATED_HIGH_TRUST_RETENTION",
                retained_source_releases=int(winner["retained_source_releases"]),
                worst_source_joint_effect=float(winner["worst_source_joint_effect"]),
                source_macro_joint_effect=float(winner["source_macro_joint_effect"]),
            ),
            records,
        )

    def apply(
        self,
        intervened: pd.DataFrame,
        reference: pd.DataFrame,
        routes: pd.DataFrame,
        core_variant: str,
    ) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
        current, reference, routes = self._prepare(
            intervened, reference, routes, core_variant
        )
        observed_projects = set(current.index.get_level_values("target"))
        if observed_projects != set(self.projects):
            raise ValueError(
                "controller projects must match the target projects in the inputs"
            )
        effects = self._effects(current, reference, routes)
        calibrations: dict[str, FoldCalibration] = {}
        grid_records: list[dict[str, Any]] = []
        for target in self.projects:
            calibration, records = self.calibrate_fold(target, effects)
            calibrations[target] = calibration
            grid_records.extend(records)

        result = current.copy()
        file_route = pd.Series("KFRANK_INTERVENED", index=current.index, dtype=object)
        line_route = pd.Series("KFRANK_INTERVENED", index=current.index, dtype=object)
        earned_back = pd.Series(False, index=current.index, dtype=bool)
        for target in self.projects:
            target_mask = result.index.get_level_values("target") == target
            outside_envelope = bool(routes.loc[target, "project_enabled"].iloc[0])
            if not outside_envelope:
                continue
            result.loc[target_mask, ["AUC", "BA", "MCC"]] = reference.loc[
                target_mask, ["AUC", "BA", "MCC"]
            ]
            result.loc[target_mask, ["Recall20LOC", "Effort20Recall"]] = (
                reference.loc[target_mask, ["Recall20LOC", "Effort20Recall"]]
            )
            file_route.loc[target_mask] = "CONSERVATIVE_RECOVERY"
            line_route.loc[target_mask] = "CONSERVATIVE_RECOVERY"
            threshold = calibrations[target].threshold
            if threshold is None:
                continue
            local_earnback = target_mask & (
                routes["release_trust"].to_numpy(float) >= threshold
            )
            result.loc[local_earnback, ["Recall20LOC", "Effort20Recall"]] = (
                current.loc[local_earnback, ["Recall20LOC", "Effort20Recall"]]
            )
            line_route.loc[local_earnback] = "HIGH_TRUST_EARNBACK"
            earned_back.loc[local_earnback] = True

        result["variant"] = "KFRank"
        result["file_route"] = file_route
        result["line_route"] = line_route
        result["earned_back"] = earned_back
        release_metrics = result.reset_index()

        project_rows: list[dict[str, Any]] = []
        for target in self.projects:
            final_mean = result.loc[target, list(METRICS)].mean()
            reference_mean = reference.loc[target, list(METRICS)].mean()
            core_mean = current.loc[target, list(METRICS)].mean()
            row: dict[str, Any] = {
                "target": target,
                "earned_back_releases": int(earned_back.loc[target].sum()),
            }
            for metric in METRICS:
                row[metric] = float(final_mean[metric])
                row[f"reference_{metric}"] = float(reference_mean[metric])
                row[f"core_{metric}"] = float(core_mean[metric])
                row[f"delta_reference_{metric}"] = float(
                    final_mean[metric] - reference_mean[metric]
                )
            row["oriented_delta_reference_Effort20Recall"] = float(
                reference_mean["Effort20Recall"] - final_mean["Effort20Recall"]
            )
            project_rows.append(row)
        project_metrics = pd.DataFrame(project_rows)
        summary = {
            "method": "KFRank",
            "directed_task_count": int(len(release_metrics)),
            "target_project_count": int(len(self.projects)),
            "project_macro": {
                metric: float(project_metrics[metric].mean()) for metric in METRICS
            },
            "fold_calibration": [
                calibrations[target].as_dict() for target in self.projects
            ],
            "source_calibration_grid": grid_records,
            "target_labels_used_for_routing": False,
        }
        return release_metrics, project_metrics, summary


def run_kfrank_from_files(
    intervened_path: Path,
    reference_path: Path,
    routes_path: Path,
    output_dir: Path,
    core_variant: str,
    projects: Sequence[str] | None = None,
    quantile_grid: Sequence[float] = (
        0.5,
        0.6,
        0.7,
        0.75,
        0.8,
        0.85,
        0.9,
        0.925,
        0.95,
        0.975,
    ),
    source_feasibility_tolerance: float = -0.001,
) -> Mapping[str, Path]:
    """Apply the final controller to user-supplied KFRank stage outputs."""

    intervened = pd.read_csv(intervened_path)
    reference = pd.read_csv(reference_path)
    routes = pd.read_csv(routes_path)
    if projects is None:
        projects = tuple(sorted(intervened["target"].astype(str).unique()))
    controller = KFRankController(
        projects=projects,
        quantile_grid=quantile_grid,
        source_feasibility_tolerance=source_feasibility_tolerance,
    )
    release, project, summary = controller.apply(
        intervened=intervened,
        reference=reference,
        routes=routes,
        core_variant=core_variant,
    )
    output_dir = Path(output_dir)
    release_path = output_dir / "release_metrics.csv"
    project_path = output_dir / "project_metrics.csv"
    summary_path = output_dir / "summary.json"
    _atomic_csv(release_path, release)
    _atomic_csv(project_path, project)
    _atomic_json(summary_path, summary)
    return {
        "release_metrics": release_path,
        "project_metrics": project_path,
        "summary": summary_path,
    }
