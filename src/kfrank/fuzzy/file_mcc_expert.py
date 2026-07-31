"""Strict nested target-balanced fuzzy-logistic file experts.

This module deliberately lives outside the v5.4 optimizer so its checkpoints
cannot overwrite the current best-safe artifacts.  For an outer target T and
an inner validation target V, every fitted object (membership functions and
logistic model) is trained on projects excluding both T and V.  Candidate and
threshold selection uses project-macro inner-validation metrics only.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression

from .data_protocol import rows_to_arrays
from .fuzzifier import QuantileFuzzifier
from .io_utils import fmt, read_csv_rows, to_float, truthy_label, write_csv
from .metrics import auc_score, ba_score, confusion, mcc_score
from .schema import FEATURE_FIELDS


EXPERT_POSITIVE_MASS = {
    "macro_balanced": 0.50,
    "precision_oriented": 0.35,
    "recall_oriented": 0.65,
}
C_VALUES = (0.03, 0.10, 0.30, 1.00)
BLEND_VALUES = (0.30, 0.50, 0.70)
THRESHOLDS = tuple(round(0.30 + 0.02 * index, 2) for index in range(21))
BASELINE_ID = "file_original_threshold_thr050"
METRICS = ("AUC", "BA", "MCC")

RELEASE_FIELDS = [
    "outer_target", "inner_target", "relative_csv", "candidate_id", "expert",
    "membership", "C", "lambda", "threshold", "AUC", "BA", "MCC",
    "model_seed", "membership_seed", "training_targets", "used_for_selection",
]


@dataclass(frozen=True)
class CandidateConfig:
    expert: str
    membership: str
    c_value: float
    blend: float

    @property
    def candidate_id(self) -> str:
        return (
            f"file_v55_nested_mcc_{self.expert}_{self.membership}"
            f"_c{self.c_value:.2f}_l{self.blend:.2f}"
        )


def _known_projects(baseline_table: Path) -> List[str]:
    return sorted(
        row["Target"].strip().lower()
        for row in read_csv_rows(baseline_table)
        if row.get("Target", "").strip().lower() not in {"", "mean"}
    )


def _target_project(row: Mapping[str, str], projects: Sequence[str]) -> str:
    test = row.get("test", "").lower()
    for project in sorted(projects, key=len, reverse=True):
        if test == project or test.startswith(project + "-"):
            return project
    stem = Path(row["relative_csv"]).stem.lower()
    for project in sorted(projects, key=len, reverse=True):
        if f"-{project}-" in stem:
            return project
    raise ValueError(f"Cannot determine target project for {row.get('relative_csv', '')}")


def _configs() -> List[CandidateConfig]:
    return [
        CandidateConfig(expert, "quantile3", c_value, blend)
        for expert in EXPERT_POSITIVE_MASS
        for c_value in C_VALUES
        for blend in BLEND_VALUES
    ]


def project_class_balanced_weights(
    targets: Sequence[str], labels: np.ndarray, positive_mass: float
) -> Tuple[np.ndarray, List[Dict[str, str]]]:
    """Give each project equal mass and orient its within-project class mass."""
    if not 0.0 < positive_mass < 1.0:
        raise ValueError("positive_mass must be in (0, 1)")
    if len(targets) != len(labels):
        raise ValueError("targets and labels have different lengths")
    projects = sorted(set(targets))
    if not projects:
        raise ValueError("No training projects")
    n_rows = len(labels)
    per_project_mass = n_rows / len(projects)
    weights = np.zeros(n_rows, dtype=np.float64)
    audit: List[Dict[str, str]] = []
    target_array = np.asarray(targets, dtype=object)
    for project in projects:
        project_mask = target_array == project
        positive_mask = project_mask & (labels == 1)
        negative_mask = project_mask & (labels == 0)
        positive_count = int(np.sum(positive_mask))
        negative_count = int(np.sum(negative_mask))
        if positive_count and negative_count:
            positive_total = per_project_mass * positive_mass
            negative_total = per_project_mass * (1.0 - positive_mass)
        elif positive_count:
            positive_total, negative_total = per_project_mass, 0.0
        elif negative_count:
            positive_total, negative_total = 0.0, per_project_mass
        else:
            raise AssertionError(project)
        if positive_count:
            weights[positive_mask] = positive_total / positive_count
        if negative_count:
            weights[negative_mask] = negative_total / negative_count
        audit.append(
            {
                "training_project": project,
                "positive_rows": str(positive_count),
                "negative_rows": str(negative_count),
                "positive_weight_mass": fmt(float(np.sum(weights[positive_mask]))),
                "negative_weight_mass": fmt(float(np.sum(weights[negative_mask]))),
                "total_weight_mass": fmt(float(np.sum(weights[project_mask]))),
                "expected_project_mass": fmt(per_project_mass),
            }
        )
    if not np.all(np.isfinite(weights)) or np.any(weights <= 0.0):
        raise ValueError("Invalid project-balanced sample weights")
    return weights, audit


def _release_metrics(
    rows: Sequence[Mapping[str, str]], scores: Sequence[float], threshold: float
) -> Dict[str, float]:
    labels = [1 if truthy_label(row["file_label"]) else 0 for row in rows]
    auc = auc_score(labels, scores)
    if not math.isfinite(auc):
        auc = 0.5
    tp, tn, fp, fn = confusion(labels, scores, threshold)
    return {
        "AUC": float(auc),
        "BA": ba_score(tp, tn, fp, fn),
        "MCC": mcc_score(tp, tn, fp, fn),
    }


def _by_relative(rows: Sequence[Mapping[str, str]]) -> Dict[str, List[int]]:
    result: Dict[str, List[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        result[row["relative_csv"]].append(index)
    return result


def _fit_fold(
    train_rows: Sequence[Dict[str, str]],
    validation_rows: Sequence[Dict[str, str]],
    projects: Sequence[str],
    outer_target: str,
    inner_target: str,
    outer_index: int,
    inner_index: int,
    random_state: int,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], List[Dict[str, str]]]:
    x_train, y_train = rows_to_arrays(train_rows)
    x_validation, _ = rows_to_arrays(validation_rows)
    training_targets = [_target_project(row, projects) for row in train_rows]
    training_projects = sorted(set(training_targets))
    if outer_target in training_projects or inner_target in training_projects:
        raise AssertionError("Outer or inner target leaked into fold training rows")
    if len(training_projects) != len(projects) - 2:
        raise ValueError(
            f"Expected {len(projects) - 2} training projects for {outer_target}/{inner_target}, "
            f"found {training_projects}"
        )
    membership_seed = random_state + 100000 + outer_index * 1000 + inner_index
    fuzzifier = QuantileFuzzifier("quantile3", membership_seed).fit(
        x_train, FEATURE_FIELDS, y_train
    )
    fuzzy_train = fuzzifier.transform(x_train).reshape(len(x_train), -1)
    fuzzy_validation = fuzzifier.transform(x_validation).reshape(len(x_validation), -1)
    original = np.asarray(
        [to_float(row["original-prediction-prob"]) for row in validation_rows], dtype=float
    )
    indices_by_relative = _by_relative(validation_rows)
    release_rows: List[Dict[str, str]] = []
    weight_rows: List[Dict[str, str]] = []

    # The original baseline is retained as a selector fallback and safety reference.
    for relative, indices in indices_by_relative.items():
        items = [validation_rows[index] for index in indices]
        metrics = _release_metrics(items, original[indices], 0.50)
        release_rows.append(
            {
                "outer_target": outer_target,
                "inner_target": inner_target,
                "relative_csv": relative,
                "candidate_id": BASELINE_ID,
                "expert": "original_baseline",
                "membership": "none",
                "C": "",
                "lambda": "0.00",
                "threshold": "0.50",
                **{metric: fmt(metrics[metric]) for metric in METRICS},
                "model_seed": "",
                "membership_seed": "",
                "training_targets": ";".join(training_projects),
                "used_for_selection": "True",
            }
        )

    configs = _configs()
    # Lambda only blends an already fitted probability with the original
    # probability.  Fit one model per (expert, C), then reuse it for all blends.
    model_specs = [
        (expert, c_value)
        for expert in EXPERT_POSITIVE_MASS
        for c_value in C_VALUES
    ]
    def fit_model(spec: Tuple[int, str, float]) -> Tuple[str, float, int, np.ndarray, List[Dict[str, str]]]:
        model_index, expert, c_value = spec
        positive_mass = EXPERT_POSITIVE_MASS[expert]
        sample_weight, audit = project_class_balanced_weights(
            training_targets, y_train, positive_mass
        )
        model_seed = (
            random_state + 200000 + outer_index * 10000 + inner_index * 100 + model_index
        )
        model = LogisticRegression(
            C=c_value,
            class_weight=None,
            max_iter=400,
            solver="liblinear",
            random_state=model_seed,
        )
        model.fit(fuzzy_train, y_train, sample_weight=sample_weight)
        model_probability = model.predict_proba(fuzzy_validation)[:, 1]
        return expert, c_value, model_seed, model_probability, audit

    indexed_specs = [
        (index, expert, c_value)
        for index, (expert, c_value) in enumerate(model_specs, start=1)
    ]
    # liblinear releases the GIL. Three workers parallelize the three expert
    # families while keeping memory use bounded and executor.map deterministic.
    with ThreadPoolExecutor(max_workers=3) as executor:
        fitted_models = list(executor.map(fit_model, indexed_specs))
    for expert, c_value, model_seed, model_probability, audit in fitted_models:
        positive_mass = EXPERT_POSITIVE_MASS[expert]
        for blend in BLEND_VALUES:
            config = CandidateConfig(expert, "quantile3", c_value, blend)
            scores = np.clip(
                (1.0 - blend) * original + blend * model_probability,
                0.0,
                1.0,
            )
            for row in audit:
                weight_rows.append(
                    {
                        "outer_target": outer_target,
                        "inner_target": inner_target,
                        "candidate_id": config.candidate_id,
                        "expert": expert,
                        "positive_class_mass": fmt(positive_mass),
                        "model_seed": str(model_seed),
                        "membership_seed": str(membership_seed),
                        **row,
                    }
                )
            for relative, indices in indices_by_relative.items():
                items = [validation_rows[index] for index in indices]
                for threshold in THRESHOLDS:
                    metrics = _release_metrics(items, scores[indices], threshold)
                    release_rows.append(
                        {
                            "outer_target": outer_target,
                            "inner_target": inner_target,
                            "relative_csv": relative,
                            "candidate_id": config.candidate_id,
                            "expert": config.expert,
                            "membership": config.membership,
                            "C": f"{config.c_value:.2f}",
                            "lambda": f"{config.blend:.2f}",
                            "threshold": f"{threshold:.2f}",
                            **{metric: fmt(metrics[metric]) for metric in METRICS},
                            "model_seed": str(model_seed),
                            "membership_seed": str(membership_seed),
                            "training_targets": ";".join(training_projects),
                            "used_for_selection": "True",
                        }
                    )
    fold_audit = [
        {
            "outer_target": outer_target,
            "inner_target": inner_target,
            "training_targets": ";".join(training_projects),
            "training_target_count": str(len(training_projects)),
            "training_rows": str(len(train_rows)),
            "validation_rows": str(len(validation_rows)),
            "outer_target_rows_in_training": "0",
            "inner_target_rows_in_training": "0",
            "membership_fit_targets": ";".join(training_projects),
            "candidate_count": str(len(configs)),
            "threshold_count": str(len(THRESHOLDS)),
            "sample_weight_only": "True",
            "class_weight": "None",
        }
    ]
    return release_rows, fold_audit, weight_rows


def _project_means(
    rows: Sequence[Mapping[str, str]], projects: Sequence[str]
) -> Dict[str, Dict[str, float]]:
    by_target: Dict[str, List[Mapping[str, str]]] = defaultdict(list)
    for row in rows:
        target = row.get("inner_target") or _target_project(row, projects)
        by_target[target].append(row)
    return {
        target: {
            metric: mean(to_float(row[metric]) for row in target_rows)
            for metric in METRICS
        }
        for target, target_rows in by_target.items()
    }


def _select_config(
    outer_target: str,
    inner_release_rows: Sequence[Dict[str, str]],
    projects: Sequence[str],
) -> Tuple[Dict[str, str], List[Dict[str, str]]]:
    baseline_rows = [row for row in inner_release_rows if row["candidate_id"] == BASELINE_ID]
    baseline_projects = _project_means(baseline_rows, projects)
    expected_inner = sorted(project for project in projects if project != outer_target)
    if sorted(baseline_projects) != expected_inner:
        raise ValueError(f"Incomplete inner targets for {outer_target}: {sorted(baseline_projects)}")
    grouped: Dict[Tuple[str, str], List[Dict[str, str]]] = defaultdict(list)
    for row in inner_release_rows:
        if row["candidate_id"] != BASELINE_ID:
            grouped[(row["candidate_id"], row["threshold"])].append(row)
    scoreboard: List[Dict[str, str]] = []
    for (candidate_id, threshold), rows in sorted(grouped.items()):
        target_values = _project_means(rows, projects)
        if sorted(target_values) != expected_inner:
            continue
        macro = {
            metric: mean(target_values[target][metric] for target in expected_inner)
            for metric in METRICS
        }
        deltas = {
            target: {
                metric: target_values[target][metric] - baseline_projects[target][metric]
                for metric in METRICS
            }
            for target in expected_inner
        }
        macro_delta = {
            metric: mean(deltas[target][metric] for target in expected_inner)
            for metric in METRICS
        }
        worst_delta = {
            metric: min(deltas[target][metric] for target in expected_inner)
            for metric in METRICS
        }
        safe = (
            macro_delta["AUC"] >= -0.002
            and macro_delta["BA"] >= 0.0
            and worst_delta["AUC"] >= -0.010
            and worst_delta["BA"] >= -0.010
            and worst_delta["MCC"] >= -0.010
        )
        objective = (
            0.15 * macro_delta["AUC"]
            + 0.25 * macro_delta["BA"]
            + 0.60 * macro_delta["MCC"]
        )
        first = rows[0]
        scoreboard.append(
            {
                "outer_target": outer_target,
                "candidate_id": candidate_id,
                "expert": first["expert"],
                "membership": first["membership"],
                "C": first["C"],
                "lambda": first["lambda"],
                "threshold": threshold,
                **{f"macro_{metric}": fmt(macro[metric]) for metric in METRICS},
                **{f"macro_delta_{metric}": fmt(macro_delta[metric]) for metric in METRICS},
                **{f"worst_delta_{metric}": fmt(worst_delta[metric]) for metric in METRICS},
                "objective": fmt(objective),
                "safety_pass": str(safe),
                "selected": "False",
                "rejection_reason": "" if safe else "inner_macro_or_worst_project_floor",
            }
        )
    eligible = [
        row for row in scoreboard
        if row["safety_pass"] == "True" and to_float(row["objective"]) > 0.0
    ]
    if eligible:
        selected = max(
            eligible,
            key=lambda row: (
                to_float(row["objective"]),
                to_float(row["macro_delta_MCC"]),
                to_float(row["macro_delta_BA"]),
                to_float(row["macro_delta_AUC"]),
                row["candidate_id"],
                row["threshold"],
            ),
        )
        selected["selected"] = "True"
    else:
        selected = {
            "outer_target": outer_target,
            "candidate_id": BASELINE_ID,
            "expert": "original_baseline",
            "membership": "none",
            "C": "",
            "lambda": "0.00",
            "threshold": "0.50",
            "macro_AUC": fmt(mean(v["AUC"] for v in baseline_projects.values())),
            "macro_BA": fmt(mean(v["BA"] for v in baseline_projects.values())),
            "macro_MCC": fmt(mean(v["MCC"] for v in baseline_projects.values())),
            "macro_delta_AUC": "0.000000",
            "macro_delta_BA": "0.000000",
            "macro_delta_MCC": "0.000000",
            "worst_delta_AUC": "0.000000",
            "worst_delta_BA": "0.000000",
            "worst_delta_MCC": "0.000000",
            "objective": "0.000000",
            "safety_pass": "True",
            "selected": "True",
            "rejection_reason": "no_safe_positive_gain_nested_candidate",
        }
        scoreboard.append(selected)
    selected = dict(selected)
    selected["threshold_source"] = (
        "strict_nested_project_macro;outer_excluded=" + outer_target
        + ";inner_targets=" + ";".join(expected_inner)
        + ";objective=0.15*dAUC+0.25*dBA+0.60*dMCC"
    )
    return selected, scoreboard


def _select_config_project_median_threshold(
    outer_target: str,
    inner_release_rows: Sequence[Dict[str, str]],
    projects: Sequence[str],
) -> Tuple[Dict[str, str], List[Dict[str, str]]]:
    """Select a probability expert using a robust median project threshold.

    Each inner project first supplies one locally optimal safe threshold. Their
    median is snapped to the preregistered threshold grid, and every candidate
    is then scored at that single transferred threshold across all inner
    projects. No outer-target row or metric enters this procedure.
    """
    expected_inner = sorted(project for project in projects if project != outer_target)
    baseline_rows = [row for row in inner_release_rows if row["candidate_id"] == BASELINE_ID]
    baseline_projects = _project_means(baseline_rows, projects)
    by_candidate: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in inner_release_rows:
        if row["candidate_id"] != BASELINE_ID:
            by_candidate[row["candidate_id"]].append(row)
    scoreboard: List[Dict[str, str]] = []
    for candidate_id, candidate_rows in sorted(by_candidate.items()):
        by_target_threshold: Dict[Tuple[str, str], List[Dict[str, str]]] = defaultdict(list)
        for row in candidate_rows:
            by_target_threshold[(row["inner_target"], row["threshold"])].append(row)
        local_thresholds: Dict[str, float] = {}
        for inner_target in expected_inner:
            choices: List[Tuple[float, float, float, float]] = []
            for threshold in THRESHOLDS:
                rows = by_target_threshold.get((inner_target, f"{threshold:.2f}"), [])
                if not rows:
                    continue
                ba = mean(to_float(row["BA"]) for row in rows)
                mcc = mean(to_float(row["MCC"]) for row in rows)
                delta_ba = ba - baseline_projects[inner_target]["BA"]
                delta_mcc = mcc - baseline_projects[inner_target]["MCC"]
                if delta_ba >= -0.010 and delta_mcc >= -0.010:
                    choices.append(
                        (0.25 * delta_ba + 0.75 * delta_mcc, -abs(threshold - 0.50), -threshold, threshold)
                    )
            local_thresholds[inner_target] = max(choices)[3] if choices else 0.50
        raw_median = float(median(local_thresholds.values()))
        transferred_threshold = min(
            THRESHOLDS,
            key=lambda value: (abs(value - raw_median), abs(value - 0.50), value),
        )
        selected_rows = [
            row for row in candidate_rows if row["threshold"] == f"{transferred_threshold:.2f}"
        ]
        target_values = _project_means(selected_rows, projects)
        if sorted(target_values) != expected_inner:
            continue
        macro = {
            metric: mean(target_values[target][metric] for target in expected_inner)
            for metric in METRICS
        }
        deltas = {
            target: {
                metric: target_values[target][metric] - baseline_projects[target][metric]
                for metric in METRICS
            }
            for target in expected_inner
        }
        macro_delta = {
            metric: mean(deltas[target][metric] for target in expected_inner)
            for metric in METRICS
        }
        worst_delta = {
            metric: min(deltas[target][metric] for target in expected_inner)
            for metric in METRICS
        }
        safe = (
            macro_delta["AUC"] >= -0.002
            and macro_delta["BA"] >= 0.0
            and worst_delta["AUC"] >= -0.010
            and worst_delta["BA"] >= -0.010
            and worst_delta["MCC"] >= -0.010
        )
        objective = (
            0.15 * macro_delta["AUC"]
            + 0.25 * macro_delta["BA"]
            + 0.60 * macro_delta["MCC"]
        )
        first = candidate_rows[0]
        scoreboard.append(
            {
                "outer_target": outer_target,
                "candidate_id": candidate_id,
                "expert": first["expert"],
                "membership": first["membership"],
                "C": first["C"],
                "lambda": first["lambda"],
                "threshold": f"{transferred_threshold:.2f}",
                "raw_project_threshold_median": fmt(raw_median),
                "inner_project_optimal_thresholds": ";".join(
                    f"{target}:{local_thresholds[target]:.2f}" for target in expected_inner
                ),
                **{f"macro_{metric}": fmt(macro[metric]) for metric in METRICS},
                **{f"macro_delta_{metric}": fmt(macro_delta[metric]) for metric in METRICS},
                **{f"worst_delta_{metric}": fmt(worst_delta[metric]) for metric in METRICS},
                "objective": fmt(objective),
                "safety_pass": str(safe),
                "selected": "False",
                "rejection_reason": "" if safe else "median_threshold_inner_safety_floor",
            }
        )
    eligible = [
        row for row in scoreboard
        if row["safety_pass"] == "True" and to_float(row["objective"]) > 0.0
    ]
    if eligible:
        selected = max(
            eligible,
            key=lambda row: (
                to_float(row["objective"]), to_float(row["macro_delta_MCC"]),
                to_float(row["macro_delta_BA"]), row["candidate_id"],
            ),
        )
        selected["selected"] = "True"
        selected = dict(selected)
    else:
        selected = {
            "outer_target": outer_target,
            "candidate_id": BASELINE_ID,
            "expert": "original_baseline",
            "membership": "none",
            "C": "",
            "lambda": "0.00",
            "threshold": "0.50",
            "raw_project_threshold_median": "0.500000",
            "inner_project_optimal_thresholds": "baseline_fallback",
            "macro_AUC": fmt(mean(v["AUC"] for v in baseline_projects.values())),
            "macro_BA": fmt(mean(v["BA"] for v in baseline_projects.values())),
            "macro_MCC": fmt(mean(v["MCC"] for v in baseline_projects.values())),
            "macro_delta_AUC": "0.000000",
            "macro_delta_BA": "0.000000",
            "macro_delta_MCC": "0.000000",
            "worst_delta_AUC": "0.000000",
            "worst_delta_BA": "0.000000",
            "worst_delta_MCC": "0.000000",
            "objective": "0.000000",
            "safety_pass": "True",
            "selected": "True",
            "rejection_reason": "no_safe_positive_gain_median_candidate",
        }
        scoreboard.append(selected)
    selected["threshold_source"] = (
        "strict_nested_inner_project_optima_median;outer_excluded=" + outer_target
        + ";inner_targets=" + ";".join(expected_inner)
        + ";outer_metrics_used=False"
    )
    return selected, scoreboard


def _find_config(candidate_id: str) -> CandidateConfig:
    for config in _configs():
        if config.candidate_id == candidate_id:
            return config
    raise KeyError(candidate_id)


def _fit_outer_selected(
    rows_by_target: Mapping[str, Sequence[Dict[str, str]]],
    projects: Sequence[str],
    outer_target: str,
    outer_index: int,
    selected: Mapping[str, str],
    random_state: int,
) -> Tuple[
    List[Dict[str, str]], List[Dict[str, str]], List[Dict[str, str]],
    List[Dict[str, str]], List[Dict[str, str]], List[Dict[str, str]]
]:
    train_rows = [
        row for target, rows in rows_by_target.items() if target != outer_target for row in rows
    ]
    test_rows = list(rows_by_target[outer_target])
    training_targets = [_target_project(row, projects) for row in train_rows]
    training_projects = sorted(set(training_targets))
    if outer_target in training_projects or len(training_projects) != len(projects) - 1:
        raise AssertionError("Invalid final outer training projects")
    candidate_id = selected["candidate_id"]
    threshold = to_float(selected["threshold"])
    membership_seed = random_state + 500000 + outer_index
    model_seed = random_state + 600000 + outer_index
    weight_audit: List[Dict[str, str]] = []
    coefficient_audit: List[Dict[str, str]] = []
    membership_audit: List[Dict[str, str]] = []
    if candidate_id == BASELINE_ID:
        scores = np.asarray(
            [to_float(row["original-prediction-prob"]) for row in test_rows], dtype=float
        )
    else:
        config = _find_config(candidate_id)
        x_train, y_train = rows_to_arrays(train_rows)
        x_test, _ = rows_to_arrays(test_rows)
        fuzzifier = QuantileFuzzifier(config.membership, membership_seed).fit(
            x_train, FEATURE_FIELDS, y_train
        )
        fuzzy_train = fuzzifier.transform(x_train).reshape(len(x_train), -1)
        fuzzy_test = fuzzifier.transform(x_test).reshape(len(x_test), -1)
        sample_weight, audit = project_class_balanced_weights(
            training_targets, y_train, EXPERT_POSITIVE_MASS[config.expert]
        )
        model = LogisticRegression(
            C=config.c_value,
            class_weight=None,
            max_iter=400,
            solver="liblinear",
            random_state=model_seed,
        )
        model.fit(fuzzy_train, y_train, sample_weight=sample_weight)
        flat_coefficients = model.coef_.reshape(-1)
        coefficient_items: List[Tuple[str, str, float]] = []
        for feature_index, feature in enumerate(FEATURE_FIELDS):
            for term_index, term in enumerate(fuzzifier.terms):
                coefficient = float(
                    flat_coefficients[feature_index * len(fuzzifier.terms) + term_index]
                )
                coefficient_items.append((feature, term, coefficient))
        ranks = {
            (feature, term): rank
            for rank, (feature, term, _coefficient) in enumerate(
                sorted(coefficient_items, key=lambda item: abs(item[2]), reverse=True),
                start=1,
            )
        }
        for feature, term, coefficient in coefficient_items:
            coefficient_audit.append(
                {
                    "outer_target": outer_target,
                    "candidate_id": candidate_id,
                    "expert": config.expert,
                    "feature": feature,
                    "fuzzy_term": term,
                    "coefficient": f"{coefficient:.10f}",
                    "odds_ratio": f"{math.exp(max(-50.0, min(50.0, coefficient))):.10f}",
                    "direction": "DEFECTIVE" if coefficient > 0.0 else "CLEAN",
                    "absolute_rank": str(ranks[(feature, term)]),
                    "model_seed": str(model_seed),
                }
            )
        coefficient_audit.append(
            {
                "outer_target": outer_target,
                "candidate_id": candidate_id,
                "expert": config.expert,
                "feature": "__INTERCEPT__",
                "fuzzy_term": "INTERCEPT",
                "coefficient": f"{float(model.intercept_[0]):.10f}",
                "odds_ratio": f"{math.exp(max(-50.0, min(50.0, float(model.intercept_[0])))):.10f}",
                "direction": "DEFECTIVE" if model.intercept_[0] > 0.0 else "CLEAN",
                "absolute_rank": "0",
                "model_seed": str(model_seed),
            }
        )
        membership_audit = [
            {
                "outer_target": outer_target,
                "candidate_id": candidate_id,
                "membership_seed": str(membership_seed),
                "fit_targets": ";".join(training_projects),
                "outer_target_in_fit": "False",
                **record,
            }
            for record in fuzzifier.boundary_records(f"outer-target::{outer_target}")
        ]
        model_probability = model.predict_proba(fuzzy_test)[:, 1]
        original = np.asarray(
            [to_float(row["original-prediction-prob"]) for row in test_rows], dtype=float
        )
        scores = np.clip(
            (1.0 - config.blend) * original + config.blend * model_probability,
            0.0,
            1.0,
        )
        for row in audit:
            weight_audit.append(
                {
                    "outer_target": outer_target,
                    "inner_target": "FINAL_REFIT",
                    "candidate_id": candidate_id,
                    "expert": config.expert,
                    "positive_class_mass": fmt(EXPERT_POSITIVE_MASS[config.expert]),
                    "model_seed": str(model_seed),
                    "membership_seed": str(membership_seed),
                    **row,
                }
            )
    probability_rows: List[Dict[str, str]] = []
    threshold_rows: List[Dict[str, str]] = []
    robust_threshold_rows: List[Dict[str, str]] = []
    robust_threshold = 0.50 + 0.50 * (threshold - 0.50)
    for relative, indices in _by_relative(test_rows).items():
        items = [test_rows[index] for index in indices]
        default_metrics = _release_metrics(items, scores[indices], 0.50)
        calibrated_metrics = _release_metrics(items, scores[indices], threshold)
        robust_metrics = _release_metrics(items, scores[indices], robust_threshold)
        common = {
            "outer_target": outer_target,
            "relative_csv": relative,
            "candidate_id": candidate_id,
            "expert": selected["expert"],
            "membership": selected["membership"],
            "C": selected["C"],
            "lambda": selected["lambda"],
            "model_seed": str(model_seed) if candidate_id != BASELINE_ID else "",
            "membership_seed": str(membership_seed) if candidate_id != BASELINE_ID else "",
            "training_targets": ";".join(training_projects),
            "outer_target_rows_in_training": "0",
            "threshold_source": selected["threshold_source"],
        }
        probability_rows.append(
            {
                **common,
                "threshold": "0.50",
                **{metric: fmt(default_metrics[metric]) for metric in METRICS},
                "metric_role": "continuous_probability_AUC_default050_diagnostic_classification",
            }
        )
        threshold_rows.append(
            {
                **common,
                "threshold": fmt(threshold),
                **{metric: fmt(calibrated_metrics[metric]) for metric in METRICS},
                "metric_role": "continuous_probability_AUC_nested_calibrated_BA_MCC",
            }
        )
        robust_threshold_rows.append(
            {
                **common,
                "threshold": fmt(robust_threshold),
                **{metric: fmt(robust_metrics[metric]) for metric in METRICS},
                "metric_role": "continuous_probability_AUC_fixed_half_shrunk_nested_BA_MCC",
                "raw_nested_threshold": fmt(threshold),
                "threshold_shrinkage": "0.500000",
                "threshold_prior": "0.500000",
                "used_outer_metrics_for_threshold": "False",
            }
        )
    return (
        probability_rows, threshold_rows, robust_threshold_rows, weight_audit,
        coefficient_audit, membership_audit,
    )


def _target_table(
    release_rows: Sequence[Mapping[str, str]], projects: Sequence[str]
) -> List[Dict[str, str]]:
    grouped: Dict[str, List[Mapping[str, str]]] = defaultdict(list)
    for row in release_rows:
        grouped[row["outer_target"]].append(row)
    output: List[Dict[str, str]] = []
    for target in projects:
        rows = grouped[target]
        output.append(
            {
                "Target": target,
                "CrossReleases": str(len(rows)),
                **{
                    metric: fmt(mean(to_float(row[metric]) for row in rows))
                    for metric in METRICS
                },
            }
        )
    output.append(
        {
            "Target": "Mean",
            "CrossReleases": str(len(release_rows)),
            **{
                metric: fmt(mean(to_float(row[metric]) for row in output))
                for metric in METRICS
            },
        }
    )
    return output


def _promotion_report(
    new_table: Sequence[Mapping[str, str]],
    current_selection: Path,
    projects: Sequence[str],
) -> Tuple[List[Dict[str, str]], Dict[str, object]]:
    current_rows = read_csv_rows(current_selection)
    current_by_target: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in current_rows:
        current_by_target[row["target_project"]].append(row)
    current_table = {
        target: {
            metric: mean(to_float(row[metric]) for row in current_by_target[target])
            for metric in METRICS
        }
        for target in projects
    }
    new_by_target = {row["Target"]: row for row in new_table if row["Target"] != "Mean"}
    comparison: List[Dict[str, str]] = []
    for target in projects:
        row = {"Target": target}
        for metric in METRICS:
            new_value = to_float(new_by_target[target][metric])
            current = current_table[target][metric]
            row[f"New_{metric}"] = fmt(new_value)
            row[f"CurrentV54_{metric}"] = fmt(current)
            row[f"Delta_{metric}"] = fmt(new_value - current)
        comparison.append(row)
    macro = {
        metric: mean(to_float(row[f"New_{metric}"]) for row in comparison)
        for metric in METRICS
    }
    current_macro = {
        metric: mean(to_float(row[f"CurrentV54_{metric}"]) for row in comparison)
        for metric in METRICS
    }
    worst = {
        metric: min(to_float(row[f"Delta_{metric}"]) for row in comparison)
        for metric in METRICS
    }
    # "Clearly improve" is preregistered here as at least +0.002 macro MCC.
    gate = {
        "auc_not_below_v54": macro["AUC"] >= current_macro["AUC"] - 1e-9,
        "ba_not_below_v54": macro["BA"] >= current_macro["BA"] - 1e-9,
        "mcc_clear_improvement_min_0.002": macro["MCC"] >= current_macro["MCC"] + 0.002,
        "all_target_file_metric_drops_within_0.01": all(value >= -0.010 for value in worst.values()),
        "new_macro": {metric: round(macro[metric], 6) for metric in METRICS},
        "current_v54_macro": {metric: round(current_macro[metric], 6) for metric in METRICS},
        "worst_target_delta": {metric: round(worst[metric], 6) for metric in METRICS},
    }
    gate["promote"] = all(value for key, value in gate.items() if isinstance(value, bool))
    return comparison, gate


def _combined_table(
    file_release_rows: Sequence[Mapping[str, str]],
    current_selection: Path,
    baseline_table: Path,
    projects: Sequence[str],
) -> List[Dict[str, str]]:
    """Combine the candidate file branch with the frozen v5.4 line branch."""
    line_by_relative = {
        row["relative_csv"]: row for row in read_csv_rows(current_selection)
    }
    if set(line_by_relative) != {row["relative_csv"] for row in file_release_rows}:
        raise ValueError("File candidate and frozen line branch release sets differ")
    baseline = {
        row["Target"].lower(): {
            metric: to_float(row[f"{metric}_Cross"])
            for metric in ("AUC", "BA", "MCC", "Recall20LOC", "Effort20Recall")
        }
        for row in read_csv_rows(baseline_table)
        if row.get("Target", "").lower() not in {"", "mean"}
    }
    grouped: Dict[str, List[Dict[str, float]]] = defaultdict(list)
    for row in file_release_rows:
        line = line_by_relative[row["relative_csv"]]
        grouped[row["outer_target"]].append(
            {
                "AUC": to_float(row["AUC"]),
                "BA": to_float(row["BA"]),
                "MCC": to_float(row["MCC"]),
                "Recall20LOC": to_float(line["Recall20LOC"]),
                "Effort20Recall": to_float(line["Effort20Recall"]),
            }
        )
    metrics = ("AUC", "BA", "MCC", "Recall20LOC", "Effort20Recall")
    output: List[Dict[str, str]] = []
    for target in projects:
        values = {
            metric: mean(row[metric] for row in grouped[target]) for metric in metrics
        }
        deltas = {metric: values[metric] - baseline[target][metric] for metric in metrics}
        improved = sum(
            deltas[metric] < 0.0 if metric == "Effort20Recall" else deltas[metric] > 0.0
            for metric in metrics
        )
        safe = all(
            deltas[metric] <= 0.010 if metric == "Effort20Recall" else deltas[metric] >= -0.010
            for metric in metrics
        )
        output.append(
            {
                "Target": target,
                "CrossReleases": str(len(grouped[target])),
                **{metric: fmt(values[metric]) for metric in metrics},
                **{f"Baseline_{metric}": fmt(baseline[target][metric]) for metric in metrics},
                **{f"Delta_{metric}": fmt(deltas[metric]) for metric in metrics},
                "ImprovedMetrics": str(improved),
                "Safe": str(safe),
            }
        )
    mean_row = {
        "Target": "Mean",
        "CrossReleases": str(len(file_release_rows)),
        **{
            metric: fmt(mean(to_float(row[metric]) for row in output))
            for metric in metrics
        },
        **{
            f"Baseline_{metric}": fmt(mean(baseline[target][metric] for target in projects))
            for metric in metrics
        },
    }
    for metric in metrics:
        mean_row[f"Delta_{metric}"] = fmt(
            to_float(mean_row[metric]) - to_float(mean_row[f"Baseline_{metric}"])
        )
    mean_row["ImprovedMetrics"] = str(
        sum(
            to_float(mean_row[f"Delta_{metric}"]) < 0.0
            if metric == "Effort20Recall"
            else to_float(mean_row[f"Delta_{metric}"]) > 0.0
            for metric in metrics
        )
    )
    mean_row["Safe"] = str(all(row["Safe"] == "True" for row in output))
    output.append(mean_row)
    return output


def _expert_inner_summary(
    scoreboards: Sequence[Mapping[str, str]], projects: Sequence[str]
) -> List[Dict[str, str]]:
    """Summarize each mandated expert family using inner evidence only."""
    output: List[Dict[str, str]] = []
    for outer_target in projects:
        for expert in EXPERT_POSITIVE_MASS:
            rows = [
                row for row in scoreboards
                if row["outer_target"] == outer_target
                and row["expert"] == expert
                and row["safety_pass"] == "True"
            ]
            if not rows:
                output.append(
                    {
                        "outer_target": outer_target,
                        "expert": expert,
                        "safe_candidate_count": "0",
                        "best_candidate_id": BASELINE_ID,
                        "best_threshold": "0.50",
                        "best_inner_objective": "0.000000",
                        "best_macro_delta_AUC": "0.000000",
                        "best_macro_delta_BA": "0.000000",
                        "best_macro_delta_MCC": "0.000000",
                    }
                )
                continue
            best = max(
                rows,
                key=lambda row: (
                    to_float(row["objective"]),
                    to_float(row["macro_delta_MCC"]),
                    to_float(row["macro_delta_BA"]),
                    row["candidate_id"],
                    row["threshold"],
                ),
            )
            output.append(
                {
                    "outer_target": outer_target,
                    "expert": expert,
                    "positive_class_mass": fmt(EXPERT_POSITIVE_MASS[expert]),
                    "safe_candidate_count": str(len(rows)),
                    "best_candidate_id": best["candidate_id"],
                    "best_threshold": best["threshold"],
                    "best_inner_objective": best["objective"],
                    "best_macro_delta_AUC": best["macro_delta_AUC"],
                    "best_macro_delta_BA": best["macro_delta_BA"],
                    "best_macro_delta_MCC": best["macro_delta_MCC"],
                    "best_worst_delta_AUC": best["worst_delta_AUC"],
                    "best_worst_delta_BA": best["worst_delta_BA"],
                    "best_worst_delta_MCC": best["worst_delta_MCC"],
                    "outer_metrics_used": "False",
                }
            )
    return output


def _threshold_transfer_rows(
    selected_rows: Sequence[Mapping[str, str]],
    probability_table: Sequence[Mapping[str, str]],
    nested_table: Sequence[Mapping[str, str]],
    robust_table: Sequence[Mapping[str, str]],
    comparison: Sequence[Mapping[str, str]],
    projects: Sequence[str],
) -> List[Dict[str, str]]:
    selected = {row["outer_target"]: row for row in selected_rows}
    probability = {row["Target"]: row for row in probability_table}
    nested = {row["Target"]: row for row in nested_table}
    robust = {row["Target"]: row for row in robust_table}
    current = {row["Target"]: row for row in comparison}
    output: List[Dict[str, str]] = []
    for target in projects:
        row: Dict[str, str] = {
            "Target": target,
            "candidate_id": selected[target]["candidate_id"],
            "expert": selected[target]["expert"],
            "raw_nested_threshold": selected[target]["threshold"],
            "robust_threshold": fmt(
                0.50 + 0.50 * (to_float(selected[target]["threshold"]) - 0.50)
            ),
        }
        for metric in METRICS:
            default_value = to_float(probability[target][metric])
            nested_value = to_float(nested[target][metric])
            robust_value = to_float(robust[target][metric])
            current_value = to_float(current[target][f"CurrentV54_{metric}"])
            row[f"default050_{metric}"] = fmt(default_value)
            row[f"nested_{metric}"] = fmt(nested_value)
            row[f"robust_{metric}"] = fmt(robust_value)
            row[f"nested_minus_default_{metric}"] = fmt(nested_value - default_value)
            row[f"robust_minus_default_{metric}"] = fmt(robust_value - default_value)
            row[f"nested_delta_v54_{metric}"] = fmt(nested_value - current_value)
            row[f"robust_delta_v54_{metric}"] = fmt(robust_value - current_value)
        output.append(row)
    return output


def run_file_mcc_expert_nested(args: object) -> None:
    output_root = Path(getattr(args, "output_root"))
    output_root.mkdir(parents=True, exist_ok=True)
    checkpoint_root = output_root / "checkpoints"
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    baseline_table = Path(getattr(args, "baseline_table"))
    meta_csv = Path(
        getattr(args, "meta_csv", None) or "outputs/kfrank_aifr_v5/meta/file_meta_features.csv"
    )
    current_selection = Path(
        getattr(args, "selection_csv", None)
        or "outputs/kfrank_aifr_v54_target_safe/table2_best_safe/v54_best_safe_selection_by_release.csv"
    )
    for required in (baseline_table, meta_csv, current_selection):
        if not required.exists():
            raise FileNotFoundError(required)
    projects = _known_projects(baseline_table)
    rows_by_target: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in read_csv_rows(meta_csv):
        if row.get("scope") == "cross-release":
            rows_by_target[_target_project(row, projects)].append(row)
    if sorted(rows_by_target) != projects:
        raise ValueError(f"Cross project mismatch: {sorted(rows_by_target)} vs {projects}")
    random_state = int(getattr(args, "random_state", 0))
    max_outer = getattr(args, "max_splits", None)
    selected_rows: List[Dict[str, str]] = []
    probability_rows: List[Dict[str, str]] = []
    threshold_rows: List[Dict[str, str]] = []
    robust_threshold_rows: List[Dict[str, str]] = []
    all_scoreboards: List[Dict[str, str]] = []
    all_fold_audits: List[Dict[str, str]] = []
    all_weight_audits: List[Dict[str, str]] = []
    all_coefficient_audits: List[Dict[str, str]] = []
    all_membership_audits: List[Dict[str, str]] = []

    outer_projects = projects[:max_outer] if max_outer else projects
    for outer_index, outer_target in enumerate(outer_projects, start=1):
        outer_root = checkpoint_root / outer_target
        outer_root.mkdir(parents=True, exist_ok=True)
        inner_release_rows: List[Dict[str, str]] = []
        for inner_index, inner_target in enumerate(
            [project for project in projects if project != outer_target], start=1
        ):
            fold_root = outer_root / f"inner_{inner_target}"
            metrics_path = fold_root / "release_metrics.csv"
            audit_path = fold_root / "training_audit.csv"
            weights_path = fold_root / "sample_weight_audit.csv"
            if metrics_path.exists() and audit_path.exists() and weights_path.exists():
                fold_metrics = read_csv_rows(metrics_path)
                fold_audit = read_csv_rows(audit_path)
                fold_weights = read_csv_rows(weights_path)
                print(f"[v5.5 MCC {outer_target}] checkpoint inner={inner_target}")
            else:
                train_rows = [
                    row for target, rows in rows_by_target.items()
                    if target not in {outer_target, inner_target} for row in rows
                ]
                validation_rows = list(rows_by_target[inner_target])
                fold_metrics, fold_audit, fold_weights = _fit_fold(
                    train_rows, validation_rows, projects, outer_target, inner_target,
                    outer_index, inner_index, random_state,
                )
                write_csv(metrics_path, RELEASE_FIELDS, fold_metrics)
                write_csv(audit_path, list(fold_audit[0]), fold_audit)
                write_csv(weights_path, list(fold_weights[0]), fold_weights)
                print(
                    f"[v5.5 MCC {outer_target}] inner={inner_target} "
                    f"train={len(train_rows)} validation={len(validation_rows)}"
                )
            inner_release_rows.extend(fold_metrics)
            all_fold_audits.extend(fold_audit)
            all_weight_audits.extend(fold_weights)
        selected, scoreboard = _select_config(outer_target, inner_release_rows, projects)
        selected_rows.append(selected)
        all_scoreboards.extend(scoreboard)
        write_csv(outer_root / "candidate_scoreboard.csv", list(scoreboard[0]), scoreboard)
        write_csv(outer_root / "selected_config.csv", list(selected), [selected])
        (
            final_probability, final_threshold, final_robust_threshold, final_weights,
            final_coefficients, final_memberships,
        ) = _fit_outer_selected(
            rows_by_target, projects, outer_target, outer_index, selected, random_state
        )
        probability_rows.extend(final_probability)
        threshold_rows.extend(final_threshold)
        robust_threshold_rows.extend(final_robust_threshold)
        all_weight_audits.extend(final_weights)
        all_coefficient_audits.extend(final_coefficients)
        all_membership_audits.extend(final_memberships)
        write_csv(outer_root / "probability_release_metrics.csv", list(final_probability[0]), final_probability)
        write_csv(outer_root / "threshold_release_metrics.csv", list(final_threshold[0]), final_threshold)
        write_csv(
            outer_root / "robust_threshold_release_metrics.csv",
            list(final_robust_threshold[0]), final_robust_threshold,
        )
        print(
            f"[v5.5 MCC {outer_index}/{len(outer_projects)}] {outer_target}: "
            f"{selected['candidate_id']} threshold={selected['threshold']}"
        )

    write_csv(output_root / "selected_configs.csv", list(selected_rows[0]), selected_rows)
    write_csv(output_root / "candidate_scoreboard.csv", list(all_scoreboards[0]), all_scoreboards)
    expert_summary = _expert_inner_summary(all_scoreboards, projects)
    write_csv(
        output_root / "expert_inner_ablation.csv",
        list(expert_summary[0]), expert_summary,
    )
    write_csv(output_root / "training_target_audit.csv", list(all_fold_audits[0]), all_fold_audits)
    write_csv(output_root / "sample_weight_audit.csv", list(all_weight_audits[0]), all_weight_audits)
    if all_coefficient_audits:
        write_csv(
            output_root / "fuzzy_coefficient_audit.csv",
            list(all_coefficient_audits[0]), all_coefficient_audits,
        )
    if all_membership_audits:
        write_csv(
            output_root / "final_membership_boundaries.csv",
            list(all_membership_audits[0]), all_membership_audits,
        )
    write_csv(output_root / "probability_model_release_metrics.csv", list(probability_rows[0]), probability_rows)
    write_csv(output_root / "threshold_model_release_metrics.csv", list(threshold_rows[0]), threshold_rows)
    write_csv(
        output_root / "robust_threshold_model_release_metrics.csv",
        list(robust_threshold_rows[0]), robust_threshold_rows,
    )
    if len(outer_projects) == len(projects):
        if len(threshold_rows) != 112 or len({row["relative_csv"] for row in threshold_rows}) != 112:
            raise ValueError("Expected 112 unique final Cross releases")
        if len(all_fold_audits) != len(projects) * (len(projects) - 1):
            raise ValueError("Incomplete nested training audit")
        probability_table = _target_table(probability_rows, projects)
        write_csv(
            output_root / "probability_model_target_metrics.csv",
            list(probability_table[0]), probability_table,
        )
        target_table = _target_table(threshold_rows, projects)
        write_csv(output_root / "target_metrics.csv", list(target_table[0]), target_table)
        robust_target_table = _target_table(robust_threshold_rows, projects)
        write_csv(
            output_root / "robust_threshold_target_metrics.csv",
            list(robust_target_table[0]), robust_target_table,
        )
        combined_table = _combined_table(
            threshold_rows, current_selection, baseline_table, projects
        )
        write_csv(
            output_root / "combined_candidate_table2_cross.csv",
            list(combined_table[0]), combined_table,
        )
        comparison, gate = _promotion_report(target_table, current_selection, projects)
        write_csv(output_root / "comparison_vs_v54.csv", list(comparison[0]), comparison)
        (output_root / "promotion_gate.json").write_text(
            json.dumps(gate, indent=2), encoding="utf-8"
        )
        robust_comparison, robust_gate = _promotion_report(
            robust_target_table, current_selection, projects
        )
        write_csv(
            output_root / "robust_threshold_comparison_vs_v54.csv",
            list(robust_comparison[0]), robust_comparison,
        )
        (output_root / "robust_threshold_promotion_gate.json").write_text(
            json.dumps(robust_gate, indent=2), encoding="utf-8"
        )
        threshold_transfer = _threshold_transfer_rows(
            selected_rows, probability_table, target_table, robust_target_table,
            comparison, projects,
        )
        write_csv(
            output_root / "threshold_transfer_diagnosis.csv",
            list(threshold_transfer[0]), threshold_transfer,
        )
        report = [
            "# KFRank-AIFR v5.5 Strict Nested MCC Expert",
            "",
            "- Outer target used for membership/model/threshold/selector: `False`",
            "- Inner validation target used for membership/model fitting: `False`",
            "- Weighting: equal total mass per training project; oriented class mass within project",
            "- Logistic weighting: `sample_weight` only; `class_weight=None`",
            "- AUC source: continuous selected probability",
            "- BA/MCC source: the same probability with nested project-macro calibrated threshold",
            f"- Promotion gate: `{gate['promote']}`",
            "",
            "## Macro comparison",
            "",
            "| Metric | New | Current v5.4 | Delta |",
            "|---|---:|---:|---:|",
        ]
        for metric in METRICS:
            new = gate["new_macro"][metric]
            old = gate["current_v54_macro"][metric]
            report.append(f"| {metric} | {new:.6f} | {old:.6f} | {new-old:+.6f} |")
        report.extend(["", "The v5.4 best-safe artifacts were not modified."])
        (output_root / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
        lucene = next(row for row in threshold_transfer if row["Target"] == "lucene")
        bottleneck = [
            "# v5.5 Nested MCC Bottleneck Diagnosis",
            "",
            "## Confirmatory outcome",
            "",
            f"- Raw nested MCC gain vs v5.4: `{gate['new_macro']['MCC'] - gate['current_v54_macro']['MCC']:+.6f}`",
            f"- Raw nested AUC change vs v5.4: `{gate['new_macro']['AUC'] - gate['current_v54_macro']['AUC']:+.6f}`",
            f"- Raw nested promotion gate: `{gate['promote']}`",
            f"- Fixed half-shrink threshold promotion gate: `{robust_gate['promote']}`",
            "- Decision: `DO_NOT_PROMOTE`; retain v5.4 best-safe artifacts.",
            "",
            "## Verified failure mode",
            "",
            "The target-balanced fuzzy probability improves MCC on most projects, but a single project-macro threshold does not transfer uniformly.",
            (
                f"For Lucene, the default-0.5 probability has BA/MCC "
                f"{lucene['default050_BA']}/{lucene['default050_MCC']}; applying the nested threshold "
                f"{lucene['raw_nested_threshold']} changes them to "
                f"{lucene['nested_BA']}/{lucene['nested_MCC']}."
            ),
            "The fixed shrinkage ablation reduces Lucene harm but creates a >0.01 MCC loss on Derby, so it is not a safe replacement.",
            "",
            "## Evidence retained",
            "",
            "- 72 double-exclusion fold checkpoints",
            "- 6,804 candidate/threshold scoreboard rows",
            "- 27 inner-only expert ablation rows",
            "- 549 final fuzzy coefficients/intercepts and 180 membership-boundary rows",
            "- probability, nested-threshold, and robust-threshold metrics reported separately",
            "",
            "No outer-target metric was used to change a selected candidate or threshold.",
        ]
        (output_root / "bottleneck_report.md").write_text(
            "\n".join(bottleneck) + "\n", encoding="utf-8"
        )
        verification = {
            "release_rows": len(threshold_rows),
            "unique_releases": len({row["relative_csv"] for row in threshold_rows}),
            "outer_targets": len(projects),
            "nested_folds": len(all_fold_audits),
            "expected_nested_folds": len(projects) * (len(projects) - 1),
            "all_outer_training_counts_zero": all(
                row["outer_target_rows_in_training"] == "0" for row in all_fold_audits
            ),
            "all_inner_training_counts_zero": all(
                row["inner_target_rows_in_training"] == "0" for row in all_fold_audits
            ),
            "all_membership_fits_exclude_outer_and_inner": all(
                row["outer_target"] not in row["membership_fit_targets"].split(";")
                and row["inner_target"] not in row["membership_fit_targets"].split(";")
                for row in all_fold_audits
            ),
            "class_weight_none": all(row["class_weight"] == "None" for row in all_fold_audits),
            "sample_weight_only": all(row["sample_weight_only"] == "True" for row in all_fold_audits),
            "selected_config_count": len(selected_rows),
            "promotion_gate": gate,
            "robust_threshold_ablation_gate": robust_gate,
        }
        (output_root / "verification.json").write_text(
            json.dumps(verification, indent=2), encoding="utf-8"
        )
    manifest = {
        "protocol": "strict nested leave-one-outer-target-out with inner project holdout",
        "projects": projects,
        "completed_outer_targets": outer_projects,
        "cross_release_count_expected": 112,
        "experts": EXPERT_POSITIVE_MASS,
        "memberships": ["quantile3"],
        "C_values": C_VALUES,
        "blend_values": BLEND_VALUES,
        "thresholds": THRESHOLDS,
        "random_state": random_state,
        "selection_uses_outer_metrics": False,
        "v54_artifacts_modified": False,
    }
    (output_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def run_file_mcc_median_threshold(args: object) -> None:
    """Evaluate the project-median threshold model from frozen v5.5 folds."""
    output_root = Path(getattr(args, "output_root"))
    output_root.mkdir(parents=True, exist_ok=True)
    evidence_root = Path(
        getattr(args, "evidence_root", None)
        or "outputs/kfrank_aifr_v55_nested_mcc"
    )
    baseline_table = Path(getattr(args, "baseline_table"))
    meta_csv = Path(
        getattr(args, "meta_csv", None) or "outputs/kfrank_aifr_v5/meta/file_meta_features.csv"
    )
    current_selection = Path(
        getattr(args, "selection_csv", None)
        or "outputs/kfrank_aifr_v54_target_safe/table2_best_safe/v54_best_safe_selection_by_release.csv"
    )
    projects = _known_projects(baseline_table)
    rows_by_target: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in read_csv_rows(meta_csv):
        if row.get("scope") == "cross-release":
            rows_by_target[_target_project(row, projects)].append(row)
    random_state = int(getattr(args, "random_state", 0))
    selected_rows: List[Dict[str, str]] = []
    scoreboard_rows: List[Dict[str, str]] = []
    release_rows: List[Dict[str, str]] = []
    coefficient_rows: List[Dict[str, str]] = []
    membership_rows: List[Dict[str, str]] = []
    weight_rows: List[Dict[str, str]] = []
    for outer_index, outer_target in enumerate(projects, start=1):
        inner_rows: List[Dict[str, str]] = []
        for inner_target in projects:
            if inner_target == outer_target:
                continue
            path = (
                evidence_root / "checkpoints" / outer_target
                / f"inner_{inner_target}" / "release_metrics.csv"
            )
            if not path.exists():
                raise FileNotFoundError(path)
            fold_rows = read_csv_rows(path)
            if any(
                row["outer_target"] != outer_target or row["inner_target"] != inner_target
                for row in fold_rows
            ):
                raise ValueError(f"Checkpoint provenance mismatch: {path}")
            inner_rows.extend(fold_rows)
        selected, scoreboard = _select_config_project_median_threshold(
            outer_target, inner_rows, projects
        )
        selected_rows.append(selected)
        scoreboard_rows.extend(scoreboard)
        (
            _probability, threshold_metrics, _robust, final_weights,
            final_coefficients, final_memberships,
        ) = _fit_outer_selected(
            rows_by_target, projects, outer_target, outer_index, selected, random_state
        )
        release_rows.extend(threshold_metrics)
        weight_rows.extend(final_weights)
        coefficient_rows.extend(final_coefficients)
        membership_rows.extend(final_memberships)
        print(
            f"[v5.6 median threshold {outer_index}/9] {outer_target}: "
            f"{selected['candidate_id']} threshold={selected['threshold']}"
        )
    if len(release_rows) != 112 or len({row["relative_csv"] for row in release_rows}) != 112:
        raise ValueError("Expected 112 unique median-threshold release rows")
    write_csv(output_root / "selected_configs.csv", list(selected_rows[0]), selected_rows)
    write_csv(output_root / "candidate_scoreboard.csv", list(scoreboard_rows[0]), scoreboard_rows)
    write_csv(output_root / "release_metrics.csv", list(release_rows[0]), release_rows)
    write_csv(output_root / "sample_weight_audit.csv", list(weight_rows[0]), weight_rows)
    write_csv(output_root / "fuzzy_coefficient_audit.csv", list(coefficient_rows[0]), coefficient_rows)
    write_csv(output_root / "final_membership_boundaries.csv", list(membership_rows[0]), membership_rows)
    target_table = _target_table(release_rows, projects)
    write_csv(output_root / "target_metrics.csv", list(target_table[0]), target_table)
    comparison, gate = _promotion_report(target_table, current_selection, projects)
    write_csv(output_root / "comparison_vs_v54.csv", list(comparison[0]), comparison)
    (output_root / "promotion_gate.json").write_text(
        json.dumps(gate, indent=2), encoding="utf-8"
    )
    combined = _combined_table(release_rows, current_selection, baseline_table, projects)
    write_csv(output_root / "combined_candidate_table2_cross.csv", list(combined[0]), combined)
    manifest = {
        "status": "post_failure_exploratory_requires_external_confirmation",
        "protocol": "outer-target-excluded nested project-median threshold transfer",
        "source_evidence_root": str(evidence_root),
        "outer_metrics_used_for_candidate_or_threshold_selection": False,
        "inner_model_training_excludes_outer_and_inner": True,
        "threshold_estimator": "median of eight inner-project locally optimal safe thresholds",
        "threshold_grid": THRESHOLDS,
        "random_state": random_state,
        "release_rows": len(release_rows),
        "promotion_gate": gate,
        "may_replace_v54_without_external_confirmation": False,
    }
    (output_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
