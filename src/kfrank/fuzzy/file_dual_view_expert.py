"""Strict nested dual-view fuzzy-logistic file expert.

The pooled view preserves the ranking behaviour of fuzzy-logit v2, while the
macro view gives every source project equal loss mass.  Both views share one
train-only fuzzifier and use sample weights with ``class_weight=None``.  A
strict inner project holdout selects the expert, mixture and threshold without
using any row, label or metric from the outer target.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression

from .data_protocol import rows_to_arrays
from .file_mcc_expert import (
    BASELINE_ID,
    EXPERT_POSITIVE_MASS,
    METRICS,
    THRESHOLDS,
    _by_relative,
    _combined_table,
    _known_projects,
    _promotion_report,
    _target_project,
    _target_table,
    project_class_balanced_weights,
)
from .fuzzifier import QuantileFuzzifier
from .io_utils import fmt, read_csv_rows, to_float, truthy_label, write_csv
from .metrics import auc_score, ba_score, mcc_score
from .schema import FEATURE_FIELDS


C_VALUES = (0.03, 0.10, 0.30, 1.00)
MODEL_BLEND_VALUES = (0.30, 0.50, 0.70)
MACRO_VIEW_VALUES = (0.00, 0.25, 0.50, 0.75, 1.00)


@dataclass(frozen=True)
class DualViewConfig:
    expert: str
    c_value: float
    model_blend: float
    macro_view_blend: float

    @property
    def candidate_id(self) -> str:
        return (
            f"file_v58_dual_view_{self.expert}_quantile3_c{self.c_value:.2f}"
            f"_l{self.model_blend:.2f}_rho{self.macro_view_blend:.2f}"
        )


def _configs() -> List[DualViewConfig]:
    return [
        DualViewConfig(expert, c_value, model_blend, macro_view)
        for expert in EXPERT_POSITIVE_MASS
        for c_value in C_VALUES
        for model_blend in MODEL_BLEND_VALUES
        for macro_view in MACRO_VIEW_VALUES
    ]


def _find_config(candidate_id: str) -> DualViewConfig:
    for config in _configs():
        if config.candidate_id == candidate_id:
            return config
    raise KeyError(candidate_id)


def global_class_balanced_weights(
    labels: np.ndarray, positive_mass: float
) -> np.ndarray:
    """Pooled class orientation implemented with sample weights only."""
    positive = labels == 1
    negative = labels == 0
    weights = np.zeros(len(labels), dtype=np.float64)
    total = float(len(labels))
    weights[positive] = total * positive_mass / max(int(np.sum(positive)), 1)
    weights[negative] = total * (1.0 - positive_mass) / max(int(np.sum(negative)), 1)
    if np.any(weights <= 0.0) or not np.all(np.isfinite(weights)):
        raise ValueError("Invalid pooled class-balanced sample weights")
    return weights


def _weight_audit(
    outer_target: str,
    inner_target: str,
    candidate_stub: str,
    view: str,
    targets: Sequence[str],
    labels: np.ndarray,
    weights: np.ndarray,
    positive_mass: float,
    model_seed: int,
    membership_seed: int,
) -> List[Dict[str, str]]:
    target_array = np.asarray(targets, dtype=object)
    rows: List[Dict[str, str]] = []
    for project in sorted(set(targets)):
        project_mask = target_array == project
        positive_mask = project_mask & (labels == 1)
        negative_mask = project_mask & (labels == 0)
        rows.append(
            {
                "outer_target": outer_target,
                "inner_target": inner_target,
                "candidate_stub": candidate_stub,
                "view": view,
                "positive_class_mass": fmt(positive_mass),
                "training_project": project,
                "positive_rows": str(int(np.sum(positive_mask))),
                "negative_rows": str(int(np.sum(negative_mask))),
                "positive_weight_mass": fmt(float(np.sum(weights[positive_mask]))),
                "negative_weight_mass": fmt(float(np.sum(weights[negative_mask]))),
                "total_weight_mass": fmt(float(np.sum(weights[project_mask]))),
                "model_seed": str(model_seed),
                "membership_seed": str(membership_seed),
                "sample_weight_only": "True",
                "class_weight": "None",
            }
        )
    return rows


def _project_threshold_metrics(
    rows: Sequence[Mapping[str, str]], scores: np.ndarray
) -> List[Dict[str, float]]:
    """Release-macro metrics for every threshold, computed vectorially."""
    auc_values: List[float] = []
    ba_values: List[List[float]] = [[] for _ in THRESHOLDS]
    mcc_values: List[List[float]] = [[] for _ in THRESHOLDS]
    for _relative, indices in _by_relative(rows).items():
        labels = np.asarray(
            [1 if truthy_label(rows[index]["file_label"]) else 0 for index in indices],
            dtype=np.int8,
        )
        release_scores = scores[indices]
        auc = auc_score(labels.tolist(), release_scores.tolist())
        auc_values.append(float(auc) if math.isfinite(auc) else 0.5)
        predicted = release_scores[:, None] >= np.asarray(THRESHOLDS)[None, :]
        positive = labels[:, None] == 1
        negative = ~positive
        tp = np.sum(predicted & positive, axis=0)
        tn = np.sum((~predicted) & negative, axis=0)
        fp = np.sum(predicted & negative, axis=0)
        fn = np.sum((~predicted) & positive, axis=0)
        for index in range(len(THRESHOLDS)):
            ba_values[index].append(
                ba_score(int(tp[index]), int(tn[index]), int(fp[index]), int(fn[index]))
            )
            mcc_values[index].append(
                mcc_score(int(tp[index]), int(tn[index]), int(fp[index]), int(fn[index]))
            )
    macro_auc = mean(auc_values)
    return [
        {
            "AUC": macro_auc,
            "BA": mean(ba_values[index]),
            "MCC": mean(mcc_values[index]),
        }
        for index in range(len(THRESHOLDS))
    ]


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
        raise AssertionError("Outer or inner target leaked into fold training")
    if len(training_projects) != len(projects) - 2:
        raise ValueError("Incomplete double-exclusion training projects")
    membership_seed = random_state + 100000 + outer_index * 1000 + inner_index
    fuzzifier = QuantileFuzzifier("quantile3", membership_seed).fit(
        x_train, FEATURE_FIELDS, y_train
    )
    fuzzy_train = fuzzifier.transform(x_train).reshape(len(x_train), -1)
    fuzzy_validation = fuzzifier.transform(x_validation).reshape(len(x_validation), -1)
    original = np.asarray(
        [to_float(row["original-prediction-prob"]) for row in validation_rows], dtype=float
    )
    output: List[Dict[str, str]] = []
    baseline_metrics = _project_threshold_metrics(validation_rows, original)
    baseline_at_050 = baseline_metrics[THRESHOLDS.index(0.50)]
    output.append(
        {
            "outer_target": outer_target,
            "inner_target": inner_target,
            "candidate_id": BASELINE_ID,
            "expert": "original_baseline",
            "C": "",
            "model_blend": "0.00",
            "macro_view_blend": "",
            "threshold": "0.50",
            **{metric: fmt(baseline_at_050[metric]) for metric in METRICS},
            "training_targets": ";".join(training_projects),
            "used_for_selection": "True",
        }
    )

    def fit_pair(spec: Tuple[int, str, float]) -> Tuple[
        str, float, np.ndarray, np.ndarray, int, int, List[Dict[str, str]]
    ]:
        spec_index, expert, c_value = spec
        positive_mass = EXPERT_POSITIVE_MASS[expert]
        macro_weights, _ = project_class_balanced_weights(
            training_targets, y_train, positive_mass
        )
        pooled_weights = global_class_balanced_weights(y_train, positive_mass)
        probabilities: Dict[str, np.ndarray] = {}
        seeds: Dict[str, int] = {}
        audits: List[Dict[str, str]] = []
        for view_index, (view, weights) in enumerate(
            (("pooled", pooled_weights), ("macro", macro_weights)), start=1
        ):
            seed = (
                random_state + 200000 + outer_index * 100000
                + inner_index * 1000 + spec_index * 10 + view_index
            )
            model = LogisticRegression(
                C=c_value, class_weight=None, max_iter=400,
                solver="liblinear", random_state=seed,
            )
            model.fit(fuzzy_train, y_train, sample_weight=weights)
            probabilities[view] = model.predict_proba(fuzzy_validation)[:, 1]
            seeds[view] = seed
            audits.extend(
                _weight_audit(
                    outer_target, inner_target,
                    f"{expert}_c{c_value:.2f}", view,
                    training_targets, y_train, weights, positive_mass,
                    seed, membership_seed,
                )
            )
        return (
            expert, c_value, probabilities["pooled"], probabilities["macro"],
            seeds["pooled"], seeds["macro"], audits,
        )

    specs = [
        (index, expert, c_value)
        for index, (expert, c_value) in enumerate(
            ((expert, c) for expert in EXPERT_POSITIVE_MASS for c in C_VALUES), start=1
        )
    ]
    with ThreadPoolExecutor(max_workers=4) as executor:
        fitted = list(executor.map(fit_pair, specs))
    weight_rows: List[Dict[str, str]] = []
    for expert, c_value, pooled, macro, pooled_seed, macro_seed, audits in fitted:
        weight_rows.extend(audits)
        for model_blend in MODEL_BLEND_VALUES:
            for macro_view in MACRO_VIEW_VALUES:
                config = DualViewConfig(expert, c_value, model_blend, macro_view)
                fuzzy_probability = (1.0 - macro_view) * pooled + macro_view * macro
                scores = np.clip(
                    (1.0 - model_blend) * original + model_blend * fuzzy_probability,
                    0.0, 1.0,
                )
                project_metrics = _project_threshold_metrics(validation_rows, scores)
                for threshold, metrics in zip(THRESHOLDS, project_metrics):
                    output.append(
                        {
                            "outer_target": outer_target,
                            "inner_target": inner_target,
                            "candidate_id": config.candidate_id,
                            "expert": expert,
                            "C": f"{c_value:.2f}",
                            "model_blend": f"{model_blend:.2f}",
                            "macro_view_blend": f"{macro_view:.2f}",
                            "threshold": f"{threshold:.2f}",
                            **{metric: fmt(metrics[metric]) for metric in METRICS},
                            "pooled_model_seed": str(pooled_seed),
                            "macro_model_seed": str(macro_seed),
                            "membership_seed": str(membership_seed),
                            "training_targets": ";".join(training_projects),
                            "used_for_selection": "True",
                        }
                    )
    audit = [{
        "outer_target": outer_target,
        "inner_target": inner_target,
        "training_targets": ";".join(training_projects),
        "training_target_count": str(len(training_projects)),
        "training_rows": str(len(train_rows)),
        "validation_rows": str(len(validation_rows)),
        "outer_target_rows_in_training": "0",
        "inner_target_rows_in_training": "0",
        "membership_fit_targets": ";".join(training_projects),
        "candidate_count": str(len(_configs())),
        "threshold_count": str(len(THRESHOLDS)),
        "sample_weight_only": "True",
        "class_weight": "None",
        "checkpoint_granularity": "inner_project_macro",
    }]
    return output, audit, weight_rows


def _select_config(
    outer_target: str,
    rows: Sequence[Dict[str, str]],
    projects: Sequence[str],
) -> Tuple[Dict[str, str], List[Dict[str, str]]]:
    expected = sorted(project for project in projects if project != outer_target)
    baseline = {
        row["inner_target"]: {metric: to_float(row[metric]) for metric in METRICS}
        for row in rows if row["candidate_id"] == BASELINE_ID
    }
    if sorted(baseline) != expected:
        raise ValueError(f"Incomplete nested baseline for {outer_target}")
    grouped: Dict[Tuple[str, str], List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row["candidate_id"] != BASELINE_ID:
            grouped[(row["candidate_id"], row["threshold"])].append(row)
    raw: List[Tuple[Dict[str, str], Dict[str, float], Dict[str, float], Dict[str, float]]] = []
    max_macro_auc = -math.inf
    for (candidate_id, threshold), items in sorted(grouped.items()):
        by_target = {item["inner_target"]: item for item in items}
        if sorted(by_target) != expected:
            continue
        macro = {
            metric: mean(to_float(by_target[t][metric]) for t in expected)
            for metric in METRICS
        }
        delta = {
            metric: mean(to_float(by_target[t][metric]) - baseline[t][metric] for t in expected)
            for metric in METRICS
        }
        worst = {
            metric: min(to_float(by_target[t][metric]) - baseline[t][metric] for t in expected)
            for metric in METRICS
        }
        max_macro_auc = max(max_macro_auc, macro["AUC"])
        raw.append((items[0], macro, delta, worst))
    scoreboard: List[Dict[str, str]] = []
    for first, macro, delta, worst in raw:
        auc_frontier = macro["AUC"] >= max_macro_auc - 0.0015
        safe = (
            auc_frontier and delta["BA"] >= 0.0
            and worst["AUC"] >= -0.010
            and worst["BA"] >= -0.010
            and worst["MCC"] >= -0.010
        )
        objective = 0.20 * delta["AUC"] + 0.25 * delta["BA"] + 0.55 * delta["MCC"]
        scoreboard.append({
            "outer_target": outer_target,
            "candidate_id": first["candidate_id"],
            "expert": first["expert"],
            "C": first["C"],
            "model_blend": first["model_blend"],
            "macro_view_blend": first["macro_view_blend"],
            "threshold": first["threshold"],
            **{f"macro_{m}": fmt(macro[m]) for m in METRICS},
            **{f"macro_delta_{m}": fmt(delta[m]) for m in METRICS},
            **{f"worst_delta_{m}": fmt(worst[m]) for m in METRICS},
            "max_candidate_macro_AUC": fmt(max_macro_auc),
            "AUC_frontier_tolerance": "0.001500",
            "AUC_frontier_pass": str(auc_frontier),
            "objective": fmt(objective),
            "safety_pass": str(safe),
            "selected": "False",
            "rejection_reason": "" if safe else "nested_auc_frontier_or_project_safety",
        })
    eligible = [
        row for row in scoreboard
        if row["safety_pass"] == "True" and to_float(row["objective"]) > 0.0
    ]
    if eligible:
        selected = max(
            eligible,
            key=lambda row: (
                to_float(row["objective"]), to_float(row["macro_delta_MCC"]),
                to_float(row["macro_AUC"]), row["candidate_id"], row["threshold"],
            ),
        )
        selected["selected"] = "True"
        selected = dict(selected)
    else:
        selected = {
            "outer_target": outer_target,
            "candidate_id": BASELINE_ID,
            "expert": "original_baseline",
            "C": "", "model_blend": "0.00", "macro_view_blend": "",
            "threshold": "0.50",
            **{f"macro_{m}": fmt(mean(baseline[t][m] for t in expected)) for m in METRICS},
            **{f"macro_delta_{m}": "0.000000" for m in METRICS},
            **{f"worst_delta_{m}": "0.000000" for m in METRICS},
            "max_candidate_macro_AUC": fmt(max_macro_auc),
            "AUC_frontier_tolerance": "0.001500",
            "AUC_frontier_pass": "True", "objective": "0.000000",
            "safety_pass": "True", "selected": "True",
            "rejection_reason": "no_safe_positive_nested_candidate",
        }
        scoreboard.append(selected)
    selected["membership"] = "quantile3" if selected["candidate_id"] != BASELINE_ID else "none"
    selected["lambda"] = selected["model_blend"]
    selected["threshold_source"] = (
        "strict_nested_project_macro_dual_view;outer_excluded=" + outer_target
        + ";inner_targets=" + ";".join(expected)
        + ";outer_metrics_used=False;auc_frontier_tolerance=0.0015"
    )
    return selected, scoreboard


def _fit_outer_selected(
    rows_by_target: Mapping[str, Sequence[Dict[str, str]]],
    projects: Sequence[str],
    outer_target: str,
    outer_index: int,
    selected: Mapping[str, str],
    random_state: int,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], List[Dict[str, str]], List[Dict[str, str]]]:
    train_rows = [
        row for target, rows in rows_by_target.items() if target != outer_target for row in rows
    ]
    test_rows = list(rows_by_target[outer_target])
    training_targets = [_target_project(row, projects) for row in train_rows]
    training_projects = sorted(set(training_targets))
    if outer_target in training_projects or len(training_projects) != len(projects) - 1:
        raise AssertionError("Invalid final outer training projects")
    membership_seed = random_state + 500000 + outer_index
    coefficient_rows: List[Dict[str, str]] = []
    membership_rows: List[Dict[str, str]] = []
    weight_rows: List[Dict[str, str]] = []
    candidate_id = selected["candidate_id"]
    if candidate_id == BASELINE_ID:
        scores = np.asarray([to_float(row["original-prediction-prob"]) for row in test_rows])
        pooled_seed = macro_seed = 0
    else:
        config = _find_config(candidate_id)
        x_train, y_train = rows_to_arrays(train_rows)
        x_test, _ = rows_to_arrays(test_rows)
        fuzzifier = QuantileFuzzifier("quantile3", membership_seed).fit(
            x_train, FEATURE_FIELDS, y_train
        )
        fuzzy_train = fuzzifier.transform(x_train).reshape(len(x_train), -1)
        fuzzy_test = fuzzifier.transform(x_test).reshape(len(x_test), -1)
        positive_mass = EXPERT_POSITIVE_MASS[config.expert]
        macro_weights, _ = project_class_balanced_weights(
            training_targets, y_train, positive_mass
        )
        pooled_weights = global_class_balanced_weights(y_train, positive_mass)
        probabilities: Dict[str, np.ndarray] = {}
        seeds: Dict[str, int] = {}
        for view_index, (view, weights) in enumerate(
            (("pooled", pooled_weights), ("macro", macro_weights)), start=1
        ):
            seed = random_state + 600000 + outer_index * 100 + view_index
            model = LogisticRegression(
                C=config.c_value, class_weight=None, max_iter=400,
                solver="liblinear", random_state=seed,
            )
            model.fit(fuzzy_train, y_train, sample_weight=weights)
            probabilities[view] = model.predict_proba(fuzzy_test)[:, 1]
            seeds[view] = seed
            weight_rows.extend(
                _weight_audit(
                    outer_target, "FINAL_REFIT", candidate_id, view,
                    training_targets, y_train, weights, positive_mass,
                    seed, membership_seed,
                )
            )
            flat = model.coef_.reshape(-1)
            for feature_index, feature in enumerate(FEATURE_FIELDS):
                for term_index, term in enumerate(fuzzifier.terms):
                    coefficient = float(flat[feature_index * len(fuzzifier.terms) + term_index])
                    coefficient_rows.append({
                        "outer_target": outer_target, "candidate_id": candidate_id,
                        "view": view, "expert": config.expert, "feature": feature,
                        "fuzzy_term": term, "coefficient": f"{coefficient:.10f}",
                        "direction": "DEFECTIVE" if coefficient > 0 else "CLEAN",
                        "model_seed": str(seed),
                    })
            coefficient_rows.append({
                "outer_target": outer_target, "candidate_id": candidate_id,
                "view": view, "expert": config.expert, "feature": "__INTERCEPT__",
                "fuzzy_term": "INTERCEPT", "coefficient": f"{float(model.intercept_[0]):.10f}",
                "direction": "DEFECTIVE" if model.intercept_[0] > 0 else "CLEAN",
                "model_seed": str(seed),
            })
        membership_rows = [{
            "outer_target": outer_target, "candidate_id": candidate_id,
            "membership_seed": str(membership_seed),
            "fit_targets": ";".join(training_projects), "outer_target_in_fit": "False",
            **record,
        } for record in fuzzifier.boundary_records(f"outer-target::{outer_target}")]
        original = np.asarray([to_float(row["original-prediction-prob"]) for row in test_rows])
        fuzzy_probability = (
            (1.0 - config.macro_view_blend) * probabilities["pooled"]
            + config.macro_view_blend * probabilities["macro"]
        )
        scores = np.clip(
            (1.0 - config.model_blend) * original + config.model_blend * fuzzy_probability,
            0.0, 1.0,
        )
        pooled_seed, macro_seed = seeds["pooled"], seeds["macro"]
    probability_rows: List[Dict[str, str]] = []
    threshold_rows: List[Dict[str, str]] = []
    threshold = to_float(selected["threshold"])
    from .file_mcc_expert import _release_metrics
    for relative, indices in _by_relative(test_rows).items():
        items = [test_rows[index] for index in indices]
        default_metrics = _release_metrics(items, scores[indices], 0.50)
        calibrated_metrics = _release_metrics(items, scores[indices], threshold)
        common = {
            "outer_target": outer_target, "relative_csv": relative,
            "candidate_id": candidate_id, "expert": selected["expert"],
            "membership": selected["membership"], "C": selected["C"],
            "lambda": selected["model_blend"],
            "macro_view_blend": selected["macro_view_blend"],
            "pooled_model_seed": str(pooled_seed) if pooled_seed else "",
            "macro_model_seed": str(macro_seed) if macro_seed else "",
            "membership_seed": str(membership_seed) if candidate_id != BASELINE_ID else "",
            "training_targets": ";".join(training_projects),
            "outer_target_rows_in_training": "0",
            "threshold_source": selected["threshold_source"],
        }
        probability_rows.append({
            **common, "threshold": "0.50",
            **{m: fmt(default_metrics[m]) for m in METRICS},
            "metric_role": "continuous_probability_AUC_default050_diagnostic_classification",
        })
        threshold_rows.append({
            **common, "threshold": fmt(threshold),
            **{m: fmt(calibrated_metrics[m]) for m in METRICS},
            "metric_role": "continuous_probability_AUC_nested_calibrated_BA_MCC",
        })
    return probability_rows, threshold_rows, weight_rows, coefficient_rows + membership_rows


def run_file_dual_view_expert_nested(args: object) -> None:
    output_root = Path(getattr(args, "output_root"))
    output_root.mkdir(parents=True, exist_ok=True)
    checkpoint_root = output_root / "checkpoints"
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    baseline_table = Path(getattr(args, "baseline_table"))
    meta_csv = Path(getattr(args, "meta_csv", None) or "outputs/kfrank_aifr_v5/meta/file_meta_features.csv")
    current_selection = Path(
        getattr(args, "selection_csv", None)
        or "outputs/kfrank_aifr_v54_target_safe/table2_best_safe/v54_best_safe_selection_by_release.csv"
    )
    baseline_rows = read_csv_rows(baseline_table)
    if not baseline_rows or not all(
        field in baseline_rows[0] for field in ("AUC_Cross", "BA_Cross", "MCC_Cross")
    ):
        raise ValueError(
            "--baseline-table must be the original Table 2 baseline with "
            "AUC_Cross/BA_Cross/MCC_Cross columns"
        )
    projects = _known_projects(baseline_table)
    rows_by_target: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in read_csv_rows(meta_csv):
        if row.get("scope") == "cross-release":
            rows_by_target[_target_project(row, projects)].append(row)
    if sorted(rows_by_target) != projects:
        raise ValueError("Cross-project data incomplete")
    random_state = int(getattr(args, "random_state", 0))
    max_outer = getattr(args, "max_splits", None)
    outer_projects = projects[:max_outer] if max_outer else projects
    selected_rows: List[Dict[str, str]] = []
    scoreboards: List[Dict[str, str]] = []
    fold_audits: List[Dict[str, str]] = []
    weight_audits: List[Dict[str, str]] = []
    probability_rows: List[Dict[str, str]] = []
    threshold_rows: List[Dict[str, str]] = []
    explanation_rows: List[Dict[str, str]] = []
    for outer_index, outer_target in enumerate(outer_projects, start=1):
        outer_root = checkpoint_root / outer_target
        outer_root.mkdir(parents=True, exist_ok=True)
        inner_rows: List[Dict[str, str]] = []
        for inner_index, inner_target in enumerate(
            (project for project in projects if project != outer_target), start=1
        ):
            fold_root = outer_root / f"inner_{inner_target}"
            metrics_path = fold_root / "project_macro_metrics.csv"
            audit_path = fold_root / "training_audit.csv"
            weights_path = fold_root / "sample_weight_audit.csv"
            if metrics_path.exists() and audit_path.exists() and weights_path.exists():
                metrics = read_csv_rows(metrics_path)
                audit = read_csv_rows(audit_path)
                weights = read_csv_rows(weights_path)
                print(f"[v5.8 dual {outer_target}] checkpoint inner={inner_target}")
            else:
                train = [
                    row for target, rows in rows_by_target.items()
                    if target not in {outer_target, inner_target} for row in rows
                ]
                validation = list(rows_by_target[inner_target])
                metrics, audit, weights = _fit_fold(
                    train, validation, projects, outer_target, inner_target,
                    outer_index, inner_index, random_state,
                )
                write_csv(metrics_path, list(metrics[0]), metrics)
                write_csv(audit_path, list(audit[0]), audit)
                write_csv(weights_path, list(weights[0]), weights)
                print(f"[v5.8 dual {outer_target}] completed inner={inner_target}")
            inner_rows.extend(metrics)
            fold_audits.extend(audit)
            weight_audits.extend(weights)
        selected, scoreboard = _select_config(outer_target, inner_rows, projects)
        selected_rows.append(selected)
        scoreboards.extend(scoreboard)
        write_csv(outer_root / "candidate_scoreboard.csv", list(scoreboard[0]), scoreboard)
        write_csv(outer_root / "selected_config.csv", list(selected), [selected])
        probabilities, thresholds, final_weights, explanations = _fit_outer_selected(
            rows_by_target, projects, outer_target, outer_index, selected, random_state
        )
        probability_rows.extend(probabilities)
        threshold_rows.extend(thresholds)
        weight_audits.extend(final_weights)
        explanation_rows.extend(explanations)
        write_csv(outer_root / "probability_release_metrics.csv", list(probabilities[0]), probabilities)
        write_csv(outer_root / "threshold_release_metrics.csv", list(thresholds[0]), thresholds)
        print(f"[v5.8 dual {outer_index}/{len(outer_projects)}] {outer_target}: {selected['candidate_id']}")
    write_csv(output_root / "selected_configs.csv", list(selected_rows[0]), selected_rows)
    write_csv(output_root / "candidate_scoreboard.csv", list(scoreboards[0]), scoreboards)
    write_csv(output_root / "training_target_audit.csv", list(fold_audits[0]), fold_audits)
    write_csv(output_root / "sample_weight_audit.csv", list(weight_audits[0]), weight_audits)
    write_csv(output_root / "probability_model_release_metrics.csv", list(probability_rows[0]), probability_rows)
    write_csv(output_root / "threshold_model_release_metrics.csv", list(threshold_rows[0]), threshold_rows)
    if explanation_rows:
        coefficient_rows = [row for row in explanation_rows if "coefficient" in row]
        membership_rows = [row for row in explanation_rows if "coefficient" not in row]
        if coefficient_rows:
            write_csv(output_root / "fuzzy_coefficient_audit.csv", list(coefficient_rows[0]), coefficient_rows)
        if membership_rows:
            write_csv(output_root / "final_membership_boundaries.csv", list(membership_rows[0]), membership_rows)
    manifest = {
        "protocol": "strict nested dual-view fuzzy logistic",
        "projects": projects, "completed_outer_targets": outer_projects,
        "candidate_count": len(_configs()), "threshold_count": len(THRESHOLDS),
        "random_state": random_state, "selection_uses_outer_metrics": False,
        "membership_uses_outer_or_inner_rows": False,
        "sample_weight_only": True, "class_weight": None,
        "v54_artifacts_modified": False,
        "capacity_diagnosis_is_separate_oracle_evidence": True,
    }
    (output_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if len(outer_projects) == len(projects):
        if len(threshold_rows) != 112 or len({row["relative_csv"] for row in threshold_rows}) != 112:
            raise ValueError("Expected 112 unique Cross releases")
        if len(fold_audits) != 72:
            raise ValueError("Expected 72 strict nested folds")
        probability_table = _target_table(probability_rows, projects)
        target_table = _target_table(threshold_rows, projects)
        write_csv(output_root / "probability_model_target_metrics.csv", list(probability_table[0]), probability_table)
        write_csv(output_root / "target_metrics.csv", list(target_table[0]), target_table)
        comparison, gate = _promotion_report(target_table, current_selection, projects)
        write_csv(output_root / "comparison_vs_v54.csv", list(comparison[0]), comparison)
        (output_root / "promotion_gate.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")
        combined = _combined_table(threshold_rows, current_selection, baseline_table, projects)
        write_csv(output_root / "combined_candidate_table2_cross.csv", list(combined[0]), combined)
        verification = {
            "release_rows": len(threshold_rows),
            "unique_releases": len({row["relative_csv"] for row in threshold_rows}),
            "nested_folds": len(fold_audits),
            "all_outer_training_counts_zero": all(row["outer_target_rows_in_training"] == "0" for row in fold_audits),
            "all_inner_training_counts_zero": all(row["inner_target_rows_in_training"] == "0" for row in fold_audits),
            "all_memberships_double_excluded": all(
                row["outer_target"] not in row["membership_fit_targets"].split(";")
                and row["inner_target"] not in row["membership_fit_targets"].split(";")
                for row in fold_audits
            ),
            "promotion_gate": gate,
        }
        (output_root / "verification.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")
        report = [
            "# KFRank-AIFR v5.8 Strict Nested Dual-View File Expert", "",
            "- Pooled view: class-oriented sample weights over all training files.",
            "- Macro view: equal project loss mass plus within-project class orientation.",
            "- Membership/model selection/threshold all exclude the outer target.",
            "- AUC uses continuous probability; BA/MCC use the nested calibrated threshold.",
            f"- Promotion gate: `{gate['promote']}`.", "",
            "The separate capacity diagnostic used outer metrics and is not promotable.",
            "The v5.4 protected result was not modified.",
        ]
        (output_root / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
