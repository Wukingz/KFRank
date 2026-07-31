"""Outer-target-excluded fuzzy experts for correcting anchor FN/FP errors."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression

from .data_protocol import rows_to_arrays
from .fuzzifier import QuantileFuzzifier
from .schema import FEATURE_FIELDS


EXPERT_ERROR_MASS = {
    "macro_balanced": (0.50, 0.50),
    "precision_oriented": (0.35, 0.65),
    "recall_oriented": (0.65, 0.35),
}
ERROR_REPRESENTATIONS = ("pointwise", "prototype_contrast")
CORRECTION_FIELDS = tuple(FEATURE_FIELDS) + (
    "anchor-score", "anchor-margin", "anchor-original-gap",
)


def fit_error_prototypes(
    fuzzy: np.ndarray, labels: np.ndarray, anchor_positive: np.ndarray,
    train_projects: Sequence[str],
) -> Tuple[Dict[str, np.ndarray], List[Dict[str, object]]]:
    """Fit equal-project fuzzy prototypes for FN/TN and FP/TP states.

    Each available project contributes one centroid to a state prototype,
    regardless of its row count.  The resulting representation therefore
    captures error-state geometry without allowing a large project to dominate.
    """
    fuzzy = np.asarray(fuzzy, dtype=float)
    labels = np.asarray(labels, dtype=int)
    anchor_positive = np.asarray(anchor_positive, dtype=bool)
    project_array = np.asarray(train_projects, dtype=object)
    if fuzzy.ndim != 2 or len(fuzzy) != len(labels) or len(labels) != len(project_array):
        raise ValueError("invalid prototype inputs")
    projects = sorted(set(project_array.tolist()))
    if not projects:
        raise ValueError("no prototype projects")
    state_masks = {
        "fn_error": (~anchor_positive) & (labels == 1),
        "fn_correct": (~anchor_positive) & (labels == 0),
        "fp_error": anchor_positive & (labels == 0),
        "fp_correct": anchor_positive & (labels == 1),
    }
    prototypes: Dict[str, np.ndarray] = {}
    audit: List[Dict[str, object]] = []
    for state, state_mask in state_masks.items():
        project_centroids = []
        for project in projects:
            mask = state_mask & (project_array == project)
            count = int(mask.sum())
            if count:
                project_centroids.append(fuzzy[mask].mean(axis=0))
            audit.append({
                "state": state,
                "project": project,
                "row_count": count,
                "project_centroid_included": bool(count),
                "project_contribution": 1.0 if count else 0.0,
                "prototype_feature_count": int(fuzzy.shape[1]),
            })
        if not project_centroids:
            raise ValueError(f"prototype state lacks rows: {state}")
        prototypes[state] = np.mean(np.vstack(project_centroids), axis=0)
    return prototypes, audit


def augment_with_error_prototypes(
    fuzzy: np.ndarray, prototypes: Mapping[str, np.ndarray],
) -> np.ndarray:
    """Append interpretable FN/FP prototype affinities and contrasts."""
    fuzzy = np.asarray(fuzzy, dtype=float)
    extra = []
    for gate in ("fn", "fp"):
        error = np.asarray(prototypes[f"{gate}_error"], dtype=float)
        correct = np.asarray(prototypes[f"{gate}_correct"], dtype=float)
        if error.shape != (fuzzy.shape[1],) or correct.shape != (fuzzy.shape[1],):
            raise ValueError("prototype dimension mismatch")
        error_affinity = np.exp(-np.mean(np.abs(fuzzy - error), axis=1))
        correct_affinity = np.exp(-np.mean(np.abs(fuzzy - correct), axis=1))
        extra.extend((error_affinity, correct_affinity, error_affinity - correct_affinity))
    augmented = np.column_stack((fuzzy, *extra))
    if not np.all(np.isfinite(augmented)):
        raise ValueError("non-finite prototype representation")
    return augmented


def project_error_balanced_weights(
    projects: Sequence[str], error_labels: np.ndarray, positive_mass: float
) -> Tuple[np.ndarray, List[Dict[str, float]]]:
    """Give every project equal loss mass and balance error/correct within it."""
    if len(projects) != len(error_labels) or not 0.0 < positive_mass < 1.0:
        raise ValueError("invalid project/error inputs")
    unique = sorted(set(projects))
    if not unique:
        raise ValueError("no projects")
    weights = np.zeros(len(error_labels), dtype=float)
    project_array = np.asarray(projects, dtype=object)
    per_project = len(error_labels) / len(unique)
    audit: List[Dict[str, float]] = []
    for project in unique:
        mask = project_array == project
        positive = mask & (error_labels == 1)
        negative = mask & (error_labels == 0)
        n_pos, n_neg = int(positive.sum()), int(negative.sum())
        if n_pos and n_neg:
            pos_mass, neg_mass = per_project * positive_mass, per_project * (1.0 - positive_mass)
        elif n_pos:
            pos_mass, neg_mass = per_project, 0.0
        elif n_neg:
            pos_mass, neg_mass = 0.0, per_project
        else:
            raise AssertionError(project)
        if n_pos:
            weights[positive] = pos_mass / n_pos
        if n_neg:
            weights[negative] = neg_mass / n_neg
        audit.append({
            "project": project, "positive_rows": n_pos, "negative_rows": n_neg,
            "positive_mass": float(weights[positive].sum()),
            "negative_mass": float(weights[negative].sum()),
            "total_mass": float(weights[mask].sum()),
        })
    if np.any(weights <= 0) or not np.all(np.isfinite(weights)):
        raise ValueError("invalid sample weights")
    return weights, audit


def correction_matrix(
    rows: Sequence[Mapping[str, str]], anchor_scores: np.ndarray,
    feature_fields: Sequence[str] = FEATURE_FIELDS,
) -> np.ndarray:
    if tuple(feature_fields) == tuple(FEATURE_FIELDS):
        base, _ = rows_to_arrays(rows)
    else:
        base = np.asarray(
            [[float(row[field]) for field in feature_fields] for row in rows],
            dtype=float,
        )
    original = np.asarray([float(row["original-prediction-prob"]) for row in rows])
    anchor_scores = np.asarray(anchor_scores, dtype=float)
    return np.column_stack((
        base, anchor_scores, np.abs(anchor_scores - 0.5), anchor_scores - original,
    ))


def fit_anchor_scores(
    train_rows: Sequence[Mapping[str, str]], test_rows: Sequence[Mapping[str, str]],
    c_value: float, random_state: int,
) -> Tuple[np.ndarray, QuantileFuzzifier, LogisticRegression]:
    x_train, y_train = rows_to_arrays(train_rows)
    x_test, _ = rows_to_arrays(test_rows)
    fuzzifier = QuantileFuzzifier("quantile3", random_state).fit(
        x_train, FEATURE_FIELDS, y_train
    )
    fuzzy_train = fuzzifier.transform(x_train).reshape(len(x_train), -1)
    fuzzy_test = fuzzifier.transform(x_test).reshape(len(x_test), -1)
    model = LogisticRegression(
        C=c_value, class_weight="balanced", solver="liblinear", max_iter=400,
        random_state=random_state,
    )
    model.fit(fuzzy_train, y_train)
    learned = model.predict_proba(fuzzy_test)[:, 1]
    original = np.asarray([float(row["original-prediction-prob"]) for row in test_rows])
    return np.clip(0.5 * original + 0.5 * learned, 0.0, 1.0), fuzzifier, model


def cross_fitted_anchor_scores(
    rows_by_project: Mapping[str, Sequence[Mapping[str, str]]], random_state: int,
    max_workers: int = 3,
) -> Tuple[List[Mapping[str, str]], np.ndarray, List[Dict[str, str]]]:
    """Produce out-of-project anchor scores for every correction-training row."""
    ordered_rows: List[Mapping[str, str]] = []
    ordered_scores: List[float] = []
    audits: List[Dict[str, str]] = []
    projects = sorted(rows_by_project)
    def fit_one(item):
        index, validation = item
        fit_projects = [project for project in projects if project != validation]
        train = [row for project in fit_projects for row in rows_by_project[project]]
        test = list(rows_by_project[validation])
        scores, _fuzzifier, _model = fit_anchor_scores(
            train, test, 0.10, random_state + index
        )
        return test, scores, {
            "validation_project": validation,
            "fit_projects": ";".join(fit_projects),
            "fit_rows": str(len(train)), "validation_rows": str(len(test)),
        }
    with ThreadPoolExecutor(max_workers=min(max_workers, len(projects))) as executor:
        fitted = list(executor.map(fit_one, enumerate(projects, start=1)))
    for test, scores, audit in fitted:
        ordered_rows.extend(test); ordered_scores.extend(scores.tolist()); audits.append(audit)
    return ordered_rows, np.asarray(ordered_scores), audits


def fit_error_gates(
    train_rows: Sequence[Mapping[str, str]], anchor_scores: np.ndarray,
    train_projects: Sequence[str], c_value: float, expert: str, random_state: int,
    feature_fields: Sequence[str] = FEATURE_FIELDS,
):
    if expert not in EXPERT_ERROR_MASS:
        raise ValueError(expert)
    fuzzifier, fuzzy, labels, anchor_positive = prepare_error_features(
        train_rows, anchor_scores, random_state, feature_fields
    )
    models, audits = fit_error_gate_models(
        fuzzy, labels, anchor_positive, train_projects, c_value, expert, random_state
    )
    return fuzzifier, models, audits


def prepare_error_features(
    train_rows, anchor_scores, random_state, feature_fields: Sequence[str] = FEATURE_FIELDS
):
    x = correction_matrix(train_rows, anchor_scores, feature_fields)
    labels = np.asarray([str(row["file_label"]).lower() in {"1", "true", "yes", "buggy", "defective"} for row in train_rows], dtype=int)
    correction_fields = tuple(feature_fields) + (
        "anchor-score", "anchor-margin", "anchor-original-gap",
    )
    fuzzifier = QuantileFuzzifier("quantile3", random_state).fit(x, correction_fields, labels)
    fuzzy = fuzzifier.transform(x).reshape(len(x), -1)
    return fuzzifier, fuzzy, labels, np.asarray(anchor_scores) >= 0.5


def fit_error_gate_models(
    fuzzy, labels, anchor_positive, train_projects, c_value, expert, random_state
):
    if expert not in EXPERT_ERROR_MASS:
        raise ValueError(expert)
    models = {}; audits = []
    for gate, mask, error, mass in (
        ("fn", ~anchor_positive, labels, EXPERT_ERROR_MASS[expert][0]),
        ("fp", anchor_positive, 1 - labels, EXPERT_ERROR_MASS[expert][1]),
    ):
        gate_y = error[mask]
        if len(np.unique(gate_y)) != 2:
            raise ValueError(f"{gate} gate lacks both classes")
        gate_projects = np.asarray(train_projects, dtype=object)[mask].tolist()
        weights, weight_audit = project_error_balanced_weights(gate_projects, gate_y, mass)
        model = LogisticRegression(
            C=c_value, class_weight=None, solver="liblinear", max_iter=400,
            random_state=random_state + (1 if gate == "fn" else 2),
        )
        model.fit(fuzzy[mask], gate_y, sample_weight=weights)
        models[gate] = model
        for row in weight_audit:
            audits.append({"gate": gate, "requested_error_mass": mass, **row})
    return models, audits


def corrected_decisions(
    rows: Sequence[Mapping[str, str]], anchor_scores: np.ndarray, fuzzifier,
    models, gate_threshold: float, margin_band: float,
    feature_fields: Sequence[str] = FEATURE_FIELDS,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = correction_matrix(rows, anchor_scores, feature_fields)
    fuzzy = fuzzifier.transform(x).reshape(len(x), -1)
    fn_probability = models["fn"].predict_proba(fuzzy)[:, 1]
    fp_probability = models["fp"].predict_proba(fuzzy)[:, 1]
    anchor = np.asarray(anchor_scores) >= 0.5
    near = np.abs(np.asarray(anchor_scores) - 0.5) <= margin_band
    result = anchor.copy()
    result[(~anchor) & near & (fn_probability >= gate_threshold)] = True
    result[anchor & near & (fp_probability >= gate_threshold)] = False
    return result, fn_probability, fp_probability
