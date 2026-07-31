"""Project-balanced fuzzy pairwise ranker for line-level defect localization.

The ranker does not retrain the underlying LineCodeGSeq model.  It learns a
secondary linear ranking utility from fuzzy memberships of frozen line and
source/dependency features.  Training pairs are constructed only inside buggy
files: a defective line should outrank hard non-defective lines from the same
file.  Pair and membership fitting can therefore be outer-target excluded.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
from sklearn.linear_model import SGDClassifier

from .fuzzifier import QuantileFuzzifier
from .io_utils import clamp, fmt, read_csv_rows, to_float, truthy_label, write_csv
from .line_dependency_features import DEPENDENCY_MODEL_FIELDS, dependency_model_rows
from .structural_line_features import STRUCTURAL_MODEL_FIELDS
from .target_safe_optimizer import _cross_prediction_paths


VIEW_FIELDS = {
    "structural": tuple(STRUCTURAL_MODEL_FIELDS),
    "dependency": tuple(DEPENDENCY_MODEL_FIELDS),
}
PAIR_ALPHAS = (1e-5, 1e-4, 1e-3)
RANK_LAMBDAS = (0.05, 0.10, 0.20, 0.30, 0.40)


def rank_percentile(values: Sequence[float]) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    order = np.argsort(-values, kind="stable")
    ranked = np.empty(len(values), dtype=np.float64)
    ranked[order] = 1.0 - np.arange(len(values)) / max(len(values) - 1, 1)
    return ranked


def build_pair_index(
    prediction_root: Path,
    cache_path: Path,
    negatives_per_positive: int = 3,
) -> List[Dict[str, str]]:
    """Build compact endpoints into the existing deterministic v5.9 hard cache.

    The global row indexes exactly follow ``build_dependency_hard_sample``.
    Diverse negatives comprise the highest frozen-risk false positive, the
    closest fuzzy-score competitor, and the strongest dependency-diffusion
    competitor.  Remaining hard negatives fill any duplicate slots.
    """
    if cache_path.exists():
        return read_csv_rows(cache_path)
    output: List[Dict[str, str]] = []
    global_row = 0
    paths = _cross_prediction_paths(prediction_root)
    for path_index, path in enumerate(paths, start=1):
        rows = read_csv_rows(path)
        relative = path.relative_to(prediction_root).as_posix()
        by_file: Dict[str, List[Dict[str, str]]] = defaultdict(list)
        for row in rows:
            by_file[row.get("filename", "")].append(row)
        release_pairs = 0
        for filename, file_rows in by_file.items():
            model_rows = dependency_model_rows(file_rows)
            positives = [
                index for index, row in enumerate(file_rows)
                if truthy_label(row.get("line-level-ground-truth", ""))
            ]
            if not positives:
                continue
            positive_set = set(positives)
            negatives = [index for index in range(len(file_rows)) if index not in positive_set]
            negatives.sort(
                key=lambda index: max(
                    model_rows[index]["base-risk-normalized"],
                    model_rows[index]["fuzzy-score"],
                    model_rows[index]["local-risk-peak-score"],
                ),
                reverse=True,
            )
            selected_negatives = negatives[: max(20, 20 * len(positives))]
            selected = [*positives, *selected_negatives]
            hard_index = {line_index: global_row + offset for offset, line_index in enumerate(selected)}
            eligible_file = (
                truthy_label(file_rows[0].get("file-level-ground-truth", ""))
                and to_float(file_rows[0].get("original-prediction-prob", file_rows[0].get("prediction-prob", "0"))) >= 0.5
            )
            for positive in positives if eligible_file else []:
                if not selected_negatives:
                    continue
                fuzzy_value = model_rows[positive]["fuzzy-score"]
                proposed = [
                    selected_negatives[0],
                    min(selected_negatives, key=lambda index: abs(model_rows[index]["fuzzy-score"] - fuzzy_value)),
                    max(selected_negatives, key=lambda index: model_rows[index]["dependency-diffusion-score"]),
                ]
                chosen: List[int] = []
                for index in [*proposed, *selected_negatives]:
                    if index not in chosen:
                        chosen.append(index)
                    if len(chosen) >= negatives_per_positive:
                        break
                for negative in chosen:
                    output.append({
                        "relative_csv": relative,
                        "test": file_rows[positive].get("test", ""),
                        "filename": filename,
                        "positive_hard_row": str(hard_index[positive]),
                        "negative_hard_row": str(hard_index[negative]),
                        "positive_line_number": file_rows[positive].get("line-number", ""),
                        "negative_line_number": file_rows[negative].get("line-number", ""),
                        "pair_policy": "top_false_positive;closest_fuzzy;max_dependency_diffusion",
                    })
                    release_pairs += 1
            global_row += len(selected)
        print(f"[v5.12 pair index {path_index}/{len(paths)}] {relative}: pairs={release_pairs}, hard_rows={global_row}")
    fields = [
        "relative_csv", "test", "filename", "positive_hard_row", "negative_hard_row",
        "positive_line_number", "negative_line_number", "pair_policy",
    ]
    write_csv(cache_path, fields, output)
    return output


def project_release_balanced_pair_weights(
    pair_projects: Sequence[str],
    pair_releases: Sequence[str],
) -> Tuple[np.ndarray, List[Dict[str, str]]]:
    """Equalize project mass, then release mass, then pairs within a release."""
    if len(pair_projects) != len(pair_releases) or not pair_projects:
        raise ValueError("pair project/release arrays must be non-empty and aligned")
    projects = sorted(set(pair_projects))
    release_counts: Dict[Tuple[str, str], int] = defaultdict(int)
    releases_by_project: Dict[str, set[str]] = defaultdict(set)
    for project, release in zip(pair_projects, pair_releases):
        release_counts[(project, release)] += 1
        releases_by_project[project].add(release)
    total_pairs = len(pair_projects)
    weights = np.empty(total_pairs, dtype=np.float64)
    for index, (project, release) in enumerate(zip(pair_projects, pair_releases)):
        weights[index] = total_pairs / (
            len(projects) * len(releases_by_project[project]) * release_counts[(project, release)]
        )
    audit: List[Dict[str, str]] = []
    for project in projects:
        mask = np.asarray([item == project for item in pair_projects], dtype=bool)
        audit.append({
            "training_project": project,
            "release_count": str(len(releases_by_project[project])),
            "pair_count": str(int(mask.sum())),
            "total_weight_mass": fmt(float(weights[mask].sum())),
            "expected_project_mass": fmt(total_pairs / len(projects)),
            "sample_weight_only": "True",
            "class_weight": "None",
        })
    return weights, audit


def fit_pairwise_view(
    membership_x: np.ndarray,
    membership_y: np.ndarray,
    pair_positive_x: np.ndarray,
    pair_negative_x: np.ndarray,
    pair_weights: np.ndarray,
    fields: Sequence[str],
    membership_seed: int,
    model_seed_base: int,
) -> Tuple[QuantileFuzzifier, Dict[float, SGDClassifier], List[Dict[str, str]]]:
    """Fit fuzzy memberships and symmetric logistic pair-difference models."""
    fuzzifier = QuantileFuzzifier("quantile3", membership_seed).fit(membership_x, fields, membership_y)
    positive_fuzzy = fuzzifier.transform(pair_positive_x).reshape(len(pair_positive_x), -1).astype(np.float32)
    negative_fuzzy = fuzzifier.transform(pair_negative_x).reshape(len(pair_negative_x), -1).astype(np.float32)
    difference = positive_fuzzy - negative_fuzzy
    x_train = np.concatenate([difference, -difference], axis=0)
    y_train = np.concatenate([
        np.ones(len(difference), dtype=np.int8), np.zeros(len(difference), dtype=np.int8)
    ])
    symmetric_weights = np.concatenate([pair_weights, pair_weights]).astype(np.float64)
    models: Dict[float, SGDClassifier] = {}
    coefficient_rows: List[Dict[str, str]] = []
    fuzzy_names = [f"{field}::{membership}" for field in fields for membership in ("low", "medium", "high")]
    for alpha_index, alpha in enumerate(PAIR_ALPHAS, start=1):
        model_seed = model_seed_base + alpha_index
        model = SGDClassifier(
            loss="log_loss", penalty="l2", alpha=alpha, max_iter=2000,
            tol=1e-5, average=True, random_state=model_seed, class_weight=None,
        )
        model.fit(x_train, y_train, sample_weight=symmetric_weights)
        models[alpha] = model
        coefficients = model.coef_[0]
        top = np.argsort(-np.abs(coefficients), kind="stable")[:20]
        for rank, index in enumerate(top, start=1):
            coefficient_rows.append({
                "alpha": f"{alpha:.0e}", "model_seed": str(model_seed), "rank": str(rank),
                "fuzzy_feature": fuzzy_names[index], "coefficient": fmt(float(coefficients[index])),
                "absolute_coefficient": fmt(abs(float(coefficients[index]))),
            })
    return fuzzifier, models, coefficient_rows


def pairwise_candidate_scores(
    model_rows: Sequence[Mapping[str, float]],
    fuzzy_x: np.ndarray,
    models: Mapping[float, SGDClassifier],
    view: str,
) -> Dict[str, np.ndarray]:
    anchor = rank_percentile([row["fuzzy-score"] for row in model_rows])
    output: Dict[str, np.ndarray] = {}
    for alpha, model in models.items():
        utility_rank = rank_percentile(model.decision_function(fuzzy_x))
        for line_lambda in RANK_LAMBDAS:
            prefix = f"line_v512_pairwise_{view}_a{alpha:.0e}_l{line_lambda:.2f}"
            output[prefix + "_fusion"] = (1.0 - line_lambda) * anchor + line_lambda * utility_rank
            output[prefix + "_union"] = (
                (1.0 - line_lambda) * anchor + line_lambda * np.maximum(anchor, utility_rank)
            )
    return output


def pairwise_adaptive_candidate_scores(
    model_rows: Sequence[Mapping[str, float]],
    fuzzy_x: np.ndarray,
    models: Mapping[float, SGDClassifier],
    view: str,
) -> Dict[str, np.ndarray]:
    """Confidence/agreement-gated integration of the pairwise ranking utility.

    All gates are label-free at inference time.  Confidence is the robust
    probability spread and agreement is the rank correlation with the frozen
    fuzzy-score anchor.  Three fixed forms separate broad union, promotion-only
    correction, and conservative top-band consensus.
    """
    anchor = rank_percentile([row["fuzzy-score"] for row in model_rows])
    output: Dict[str, np.ndarray] = {}
    for alpha, model in models.items():
        probability = model.predict_proba(fuzzy_x)[:, 1]
        utility_rank = rank_percentile(probability)
        spread = float(np.quantile(probability, 0.90) - np.quantile(probability, 0.10))
        confidence = clamp(2.5 * spread)
        if len(anchor) > 1 and float(np.std(anchor)) > 1e-8 and float(np.std(utility_rank)) > 1e-8:
            correlation = float(np.corrcoef(anchor, utility_rank)[0, 1])
            if not np.isfinite(correlation):
                correlation = 0.0
        else:
            correlation = 0.0
        agreement = clamp((correlation + 1.0) / 2.0)
        for max_lambda in RANK_LAMBDAS:
            adaptive_lambda = max_lambda * (0.25 + 0.75 * confidence) * (0.50 + 0.50 * agreement)
            prefix = f"line_v513_pairwise_{view}_a{alpha:.0e}_l{max_lambda:.2f}"
            output[prefix + "_adaptive_union"] = (
                (1.0 - adaptive_lambda) * anchor
                + adaptive_lambda * np.maximum(anchor, utility_rank)
            )
            promotion = np.maximum(utility_rank - anchor, 0.0)
            output[prefix + "_agreement_promotion"] = np.clip(
                anchor + adaptive_lambda * agreement * promotion, 0.0, 1.0
            )
            consensus = np.minimum(anchor, utility_rank)
            output[prefix + "_topband_consensus"] = np.clip(
                anchor
                + adaptive_lambda
                * agreement
                * consensus
                * (1.0 - anchor)
                * (anchor >= 0.60),
                0.0,
                1.0,
            )
    return output
