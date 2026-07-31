"""Target-balanced fuzzy-logistic views with source-linked file features."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Dict, Mapping, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression

from .file_mcc_expert import EXPERT_POSITIVE_MASS, project_class_balanced_weights
from .file_source_features import SOURCE_LINKED_FILE_FIELDS
from .fuzzifier import QuantileFuzzifier
from .io_utils import to_float, truthy_label
from .schema import FEATURE_FIELDS


SOURCE_ONLY_FIELDS = SOURCE_LINKED_FILE_FIELDS[:13]
DEPENDENCY_ONLY_FIELDS = SOURCE_LINKED_FILE_FIELDS[13:]
ROBUST_SOURCE_FIELDS = [
    field for field in SOURCE_LINKED_FILE_FIELDS
    if field not in {"source-code-density", "dependency-risk-max"}
]
ALL_SOURCE_MODEL_FIELDS = [*FEATURE_FIELDS, *SOURCE_LINKED_FILE_FIELDS]
VIEW_FIELDS = {
    "base_control": list(FEATURE_FIELDS),
    "source_augmented": [*FEATURE_FIELDS, *SOURCE_ONLY_FIELDS],
    "dependency_augmented": [*FEATURE_FIELDS, *DEPENDENCY_ONLY_FIELDS],
    "source_dependency_full": list(ALL_SOURCE_MODEL_FIELDS),
    "source_dependency_robust": [*FEATURE_FIELDS, *ROBUST_SOURCE_FIELDS],
}
C_VALUES = (0.03, 0.10, 0.30, 1.00)
BLEND_VALUES = (0.30, 0.50, 0.70)


@dataclass(frozen=True)
class SourceExpertConfig:
    view: str
    expert: str
    c_value: float
    blend: float

    @property
    def candidate_id(self) -> str:
        return (
            f"file_v511_source_{self.view}_{self.expert}_q3"
            f"_c{self.c_value:.2f}_l{self.blend:.2f}"
        )


def source_configs() -> list[SourceExpertConfig]:
    return [
        SourceExpertConfig(view, expert, c_value, blend)
        for view in VIEW_FIELDS
        for expert in EXPERT_POSITIVE_MASS
        for c_value in C_VALUES
        for blend in BLEND_VALUES
    ]


def augment_cross_rows(
    meta_rows: Sequence[Dict[str, str]],
    feature_rows: Sequence[Mapping[str, str]],
) -> list[Dict[str, str]]:
    features = {
        (row["relative_csv"], row["filename"]): row for row in feature_rows
    }
    output: list[Dict[str, str]] = []
    for row in meta_rows:
        if row.get("scope") != "cross-release":
            continue
        key = (row["relative_csv"], row["filename"])
        source = features.get(key)
        if source is None:
            raise KeyError(f"Missing source feature row: {key}")
        output.append({
            **row,
            **{field: source[field] for field in SOURCE_LINKED_FILE_FIELDS},
        })
    if len(output) != len(features):
        raise ValueError(
            f"Cross meta/source row mismatch: meta={len(output)}, source={len(features)}"
        )
    return output


def source_arrays(rows: Sequence[Mapping[str, str]]) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray([
        [to_float(row[field]) for field in ALL_SOURCE_MODEL_FIELDS]
        for row in rows
    ], dtype=np.float32)
    y = np.asarray([
        1 if truthy_label(row["file_label"]) else 0 for row in rows
    ], dtype=np.int32)
    return x, y


def fit_source_views(
    train_rows: Sequence[Dict[str, str]],
    evaluation_rows: Sequence[Dict[str, str]],
    training_targets: Sequence[str],
    membership_seed: int,
    model_seed_base: int,
    workers: int = 4,
) -> tuple[
    Dict[tuple[str, str, float], np.ndarray],
    list[Dict[str, str]],
    list[Dict[str, str]],
    QuantileFuzzifier,
]:
    """Fit all views with one train-only fuzzifier and sample weights only."""
    x_train, y_train = source_arrays(train_rows)
    x_eval, _ = source_arrays(evaluation_rows)
    fuzzifier = QuantileFuzzifier("quantile3", membership_seed).fit(
        x_train, ALL_SOURCE_MODEL_FIELDS, y_train
    )
    fuzzy_train = fuzzifier.transform(x_train).reshape(
        len(train_rows), len(ALL_SOURCE_MODEL_FIELDS), -1
    ).astype(np.float32, copy=False)
    fuzzy_eval = fuzzifier.transform(x_eval).reshape(
        len(evaluation_rows), len(ALL_SOURCE_MODEL_FIELDS), -1
    ).astype(np.float32, copy=False)
    index_by_field = {field: index for index, field in enumerate(ALL_SOURCE_MODEL_FIELDS)}
    probabilities: Dict[tuple[str, str, float], np.ndarray] = {}
    weight_audit: list[Dict[str, str]] = []
    coefficient_audit: list[Dict[str, str]] = []
    specs = [
        (expert, c_value)
        for expert in EXPERT_POSITIVE_MASS
        for c_value in C_VALUES
    ]
    for view_index, (view, fields) in enumerate(VIEW_FIELDS.items(), start=1):
        indices = [index_by_field[field] for field in fields]
        view_train = fuzzy_train[:, indices, :].reshape(len(train_rows), -1)
        view_eval = fuzzy_eval[:, indices, :].reshape(len(evaluation_rows), -1)

        def fit_one(item):
            spec_index, (expert, c_value) = item
            positive_mass = EXPERT_POSITIVE_MASS[expert]
            weights, project_audit = project_class_balanced_weights(
                training_targets, y_train, positive_mass
            )
            seed = model_seed_base + view_index * 100 + spec_index
            model = LogisticRegression(
                C=c_value,
                class_weight=None,
                max_iter=400,
                solver="liblinear",
                random_state=seed,
            )
            model.fit(view_train, y_train, sample_weight=weights)
            probability = model.predict_proba(view_eval)[:, 1]
            flat = model.coef_.reshape(-1)
            names = [
                (field, term)
                for field in fields
                for term in fuzzifier.terms
            ]
            order = np.argsort(np.abs(flat))[::-1][:20]
            coefficients = [{
                "view": view,
                "expert": expert,
                "C": f"{c_value:.2f}",
                "feature": names[index][0],
                "fuzzy_term": names[index][1],
                "coefficient": f"{float(flat[index]):.10f}",
                "direction": "DEFECTIVE" if flat[index] > 0 else "CLEAN",
                "absolute_rank": str(rank),
                "model_seed": str(seed),
            } for rank, index in enumerate(order, start=1)]
            audits = [{
                "view": view,
                "expert": expert,
                "C": f"{c_value:.2f}",
                "training_project": row["training_project"],
                "positive_rows": row["positive_rows"],
                "negative_rows": row["negative_rows"],
                "total_weight_mass": row["total_weight_mass"],
                "positive_weight_mass": row["positive_weight_mass"],
                "negative_weight_mass": row["negative_weight_mass"],
                "expected_project_mass": row["expected_project_mass"],
                "sample_weight_only": "True",
                "class_weight": "None",
                "model_seed": str(seed),
                "membership_seed": str(membership_seed),
            } for row in project_audit]
            return expert, c_value, probability, audits, coefficients

        with ThreadPoolExecutor(max_workers=workers) as executor:
            fitted = list(executor.map(fit_one, enumerate(specs, start=1)))
        for expert, c_value, probability, audits, coefficients in fitted:
            probabilities[(view, expert, c_value)] = probability
            weight_audit.extend(audits)
            coefficient_audit.extend(coefficients)
        del view_train, view_eval
    return probabilities, weight_audit, coefficient_audit, fuzzifier
