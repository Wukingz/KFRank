"""File-level AIFR scoring and training orchestration."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from .data_protocol import rows_to_arrays
from .fuzzifier import QuantileFuzzifier
from .io_utils import clamp, to_float
from .rule import FuzzyRule, matching_degree
from .rule_generator import generate_stable_rules
from .rule_pruner import evaluate_rules_on_train, prune_rules
from .rule_strength import learn_rule_strengths
from .schema import EPS, FEATURE_FIELDS

def score_rows_with_rules(
    rows: Sequence[Dict[str, str]],
    rules: Sequence[FuzzyRule],
    fuzzifier: QuantileFuzzifier,
) -> List[Dict[str, Any]]:
    x, _y = rows_to_arrays(rows)
    fuzzy_x = fuzzifier.transform(x)
    defective = np.zeros(len(rows), dtype=float)
    clean = np.zeros(len(rows), dtype=float)
    hit_count = np.zeros(len(rows), dtype=int)
    for rule in rules:
        match = matching_degree(rule, fuzzy_x, fuzzifier.term_to_index)
        contribution = match * max(rule.score, EPS) * max(rule.rule_strength, 0.0) * max(rule.confidence, EPS)
        active = match > 0.0
        hit_count[active] += 1
        if rule.consequent == 1:
            defective += contribution
        else:
            clean += contribution
    total = defective + clean
    scored: List[Dict[str, Any]] = []
    for idx, row in enumerate(rows):
        original = to_float(row["original-prediction-prob"])
        if total[idx] > EPS:
            aifr = float(defective[idx] / total[idx])
        else:
            aifr = original
        scored.append(
            {
                **row,
                "aifr_file_score": clamp(aifr),
                "aifr_rule_hit_count": int(hit_count[idx]),
                "aifr_defective_evidence": float(defective[idx]),
                "aifr_clean_evidence": float(clean[idx]),
            }
        )
    return scored


def train_rules_for_split(
    split: Dict[str, Any],
    *,
    membership: str,
    stability_threshold: float,
    top_k: int,
    n_bootstrap: int,
    n_estimators: int,
    max_depth: int,
    min_samples_leaf: int,
    random_state: int,
) -> Tuple[QuantileFuzzifier, List[FuzzyRule], List[Dict[str, Any]]]:
    train_rows = split["train_rows"]
    val_rows = split["val_rows"]
    if not train_rows or not val_rows:
        return QuantileFuzzifier(membership=membership), [], []
    x_train, y_train = rows_to_arrays(train_rows)
    x_val, y_val = rows_to_arrays(val_rows)
    fuzzifier = QuantileFuzzifier(membership=membership, random_state=random_state).fit(x_train, FEATURE_FIELDS, y_train)
    fuzzy_train = fuzzifier.transform(x_train)
    rules = generate_stable_rules(
        x_train,
        y_train,
        fuzzifier,
        n_bootstrap=n_bootstrap,
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        min_rule_length=1,
        max_rule_length=4,
        include_clean_rules=True,
        stability_threshold=stability_threshold,
        random_state=random_state,
    )
    evaluate_rules_on_train(rules, fuzzy_train, y_train)
    rules = prune_rules(
        rules,
        min_support=0.005,
        min_confidence=0.30,
        duplicate_jaccard=0.80,
        top_k=top_k,
    )
    learn_rule_strengths(rules, fuzzifier.transform(x_val), y_val, fuzzifier.term_to_index)
    return fuzzifier, rules, fuzzifier.boundary_records(split["relative_csv"])

