"""Line-level AIFR rule training and scoring."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from .fuzzifier import QuantileFuzzifier
from .io_utils import clamp, to_float
from .line_data_protocol import line_rows_to_arrays
from .rule import FuzzyRule, matching_degree
from .rule_generator import generate_stable_rules
from .rule_pruner import evaluate_rules_on_train, prune_rules
from .rule_strength import learn_domain_stable_rule_strengths, learn_rule_strengths
from .schema import EPS, LINE_FEATURE_FIELDS


def train_line_rules_for_split(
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
    balanced_consequents: bool = False,
    domain_stable: bool = False,
) -> Tuple[QuantileFuzzifier, List[FuzzyRule], List[Dict[str, Any]]]:
    train_rows = split["train_rows"]
    val_rows = split["val_rows"]
    if not train_rows or not val_rows:
        return QuantileFuzzifier(membership=membership), [], []
    x_train, y_train = line_rows_to_arrays(train_rows)
    x_val, y_val = line_rows_to_arrays(val_rows)
    fuzzifier = QuantileFuzzifier(membership=membership, random_state=random_state).fit(x_train, LINE_FEATURE_FIELDS, y_train)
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
    if balanced_consequents:
        defective = prune_rules(
            [rule for rule in rules if rule.consequent == 1],
            min_support=0.001,
            min_confidence=0.05,
            duplicate_jaccard=0.80,
            top_k=max(1, top_k // 2),
        )
        clean = prune_rules(
            [rule for rule in rules if rule.consequent == 0],
            min_support=0.001,
            min_confidence=0.05,
            duplicate_jaccard=0.80,
            top_k=max(1, top_k - len(defective)),
        )
        rules = defective + clean
        for index, rule in enumerate(rules, start=1):
            rule.rule_id = index
    else:
        rules = prune_rules(
            rules,
            min_support=0.001,
            min_confidence=0.05,
            duplicate_jaccard=0.80,
            top_k=top_k,
        )
    fuzzy_val = fuzzifier.transform(x_val)
    if domain_stable:
        rules = learn_domain_stable_rule_strengths(
            rules,
            fuzzy_val,
            y_val,
            [row.get("relative_csv", "") for row in val_rows],
            fuzzifier.term_to_index,
        )
        for index, rule in enumerate(rules, start=1):
            rule.rule_id = index
    else:
        learn_rule_strengths(rules, fuzzy_val, y_val, fuzzifier.term_to_index)
    return fuzzifier, rules, fuzzifier.boundary_records(split["relative_csv"])


def base_line_value(row: Dict[str, Any], base_line_score: str) -> float:
    base = to_float(row.get("base-risk-normalized", 0.0))
    fuzzy = to_float(row.get("fuzzy-score", 0.0))
    if base_line_score in {"base-risk-normalized", "original-line"}:
        return base
    if base_line_score == "fuzzy-score":
        return fuzzy
    if base_line_score == "max_base_fuzzy":
        return max(base, fuzzy)
    raise ValueError(f"Unknown base_line_score: {base_line_score}")


def score_line_rows_with_rules(
    rows: Sequence[Dict[str, str]],
    rules: Sequence[FuzzyRule],
    fuzzifier: QuantileFuzzifier,
    *,
    line_lambda: float,
    base_line_score: str,
    defective_rule_weight: float,
    clean_rule_weight: float,
    clean_cap: float,
    clean_margin: float = 0.10,
) -> List[Dict[str, Any]]:
    if not rows:
        return []
    x, _y = line_rows_to_arrays(rows)
    fuzzy_x = fuzzifier.transform(x)
    defective = np.zeros(len(rows), dtype=float)
    clean = np.zeros(len(rows), dtype=float)
    hit_count = np.zeros(len(rows), dtype=int)
    for rule in rules:
        match = matching_degree(rule, fuzzy_x, fuzzifier.term_to_index)
        contribution = match * max(rule.score, EPS) * max(rule.rule_strength, 0.0) * max(rule.confidence, EPS)
        hit_count[match > 0.0] += 1
        if rule.consequent == 1:
            defective += defective_rule_weight * contribution
        else:
            clean += clean_rule_weight * contribution

    scored: List[Dict[str, Any]] = []
    total = defective + clean
    for idx, row in enumerate(rows):
        fallback = to_float(row.get("fuzzy-score", row.get("base-risk-normalized", 0.0)))
        if total[idx] > EPS:
            aifr_score = float(defective[idx] / total[idx])
        else:
            aifr_score = fallback
        base_score = base_line_value(row, base_line_score)
        final = clamp((1.0 - line_lambda) * base_score + line_lambda * aifr_score)
        if clean[idx] - defective[idx] >= clean_margin:
            final = min(final, clean_cap)
        scored.append(
            {
                **row,
                "aifr_line_score": clamp(aifr_score),
                "line_defective_evidence": float(defective[idx]),
                "line_clean_evidence": float(clean[idx]),
                "line_rule_hit_count": int(hit_count[idx]),
                "final_line_score": clamp(final),
                "line_method": "aifr_rules",
            }
        )
    return scored
