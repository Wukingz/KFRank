"""Tree and stable-forest fuzzy rule generation."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from .fuzzifier import QuantileFuzzifier
from .rule import FuzzyRule, RuleCondition

def extract_rules_from_tree(
    tree: DecisionTreeClassifier,
    fuzzifier: QuantileFuzzifier,
    *,
    min_rule_length: int,
    max_rule_length: int,
    include_clean_rules: bool,
) -> List[FuzzyRule]:
    tree_ = tree.tree_
    classes = [int(item) for item in tree.classes_]
    rules: List[FuzzyRule] = []

    def walk(node_id: int, path: List[Tuple[int, str, float]]) -> None:
        left = tree_.children_left[node_id]
        right = tree_.children_right[node_id]
        if left == right:
            values = tree_.value[node_id][0]
            predicted_class = int(classes[int(np.argmax(values))])
            if predicted_class == 0 and not include_clean_rules:
                return
            conditions = path_to_conditions(path, fuzzifier)
            if min_rule_length <= len(conditions) <= max_rule_length:
                rules.append(FuzzyRule(conditions=conditions, consequent=predicted_class))
            return
        feature_idx = int(tree_.feature[node_id])
        threshold = float(tree_.threshold[node_id])
        walk(left, [*path, (feature_idx, "<=", threshold)])
        walk(right, [*path, (feature_idx, ">", threshold)])

    walk(0, [])
    return rules


def path_to_conditions(path: Sequence[Tuple[int, str, float]], fuzzifier: QuantileFuzzifier) -> List[RuleCondition]:
    by_feature: Dict[int, str] = {}
    for feature_idx, operator, threshold in path:
        by_feature[feature_idx] = fuzzifier.term_for_threshold(feature_idx, operator, threshold)
    feature_names = fuzzifier.feature_names
    return [
        RuleCondition(feature_index=feature_idx, feature_name=feature_names[feature_idx], term=term)
        for feature_idx, term in sorted(by_feature.items())
    ]


def generate_stable_rules(
    x: np.ndarray,
    y: np.ndarray,
    fuzzifier: QuantileFuzzifier,
    *,
    n_bootstrap: int,
    n_estimators: int,
    max_depth: int,
    min_samples_leaf: int,
    min_rule_length: int,
    max_rule_length: int,
    include_clean_rules: bool,
    stability_threshold: float,
    random_state: int,
) -> List[FuzzyRule]:
    if len(np.unique(y)) < 2:
        return []
    rng = np.random.default_rng(random_state)
    stats: Dict[Tuple[int, Tuple[Tuple[int, str], ...]], Dict[str, Any]] = {}
    n_bootstrap = max(1, int(n_bootstrap))
    for bootstrap_idx in range(n_bootstrap):
        sample_idx = rng.choice(np.arange(x.shape[0]), size=x.shape[0], replace=True)
        forest = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            class_weight="balanced",
            n_jobs=1,
            random_state=random_state + 1009 * (bootstrap_idx + 1),
        )
        forest.fit(x[sample_idx], y[sample_idx])
        seen_in_bootstrap: set[Tuple[int, Tuple[Tuple[int, str], ...]]] = set()
        for tree in forest.estimators_:
            for rule in extract_rules_from_tree(
                tree,
                fuzzifier,
                min_rule_length=min_rule_length,
                max_rule_length=max_rule_length,
                include_clean_rules=include_clean_rules,
            ):
                key = rule.canonical_key()
                if key not in stats:
                    stats[key] = {"rule": rule, "occurrence": 0, "tree_count": 0}
                stats[key]["tree_count"] += 1
                seen_in_bootstrap.add(key)
        for key in seen_in_bootstrap:
            stats[key]["occurrence"] += 1

    stable_rules: List[FuzzyRule] = []
    for item in stats.values():
        rule = item["rule"]
        stability = float(item["occurrence"] / n_bootstrap)
        if stability >= stability_threshold:
            rule.stability = stability
            rule.source_tree_count = int(item["tree_count"])
            stable_rules.append(rule)
    return stable_rules

