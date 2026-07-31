"""Validation-based fuzzy rule strength learning."""

from __future__ import annotations

import math
from collections import defaultdict
from statistics import median
from typing import Dict, List, Sequence

import numpy as np

from .io_utils import clamp
from .rule import FuzzyRule, matching_degree
from .schema import EPS

def learn_rule_strengths(rules: Sequence[FuzzyRule], fuzzy_val: np.ndarray, y_val: np.ndarray, term_to_index: Dict[str, int]) -> None:
    n_samples = max(len(y_val), 1)
    n_defective = max(int(np.sum(y_val == 1)), 1)
    n_clean = max(int(np.sum(y_val == 0)), 1)
    for rule in rules:
        match = matching_degree(rule, fuzzy_val, term_to_index)
        total = float(np.sum(match))
        defective_hit = float(np.sum(match[y_val == 1]))
        clean_hit = float(np.sum(match[y_val == 0]))
        rule.val_support = total / n_samples
        if rule.consequent == 1:
            precision = defective_hit / max(total, EPS)
            false_hit_rate = clean_hit / n_clean
        else:
            precision = clean_hit / max(total, EPS)
            false_hit_rate = defective_hit / n_defective
        raw = precision * math.log1p(rule.val_support) * max(0.0, 1.0 - false_hit_rate)
        clipped = clamp(raw, 0.25, 2.0)
        rule.rule_strength = 0.5 * clipped + 0.5 * 1.0
        rule.val_precision = precision
        rule.val_false_hit_rate = false_hit_rate


def learn_domain_stable_rule_strengths(
    rules: Sequence[FuzzyRule],
    fuzzy_val: np.ndarray,
    y_val: np.ndarray,
    groups: Sequence[str],
    term_to_index: Dict[str, int],
    *,
    min_consistency: float = 0.60,
    min_normalized_gain: float = 0.02,
    min_group_support: float = 0.001,
) -> List[FuzzyRule]:
    """Learn class-prior-corrected strengths and reject direction-unstable rules."""
    if len(groups) != len(y_val):
        raise ValueError("groups and validation labels must have equal length")
    group_indices: Dict[str, List[int]] = defaultdict(list)
    for index, group in enumerate(groups):
        group_indices[str(group)].append(index)

    stable: List[FuzzyRule] = []
    for rule in rules:
        match = matching_degree(rule, fuzzy_val, term_to_index)
        gains: List[float] = []
        supports: List[float] = []
        precisions: List[float] = []
        for indices in group_indices.values():
            index_array = np.asarray(indices, dtype=int)
            labels = y_val[index_array]
            target = (labels == rule.consequent).astype(float)
            target_count = float(np.sum(target))
            if target_count <= 0.0:
                continue
            group_match = match[index_array]
            support = float(np.sum(group_match)) / max(len(indices), 1)
            if support < min_group_support:
                continue
            total = float(np.sum(group_match))
            precision = float(np.sum(group_match * target)) / max(total, EPS)
            prevalence = target_count / max(len(indices), 1)
            normalized_gain = (precision - prevalence) / max(1.0 - prevalence, EPS)
            gains.append(normalized_gain)
            supports.append(support)
            precisions.append(precision)
        if not gains:
            continue
        consistency = sum(gain > 0.0 for gain in gains) / len(gains)
        median_gain = median(gains)
        if consistency < min_consistency or median_gain < min_normalized_gain:
            continue
        mean_support = sum(supports) / len(supports)
        stable_signal = clamp(consistency * max(median_gain, 0.0), 0.0, 1.0)
        support_factor = clamp(np.sqrt(mean_support / 0.10), 0.25, 1.0)
        rule.rule_strength = clamp(0.25 + 1.75 * stable_signal * support_factor, 0.25, 2.0)
        rule.val_support = mean_support
        rule.val_precision = sum(precisions) / len(precisions)
        rule.val_false_hit_rate = 1.0 - consistency
        stable.append(rule)
    return stable

