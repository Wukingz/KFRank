"""Fuzzy rule data structures and matching utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

@dataclass(frozen=True)
class RuleCondition:
    feature_index: int
    feature_name: str
    term: str

    def key(self) -> Tuple[int, str]:
        return self.feature_index, self.term.upper()

    def text(self) -> str:
        return f"{self.feature_name} is {self.term.upper()}"


@dataclass
class FuzzyRule:
    conditions: List[RuleCondition]
    consequent: int
    stability: float = 0.0
    source_tree_count: int = 0
    support: float = 0.0
    confidence: float = 0.0
    target_coverage: float = 0.0
    false_alarm_rate: float = 0.0
    recall_gain: float = 0.0
    score: float = 0.0
    rule_strength: float = 1.0
    val_support: float = 0.0
    val_precision: float = 0.0
    val_false_hit_rate: float = 0.0
    rule_id: int = 0

    @property
    def rule_length(self) -> int:
        return len(self.conditions)

    def condition_key(self) -> Tuple[Tuple[int, str], ...]:
        return tuple(sorted(condition.key() for condition in self.conditions))

    def canonical_key(self) -> Tuple[int, Tuple[Tuple[int, str], ...]]:
        return self.consequent, self.condition_key()

    def condition_text(self) -> str:
        return " AND ".join(condition.text() for condition in self.conditions)

def matching_degree(rule: FuzzyRule, fuzzy_x: np.ndarray, term_to_index: Dict[str, int]) -> np.ndarray:
    if not rule.conditions:
        return np.zeros(fuzzy_x.shape[0], dtype=float)
    degrees = [
        fuzzy_x[:, condition.feature_index, term_to_index[condition.term.upper()]]
        for condition in rule.conditions
    ]
    return np.min(np.vstack(degrees), axis=0)


def jaccard(left: FuzzyRule, right: FuzzyRule) -> float:
    left_key = set(left.condition_key())
    right_key = set(right.condition_key())
    if not left_key and not right_key:
        return 1.0
    return len(left_key & right_key) / max(len(left_key | right_key), 1)

