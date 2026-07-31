"""Rule evaluation, pruning, and export helpers."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from .data_protocol import build_split_for_relative
from .io_utils import fmt
from .rule import FuzzyRule, jaccard, matching_degree
from .schema import EPS

def evaluate_rules_on_train(rules: Sequence[FuzzyRule], fuzzy_x: np.ndarray, y: np.ndarray) -> None:
    n_samples = max(len(y), 1)
    n_defective = max(int(np.sum(y == 1)), 1)
    n_clean = max(int(np.sum(y == 0)), 1)
    train_defect_rate = float(np.mean(y == 1)) if len(y) else 0.0
    for rule in rules:
        match = matching_degree(rule, fuzzy_x, {"LOW": 0, "MEDIUM": 1, "HIGH": 2} if fuzzy_x.shape[2] == 3 else {
            "VERY_LOW": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3, "VERY_HIGH": 4
        })
        total = float(np.sum(match))
        defective_hit = float(np.sum(match[y == 1]))
        clean_hit = float(np.sum(match[y == 0]))
        rule.support = total / n_samples
        if rule.consequent == 1:
            rule.confidence = defective_hit / max(total, EPS)
            rule.target_coverage = defective_hit / n_defective
            rule.false_alarm_rate = clean_hit / n_clean
            rule.recall_gain = rule.target_coverage - train_defect_rate
        else:
            clean_rate = 1.0 - train_defect_rate
            rule.confidence = clean_hit / max(total, EPS)
            rule.target_coverage = clean_hit / n_clean
            rule.false_alarm_rate = defective_hit / n_defective
            rule.recall_gain = rule.target_coverage - clean_rate
        length_penalty = rule.rule_length / 5.0
        rule.score = (
            rule.confidence
            + rule.target_coverage
            + rule.recall_gain
            - 0.75 * rule.false_alarm_rate
            - 0.05 * length_penalty
        )


def prune_rules(
    rules: Sequence[FuzzyRule],
    *,
    min_support: float,
    min_confidence: float,
    duplicate_jaccard: float,
    top_k: int,
) -> List[FuzzyRule]:
    eligible = [
        rule for rule in rules
        if rule.support >= min_support and rule.confidence >= min_confidence
    ]
    eligible.sort(key=lambda rule: (rule.score, rule.confidence, rule.target_coverage, rule.stability), reverse=True)
    deduped: List[FuzzyRule] = []
    best_by_key: set[Tuple[int, Tuple[Tuple[int, str], ...]]] = set()
    for rule in eligible:
        key = rule.canonical_key()
        if key not in best_by_key:
            best_by_key.add(key)
            deduped.append(rule)
    selected: List[FuzzyRule] = []
    for rule in deduped:
        if any(rule.consequent == old.consequent and jaccard(rule, old) >= duplicate_jaccard for old in selected):
            continue
        selected.append(rule)
        if len(selected) >= top_k:
            break
    for idx, rule in enumerate(selected, start=1):
        rule.rule_id = idx
    return selected


def rule_records(relative_csv: str, membership: str, stability_threshold: float, top_k: int, rules: Sequence[FuzzyRule]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for rule in rules:
        rows.append(
            {
                "rule_id": rule.rule_id,
                "relative_csv": relative_csv,
                "membership": membership,
                "stability_threshold": fmt(stability_threshold),
                "top_k": top_k,
                "consequent": "defective" if rule.consequent == 1 else "clean",
                "conditions": rule.condition_text(),
                "rule_length": rule.rule_length,
                "support": fmt(rule.support),
                "confidence": fmt(rule.confidence),
                "target_coverage": fmt(rule.target_coverage),
                "false_alarm_rate": fmt(rule.false_alarm_rate),
                "recall_gain": fmt(rule.recall_gain),
                "stability": fmt(rule.stability),
                "score": fmt(rule.score),
                "rule_strength": fmt(rule.rule_strength),
                "val_support": fmt(rule.val_support),
                "val_precision": fmt(rule.val_precision),
                "val_false_hit_rate": fmt(rule.val_false_hit_rate),
                "source_tree_count": rule.source_tree_count,
            }
        )
    return rows


def summarize_rule_records(rule_rows: Sequence[Dict[str, Any]], meta_rows: Sequence[Dict[str, str]]) -> List[Dict[str, Any]]:
    by_relative: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rule_rows:
        by_relative[str(row["relative_csv"])].append(row)
    summary: List[Dict[str, Any]] = []
    for relative_csv, rows in sorted(by_relative.items()):
        split = build_split_for_relative(meta_rows, relative_csv)
        summary.append(
            {
                "relative_csv": relative_csv,
                "membership": rows[0].get("membership", ""),
                "stability_threshold": rows[0].get("stability_threshold", ""),
                "top_k": rows[0].get("top_k", ""),
                "selected_rules": len(rows),
                "defective_rules": sum(1 for row in rows if row.get("consequent") == "defective"),
                "clean_rules": sum(1 for row in rows if row.get("consequent") == "clean"),
                "meta_train_rows": len(split["train_rows"]),
                "meta_val_rows": len(split["val_rows"]),
                "meta_test_rows": len(split["test_rows"]),
            }
        )
    return summary

