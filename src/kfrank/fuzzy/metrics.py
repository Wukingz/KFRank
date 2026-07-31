"""Table-2-style metrics for KFRank-AIFR sweeps."""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Sequence, Tuple

from .io_utils import read_csv_rows, to_float, truthy_label
from .schema import METRICS

def auc_score(labels: Sequence[int], scores: Sequence[float]) -> float:
    positives = sum(labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return float("nan")
    pairs = sorted(zip(scores, labels), key=lambda item: item[0])
    rank_sum = 0.0
    rank = 1
    index = 0
    while index < len(pairs):
        tie_end = index
        while tie_end + 1 < len(pairs) and pairs[tie_end + 1][0] == pairs[index][0]:
            tie_end += 1
        avg_rank = (rank + tie_end + 1) / 2.0
        for item_index in range(index, tie_end + 1):
            if pairs[item_index][1] == 1:
                rank_sum += avg_rank
        rank = tie_end + 2
        index = tie_end + 1
    return (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def confusion(labels: Sequence[int], scores: Sequence[float], threshold: float) -> Tuple[int, int, int, int]:
    tp = tn = fp = fn = 0
    for label, score in zip(labels, scores):
        pred = int(score >= threshold)
        if label == 1 and pred == 1:
            tp += 1
        elif label == 0 and pred == 0:
            tn += 1
        elif label == 0 and pred == 1:
            fp += 1
        else:
            fn += 1
    return tp, tn, fp, fn


def ba_score(tp: int, tn: int, fp: int, fn: int) -> float:
    tpr = tp / (tp + fn) if tp + fn > 0 else 0.0
    tnr = tn / (tn + fp) if tn + fp > 0 else 0.0
    return (tpr + tnr) / 2.0


def mcc_score(tp: int, tn: int, fp: int, fn: int) -> float:
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return 0.0 if denominator == 0 else ((tp * tn) - (fp * fn)) / denominator


def mean_numeric(values: Sequence[float]) -> float:
    clean = [value for value in values if not math.isnan(value)]
    return mean(clean) if clean else float("nan")


def evaluate_release(rows: Sequence[Dict[str, Any]], threshold: float) -> Dict[str, float]:
    labels = [1 if truthy_label(row["file_label"]) else 0 for row in rows]
    scores = [float(row["candidate_prob"]) for row in rows]
    tp, tn, fp, fn = confusion(labels, scores, threshold)
    line_recalls: List[float] = []
    line_efforts: List[float] = []
    for row in rows:
        if not truthy_label(row["file_label"]):
            continue
        if float(row["candidate_prob"]) < threshold:
            continue
        if not truthy_label(row["has_line_bug"]):
            continue
        line_recalls.append(to_float(row["line_recall20loc_v1"]))
        line_efforts.append(to_float(row["line_effort20recall_v1"]))
    return {
        "AUC": auc_score(labels, scores),
        "BA": ba_score(tp, tn, fp, fn),
        "MCC": mcc_score(tp, tn, fp, fn),
        "Recall20LOC": mean(line_recalls) if line_recalls else 0.0,
        "Effort20Recall": mean(line_efforts) if line_efforts else 0.0,
    }


def evaluate_candidate(rows: Sequence[Dict[str, Any]], threshold: float) -> Dict[str, float]:
    release_rows: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        release_rows[row["relative_csv"]].append(row)
    release_metrics: List[Tuple[str, str, Dict[str, float]]] = []
    for items in release_rows.values():
        release_metrics.append((items[0]["scope"], items[0]["project"], evaluate_release(items, threshold)))
    by_scope_target: Dict[Tuple[str, str], List[Dict[str, float]]] = defaultdict(list)
    for scope, target, metrics in release_metrics:
        by_scope_target[(scope, target)].append(metrics)
    result: Dict[str, float] = {}
    for metric in METRICS:
        within_targets = [
            mean_numeric([item[metric] for item in target_rows])
            for (scope, _target), target_rows in by_scope_target.items()
            if scope == "within-release"
        ]
        cross_targets = [
            mean_numeric([item[metric] for item in target_rows])
            for (scope, _target), target_rows in by_scope_target.items()
            if scope == "cross-release"
        ]
        result[f"{metric}_Within"] = mean_numeric(within_targets)
        result[f"{metric}_Cross"] = mean_numeric(cross_targets)
    return result


def load_baseline_mean(path: Path) -> Dict[str, float]:
    for row in read_csv_rows(path):
        if row.get("Target") == "Mean":
            return {f"{metric}_{scope}": to_float(row[f"{metric}_{scope}"]) for metric in METRICS for scope in ("Within", "Cross")}
    raise ValueError(f"Cannot find Mean row in {path}")

