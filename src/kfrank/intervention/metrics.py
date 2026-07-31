"""Exact full-release metrics used by TRIDENT E1."""

from __future__ import annotations

import math
from statistics import mean
from typing import Iterable, Mapping, Sequence


def auc_average_rank(labels: Sequence[int], scores: Sequence[float]) -> float:
    if len(labels) != len(scores):
        raise ValueError("labels/scores length mismatch")
    positives = sum(int(v > 0) for v in labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return 0.0
    pairs = sorted(zip(map(float, scores), map(int, labels)), key=lambda item: item[0])
    rank_sum = 0.0
    index = 0
    while index < len(pairs):
        end = index + 1
        while end < len(pairs) and pairs[end][0] == pairs[index][0]:
            end += 1
        average_rank = ((index + 1) + end) / 2.0
        rank_sum += average_rank * sum(1 for _, label in pairs[index:end] if label > 0)
        index = end
    return (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def confusion(labels: Sequence[int], decisions: Sequence[bool]) -> tuple[int, int, int, int]:
    if len(labels) != len(decisions):
        raise ValueError("labels/decisions length mismatch")
    tp = tn = fp = fn = 0
    for label, decision in zip(labels, decisions):
        positive = int(label) > 0
        if positive and decision:
            tp += 1
        elif positive:
            fn += 1
        elif decision:
            fp += 1
        else:
            tn += 1
    return tp, tn, fp, fn


def balanced_accuracy(tp: int, tn: int, fp: int, fn: int) -> float:
    tpr = tp / (tp + fn) if tp + fn else 0.0
    tnr = tn / (tn + fp) if tn + fp else 0.0
    return (tpr + tnr) / 2.0


def matthews(tp: int, tn: int, fp: int, fn: int) -> float:
    denominator = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    if denominator == 0:
        return 0.0
    return (tp * tn - fp * fn) / math.sqrt(denominator)


def file_line_metrics(labels: Sequence[int], ranks: Sequence[int]) -> tuple[float, float]:
    if len(labels) != len(ranks):
        raise ValueError("labels/ranks length mismatch")
    if not labels or sum(int(v > 0) for v in labels) == 0:
        return 0.0, 0.0
    if sorted(ranks) != list(range(1, len(ranks) + 1)):
        raise ValueError("ranks must be a complete 1..n permutation")
    order = sorted(range(len(ranks)), key=lambda i: ranks[i])
    binary = [int(labels[i] > 0) for i in order]
    total_bugs = sum(binary)
    loc_cutoff = max(1, math.ceil(0.2 * len(binary)))
    recall = sum(binary[:loc_cutoff]) / total_bugs
    target = max(1, math.ceil(0.2 * total_bugs))
    found = 0
    effort = 1.0
    for position, label in enumerate(binary, start=1):
        found += label
        if found >= target:
            effort = position / len(binary)
            break
    return recall, effort


def c_macro_metrics(files: Iterable[Mapping[str, object]]) -> tuple[float, float]:
    values: list[tuple[float, float]] = []
    for file_row in files:
        if int(file_row["file_label"]) != 1:
            continue
        if float(file_row["original_prediction_prob"]) < 0.5:
            continue
        labels = list(file_row["line_labels"])  # type: ignore[arg-type]
        ranks = list(file_row["line_ranks"])  # type: ignore[arg-type]
        if not labels or sum(int(v > 0) for v in labels) == 0:
            continue
        values.append(file_line_metrics(labels, ranks))
    if not values:
        return 0.0, 0.0
    return mean(v[0] for v in values), mean(v[1] for v in values)

