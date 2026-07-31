"""Deterministic sparse second-action selection for frozen KFRank C1.

The helpers in this module never inspect target labels.  They generate a
second boundary action from the post-C1 score state, reject actions that reuse
either C1 line, and expose three source-model safety levels.
"""

from __future__ import annotations

import math
from bisect import bisect_left, insort
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from ..fuzzy.anchored_residual_line import (
    LineActionPrediction,
    LineBoundaryAction,
)
from ..fuzzy.fuzzy_trust_region import ActionGeometry, action_geometries


EPS = 1e-12
VARIANTS = ("C2_STRICT", "C2_PARETO", "C2_POSITIVE")


@dataclass(frozen=True)
class C2Selection:
    action: LineBoundaryAction
    geometry: ActionGeometry
    recall_lower: float
    recall_upper: float
    effort_lower: float
    effort_upper: float
    predicted_recall: float
    predicted_effort: float
    predicted_utility: float
    certificate_utility: float


def stable_ranks(scores: Sequence[float]) -> np.ndarray:
    """Return stable one-based descending ranks."""
    values = np.asarray(scores, dtype=float)
    order = np.lexsort((np.arange(len(values)), -values))
    ranks = np.empty(len(values), dtype=np.int64)
    ranks[order] = np.arange(1, len(values) + 1, dtype=np.int64)
    return ranks


def swap_values(values: Sequence[float], first: int, second: int) -> np.ndarray:
    result = np.asarray(values).copy()
    result[int(first)], result[int(second)] = (
        result[int(second)],
        result[int(first)],
    )
    return result


def filter_nonoverlap(
    actions: Sequence[LineBoundaryAction],
    forbidden_indexes: set[int],
) -> list[LineBoundaryAction]:
    return [
        action
        for action in actions
        if int(action.promote_index) not in forbidden_indexes
        and int(action.demote_index) not in forbidden_indexes
    ]


def _top20(items: list[C2Selection]) -> list[C2Selection]:
    if not items:
        return []
    cutoff = float(
        np.quantile(
            [item.predicted_utility for item in items],
            0.80,
            method="lower",
        )
    )
    return [
        item for item in items if item.predicted_utility >= cutoff - EPS
    ]


def _nearest(items: list[C2Selection]) -> C2Selection | None:
    if not items:
        return None
    return max(
        items,
        key=lambda item: (
            -float(item.geometry.normalized_span),
            float(item.predicted_utility),
            float(item.certificate_utility),
            -int(item.action.promote_index),
            -int(item.action.demote_index),
        ),
    )


def select_variants(
    actions: Sequence[LineBoundaryAction],
    point_predictions: Sequence[LineActionPrediction],
    interval_predictions: Sequence[LineActionPrediction],
    post_c1_scores: Sequence[float],
) -> Mapping[str, C2Selection | None]:
    if not (
        len(actions) == len(point_predictions) == len(interval_predictions)
    ):
        raise ValueError("actions and predictions must align")
    geometries = action_geometries(actions, post_c1_scores)
    strict: list[C2Selection] = []
    pareto: list[C2Selection] = []
    positive: list[C2Selection] = []
    for action, point, interval, geometry in zip(
        actions, point_predictions, interval_predictions, geometries
    ):
        recall = 0.5 * (point.recall_lower + point.recall_upper)
        effort = 0.5 * (point.effort_lower + point.effort_upper)
        utility = float(recall - effort)
        certificate = float(interval.recall_lower - interval.effort_upper)
        item = C2Selection(
            action=action,
            geometry=geometry,
            recall_lower=float(interval.recall_lower),
            recall_upper=float(interval.recall_upper),
            effort_lower=float(interval.effort_lower),
            effort_upper=float(interval.effort_upper),
            predicted_recall=float(recall),
            predicted_effort=float(effort),
            predicted_utility=utility,
            certificate_utility=certificate,
        )
        if utility > 1e-8:
            positive.append(item)
        if recall >= 0.0 and effort <= 0.0 and utility > 1e-8:
            pareto.append(item)
        if (
            interval.recall_lower >= 0.0
            and interval.effort_upper <= 0.0
            and certificate > 1e-8
        ):
            strict.append(item)
    return {
        "C2_STRICT": _nearest(_top20(strict)),
        "C2_PARETO": _nearest(_top20(pareto)),
        "C2_POSITIVE": _nearest(_top20(positive)),
    }


def deterministic_cap(
    records: Sequence[dict[str, object]],
    denominator: int,
    fraction: float,
) -> list[dict[str, object]]:
    if not 0.0 <= float(fraction) <= 1.0:
        raise ValueError("fraction must be in [0, 1]")
    cap = min(len(records), int(math.ceil(float(fraction) * int(denominator))))
    ordered = sorted(
        records,
        key=lambda row: (
            -float(row["certificate_utility"]),
            -float(row["predicted_utility"]),
            float(row["normalized_span"]),
            str(row["release_key"]),
            str(row["file_key"]),
            int(row["promote_line_ordinal"]),
            int(row["demote_line_ordinal"]),
        ),
    )
    return ordered[:cap]


def apply_two_actions(
    ranks: Sequence[int],
    ordinals: Sequence[int],
    c1: Mapping[str, object] | object,
    c2: Mapping[str, object] | object | None,
) -> np.ndarray:
    changed = np.asarray(ranks, dtype=np.int64).copy()
    positions = {
        int(ordinal): index for index, ordinal in enumerate(ordinals)
    }

    def value(row: Mapping[str, object] | object, name: str) -> int:
        if isinstance(row, Mapping):
            return int(row[name])
        return int(getattr(row, name))

    for row in (c1, c2):
        if row is None:
            continue
        first = positions[value(row, "promote_line_ordinal")]
        second = positions[value(row, "demote_line_ordinal")]
        changed[first], changed[second] = changed[second], changed[first]
    if sorted(changed.tolist()) != list(range(1, len(changed) + 1)):
        raise ValueError("two-action application broke the rank permutation")
    return changed


def fast_swap_metric_deltas(
    labels: Sequence[int],
    scores: Sequence[float],
    actions: Sequence[LineBoundaryAction],
) -> list[tuple[float, float]]:
    """Exact Recall20LOC/Effort20Recall deltas without replaying every order."""
    y = np.asarray(labels, dtype=np.int8)
    order = np.lexsort((np.arange(len(scores)), -np.asarray(scores, dtype=float)))
    positions = np.empty(len(order), dtype=np.int64)
    positions[order] = np.arange(len(order), dtype=np.int64)
    positive_positions = sorted(
        int(positions[index]) for index in np.flatnonzero(y > 0)
    )
    defects = len(positive_positions)
    if defects == 0:
        return [(0.0, 0.0) for _ in actions]
    effort_target = max(1, int(math.ceil(0.20 * defects)))
    old_effort_position = positive_positions[effort_target - 1]
    result = []
    for action in actions:
        promote = int(action.promote_index)
        demote = int(action.demote_index)
        promote_label = int(y[promote] > 0)
        demote_label = int(y[demote] > 0)
        delta_recall = (promote_label - demote_label) / defects
        if promote_label == demote_label:
            delta_effort = 0.0
        else:
            old_positive = (
                int(positions[promote])
                if promote_label
                else int(positions[demote])
            )
            new_positive = (
                int(positions[demote])
                if promote_label
                else int(positions[promote])
            )
            changed = positive_positions.copy()
            remove_at = bisect_left(changed, old_positive)
            if remove_at >= len(changed) or changed[remove_at] != old_positive:
                raise RuntimeError("positive rank lookup failed")
            changed.pop(remove_at)
            insort(changed, new_positive)
            new_effort_position = changed[effort_target - 1]
            delta_effort = (
                new_effort_position - old_effort_position
            ) / len(y)
        result.append((float(delta_recall), float(delta_effort)))
    return result
