"""Deterministic, label-free E1 action generation and projection."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Iterable, Mapping

from .canonical import projection_hash

A_TEMPLATES = (
    "A_SWAP_MIN_ADJACENT_GAP", "A_SWAP_TOP20_BOUNDARY",
    "A_SWAP_MEDIAN_BOUNDARY", "A_SWAP_MAX_ADJACENT_GAP",
)
B_TEMPLATES = (
    "B_POS_K1", "B_NEG_K1", "B_BIDIR_K1",
    "B_POS_K3", "B_NEG_K3", "B_BIDIR_K3",
)
C_TEMPLATES = ("C_LOC_NEAR", "C_LOC_WIDE", "C_LOC_PROMOTE2", "C_HEAD_SWAP")


def _reject_labels(rows: Iterable[Mapping[str, object]]) -> list[dict[str, object]]:
    materialized = [dict(row) for row in rows]
    forbidden = {"label", "file_label", "line_label", "metric", "auc", "ba", "mcc",
                 "recall20loc", "effort20recall"}
    for row in materialized:
        overlap = {str(key).lower() for key in row}.intersection(forbidden)
        if overlap:
            raise ValueError(f"label/metric fields forbidden during action freeze: {sorted(overlap)}")
    return materialized


def generate_a_actions(rows: Iterable[Mapping[str, object]]) -> list[dict[str, object]]:
    source = _reject_labels(rows)
    by_release: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in source:
        by_release[str(row["release_key"])].append(row)
    actions: list[dict[str, object]] = []
    for release, group in sorted(by_release.items()):
        ordered = sorted(group, key=lambda r: (-float(r["auc_score"]), int(r["file_ordinal"])))
        if len(ordered) < 2:
            continue
        gaps = [abs(float(ordered[i]["auc_score"]) - float(ordered[i + 1]["auc_score"]))
                for i in range(len(ordered) - 1)]
        indices = {
            A_TEMPLATES[0]: min(range(len(gaps)), key=lambda i: (gaps[i], i)),
            A_TEMPLATES[1]: min(max(math.ceil(0.2 * len(ordered)) - 1, 0), len(ordered) - 2),
            A_TEMPLATES[2]: min(max(math.ceil(0.5 * len(ordered)) - 1, 0), len(ordered) - 2),
            A_TEMPLATES[3]: max(range(len(gaps)), key=lambda i: (gaps[i], -i)),
        }
        for template in A_TEMPLATES:
            i = indices[template]
            actions.append({"release_key": release, "channel": "A", "template": template,
                            "members": [ordered[i]["file_key"], ordered[i + 1]["file_key"]]})
    return actions


def project_a(rows: Iterable[Mapping[str, object]], action: Mapping[str, object]) -> list[dict[str, object]]:
    projected = [dict(row) for row in rows]
    members = list(action["members"])  # type: ignore[arg-type]
    if len(members) != 2:
        raise ValueError("A action must have two members")
    found = [row for row in projected if row["file_key"] in members]
    if len(found) != 2:
        raise ValueError("A member identity mismatch")
    found[0]["auc_score"], found[1]["auc_score"] = found[1]["auc_score"], found[0]["auc_score"]
    return projected


def generate_b_actions(rows: Iterable[Mapping[str, object]]) -> list[dict[str, object]]:
    source = _reject_labels(rows)
    by_release: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in source:
        by_release[str(row["release_key"])].append(row)
    actions: list[dict[str, object]] = []
    for release, group in sorted(by_release.items()):
        positive = sorted((r for r in group if not bool(r["binary_decision"])),
                          key=lambda r: (float(r["class_margin"]), str(r["file_key"])))
        negative = sorted((r for r in group if bool(r["binary_decision"])),
                          key=lambda r: (float(r["class_margin"]), str(r["file_key"])))
        for k in (1, 3):
            specs = ((f"B_POS_K{k}", positive[:k]), (f"B_NEG_K{k}", negative[:k]),
                     (f"B_BIDIR_K{k}", positive[:k] + negative[:k]))
            for template, members in specs:
                if members:
                    actions.append({"release_key": release, "channel": "B", "template": template,
                                    "members": [r["file_key"] for r in members]})
    return actions


def project_b(rows: Iterable[Mapping[str, object]], action: Mapping[str, object]) -> list[dict[str, object]]:
    members = set(action["members"])  # type: ignore[arg-type]
    projected = [dict(row) for row in rows]
    for row in projected:
        if row["file_key"] in members:
            row["binary_decision"] = not bool(row["binary_decision"])
    return projected


def generate_c_actions(file_rows: Iterable[Mapping[str, object]]) -> list[dict[str, object]]:
    source = _reject_labels(file_rows)
    actions: list[dict[str, object]] = []
    by_release: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in source:
        by_release[str(row["release_key"])].append(row)
    for release, files in sorted(by_release.items()):
        template_orders: dict[str, list[dict[str, object]]] = {name: [] for name in C_TEMPLATES}
        for file_row in sorted(files, key=lambda r: str(r["file_key"])):
            if not bool(file_row["original_gate_decision"]):
                continue
            ordered = sorted(list(file_row["lines"]),  # type: ignore[arg-type]
                             key=lambda r: (int(r["rank"]), int(r["line_ordinal"])))
            n = len(ordered)
            if n < 2:
                continue
            h = max(1, math.ceil(0.2 * n))
            base = [str(r["line_key"]) for r in ordered]
            variants: dict[str, list[str]] = {}
            near = base[:]
            i = min(h - 1, n - 2)
            near[i], near[i + 1] = near[i + 1], near[i]
            variants["C_LOC_NEAR"] = near
            wide = base[:]
            j = min(n - 1, h + max(1, math.ceil(0.2 * n)))
            wide[i], wide[j] = wide[j], wide[i]
            variants["C_LOC_WIDE"] = wide
            promote = base[:]
            take = promote[h:min(n, h + 2)]
            variants["C_LOC_PROMOTE2"] = take + promote[:h] + promote[min(n, h + 2):]
            head = base[:]
            head[0], head[1] = head[1], head[0]
            variants["C_HEAD_SWAP"] = head
            for template, order in variants.items():
                if order != base:
                    template_orders[template].append({"file_key": file_row["file_key"],
                                                      "ordered_line_keys": order})
        for template in C_TEMPLATES:
            if template_orders[template]:
                actions.append({"release_key": release, "channel": "C", "template": template,
                                "file_orders": template_orders[template]})
    return actions


def project_c(line_rows: Iterable[Mapping[str, object]], action: Mapping[str, object]) -> list[dict[str, object]]:
    projected = [dict(row) for row in line_rows]
    orders = {
        str(item["file_key"]): {key: rank for rank, key in enumerate(item["ordered_line_keys"], start=1)}
        for item in action["file_orders"]  # type: ignore[union-attr]
    }
    for row in projected:
        file_order = orders.get(str(row["file_key"]))
        if file_order is not None:
            row["rank"] = file_order[str(row["line_key"])]
    return projected


def drop_zero_and_annotate(a0_rows: list[dict[str, object]], actions: Iterable[Mapping[str, object]],
                           projector, *, primary_key: tuple[str, ...], float_fields: tuple[str, ...] = ()) -> list[dict[str, object]]:
    before = projection_hash(a0_rows, primary_key, float_fields)
    kept: list[dict[str, object]] = []
    for ordinal, action in enumerate(actions):
        projected = projector(a0_rows, action)
        after = projection_hash(projected, primary_key, float_fields)
        if after == before:
            continue
        row = dict(action)
        row["action_ordinal"] = ordinal
        row["pre_hash"] = before
        row["post_hash"] = after
        kept.append(row)
    return kept


def projection_identity_ratio(actions: Iterable[Mapping[str, object]]) -> tuple[float | None, int, int]:
    """Return identical projection pairs / comparable cross-template pairs."""
    rows = list(actions)
    identical = comparable = 0
    for left_index, left in enumerate(rows):
        for right in rows[left_index + 1:]:
            if left.get("release_key") != right.get("release_key"):
                continue
            if left.get("channel") != right.get("channel"):
                continue
            if left.get("template") == right.get("template"):
                continue
            comparable += 1
            identical += int(left.get("post_hash") == right.get("post_hash"))
    return ((identical / comparable) if comparable else None, identical, comparable)
