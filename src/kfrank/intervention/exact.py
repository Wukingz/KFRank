"""A0 construction, physically separated labels, and exact counterfactual evaluation."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Mapping

from .canonical import assert_unique, file_key, line_key, release_key
from .metrics import auc_average_rank, balanced_accuracy, c_macro_metrics, confusion, matthews


FILE_A0_COLUMNS = (
    "release_key", "source_project", "target_project", "file_key", "normalized_filename",
    "file_ordinal", "auc_score", "class_score", "class_threshold", "binary_decision",
    "original_gate_score", "original_gate_decision",
)
LINE_A0_COLUMNS = (
    "release_key", "file_key", "line_key", "line_ordinal", "line_score", "rank",
)


def build_file_a0(rows: Iterable[Mapping[str, object]]) -> list[dict[str, object]]:
    result: list[dict[str, object]] = []
    for row in rows:
        release = release_key(str(row["relative_csv"]))
        filename = str(row["filename"]).replace("\\", "/")
        threshold = float(row.get("class_threshold", 0.5))
        class_score = float(row["class_score"])
        gate_score = float(row["original_gate_score"])
        result.append({
            "release_key": release,
            "source_project": str(row["source_project"]),
            "target_project": str(row["target_project"]),
            "file_key": file_key(release, filename),
            "normalized_filename": filename,
            "file_ordinal": int(row["file_ordinal"]),
            "auc_score": float(row["auc_score"]),
            "class_score": class_score,
            "class_threshold": threshold,
            "binary_decision": bool(class_score >= threshold),
            "original_gate_score": gate_score,
            "original_gate_decision": bool(gate_score >= 0.5),
        })
    result.sort(key=lambda r: (str(r["release_key"]), int(r["file_ordinal"])))
    assert_unique(result, ("release_key", "file_key"))
    return result


def build_line_a0(rows: Iterable[Mapping[str, object]], file_a0: Iterable[Mapping[str, object]]) -> list[dict[str, object]]:
    lookup = {(str(r["release_key"]), str(r["normalized_filename"])): str(r["file_key"])
              for r in file_a0}
    staged: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        release = release_key(str(row["relative_csv"]))
        filename = str(row["filename"]).replace("\\", "/")
        identity = lookup[(release, filename)]
        ordinal = int(row["line_ordinal"])
        staged[(release, identity)].append({
            "release_key": release, "file_key": identity,
            "line_key": line_key(identity, ordinal), "line_ordinal": ordinal,
            "line_score": float(row["line_score"]),
        })
    result: list[dict[str, object]] = []
    for (_release, _file), group in sorted(staged.items()):
        ordered = sorted(group, key=lambda r: (-float(r["line_score"]), int(r["line_ordinal"])))
        for rank, row in enumerate(ordered, start=1):
            row["rank"] = rank
            result.append(row)
    result.sort(key=lambda r: (str(r["release_key"]), str(r["file_key"]), int(r["line_ordinal"])))
    assert_unique(result, ("release_key", "file_key", "line_key"))
    return result


def attach_labels(raw_rows: Iterable[Mapping[str, object]], file_a0: Iterable[Mapping[str, object]],
                  line_a0: Iterable[Mapping[str, object]]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    file_lookup = {(str(r["release_key"]), str(r["normalized_filename"])): str(r["file_key"])
                   for r in file_a0}
    line_lookup = {(str(r["file_key"]), int(r["line_ordinal"])): str(r["line_key"])
                   for r in line_a0}
    file_labels: dict[tuple[str, str], dict[str, object]] = {}
    line_labels: list[dict[str, object]] = []
    for row in raw_rows:
        release = release_key(str(row["relative_csv"]))
        filename = str(row["filename"]).replace("\\", "/")
        identity = file_lookup[(release, filename)]
        file_labels[(release, identity)] = {
            "release_key": release, "file_key": identity,
            "file_label": int(float(row["file_label"]) > 0),
            "original_prediction_prob": float(row["original_prediction_prob"]),
        }
        ordinal = int(row["line_ordinal"])
        line_labels.append({
            "release_key": release, "file_key": identity,
            "line_key": line_lookup[(identity, ordinal)],
            "line_label": int(float(row["line_label"]) > 0),
        })
    files = sorted(file_labels.values(), key=lambda r: (str(r["release_key"]), str(r["file_key"])))
    line_labels.sort(key=lambda r: (str(r["release_key"]), str(r["file_key"]), str(r["line_key"])))
    assert_unique(files, ("release_key", "file_key"))
    assert_unique(line_labels, ("release_key", "file_key", "line_key"))
    return files, line_labels


def evaluate_release(file_rows: Iterable[Mapping[str, object]], line_rows: Iterable[Mapping[str, object]],
                     file_labels: Iterable[Mapping[str, object]], line_labels: Iterable[Mapping[str, object]]) -> dict[str, float]:
    files = list(file_rows)
    lines = list(line_rows)
    f_labels = {(str(r["release_key"]), str(r["file_key"])): r for r in file_labels}
    l_labels = {(str(r["release_key"]), str(r["file_key"]), str(r["line_key"])): r for r in line_labels}
    labels = [int(f_labels[(str(r["release_key"]), str(r["file_key"]))]["file_label"]) for r in files]
    scores = [float(r["auc_score"]) for r in files]
    decisions = [bool(r["binary_decision"]) for r in files]
    tp, tn, fp, fn = confusion(labels, decisions)
    line_by_file: dict[tuple[str, str], list[Mapping[str, object]]] = defaultdict(list)
    for row in lines:
        line_by_file[(str(row["release_key"]), str(row["file_key"]))].append(row)
    c_files: list[dict[str, object]] = []
    for row in files:
        key = (str(row["release_key"]), str(row["file_key"]))
        grouped = line_by_file.get(key, [])
        c_files.append({
            "file_label": int(f_labels[key]["file_label"]),
            "original_prediction_prob": float(row["original_gate_score"]),
            "line_labels": [int(l_labels[(key[0], key[1], str(line["line_key"]))]["line_label"]) for line in grouped],
            "line_ranks": [int(line["rank"]) for line in grouped],
        })
    recall, effort = c_macro_metrics(c_files)
    return {"AUC": auc_average_rank(labels, scores), "BA": balanced_accuracy(tp, tn, fp, fn),
            "MCC": matthews(tp, tn, fp, fn), "Recall20LOC": recall, "Effort20Recall": effort}


def exact_delta(before: Mapping[str, float], after: Mapping[str, float]) -> dict[str, float]:
    return {f"delta_{key}": float(after[key]) - float(before[key]) for key in before}
