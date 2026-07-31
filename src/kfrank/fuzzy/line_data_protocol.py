"""Line-level meta dataset and split protocol for KFRank-AIFR."""

from __future__ import annotations

import math
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from .io_utils import clamp, fmt10, read_csv_rows, to_float, truthy_label, write_csv
from .line_features import enhanced_code_features
from .line_reranker import select_prediction_csvs
from .schema import LINE_FEATURE_FIELDS, LINE_META_FIELDS


LINE_MANIFEST_FIELDS = [
    "relative_csv",
    "scope",
    "project",
    "train",
    "test",
    "meta_train_rows",
    "meta_val_rows",
    "meta_test_rows",
    "excluded_same_test_rows",
    "validation_test_release",
]


def line_sample_id(scope: str, relative_csv: str, filename: str, line_number: str) -> str:
    return f"{scope}::{relative_csv}::{filename}::{line_number}"


def relative_csv(root: Path, path: Path) -> str:
    return str(path.relative_to(root)).replace("\\", "/")


def scope_project(root: Path, path: Path, first_row: Dict[str, str]) -> Tuple[str, str]:
    parts = path.relative_to(root).parts
    scope = parts[0] if parts else ""
    project = first_row.get("project", "")
    if scope == "cross-release" and len(parts) > 1:
        project = parts[1]
    return scope, project


def group_by_filename(rows: Sequence[Dict[str, str]]) -> Dict[str, List[Dict[str, str]]]:
    grouped: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row.get("filename", "")].append(row)
    return grouped


def build_line_meta_dataset(prediction_root: Path, output_root: Path, max_splits: int | None = None) -> None:
    meta_dir = output_root / "line_meta"
    meta_path = meta_dir / "line_meta_features.csv"
    shard_root = meta_dir / "by_relative"
    meta_dir.mkdir(parents=True, exist_ok=True)

    total_rows = 0
    positive_rows = 0
    duplicate_rows = 0
    relative_counts: Counter[str] = Counter()
    test_counts: Counter[str] = Counter()
    relative_info: Dict[str, Dict[str, str]] = {}

    def emit_file_rows(
        writers: Sequence[csv.DictWriter],
        *,
        rel: str,
        scope: str,
        project: str,
        filename: str,
        file_rows: Sequence[Dict[str, str]],
    ) -> Tuple[int, int, int]:
        if not file_rows:
            return 0, 0, 0
        loc = len(file_rows)
        base_scores = [
            to_float(row.get("base-risk-normalized", row.get("line-attention-score", "0")))
            for row in file_rows
        ]
        ranked = sorted(
            enumerate(file_rows),
            key=lambda item: base_scores[item[0]],
            reverse=True,
        )
        rank_by_index = {index: rank for rank, (index, _row) in enumerate(ranked, start=1)}
        top20 = max(1, int(math.ceil(0.2 * loc)))
        emitted = positives = duplicates = 0
        seen_lines: set[str] = set()
        for index, source in enumerate(file_rows):
            line_number = source.get("line-number", str(index + 1))
            if line_number in seen_lines:
                duplicates += 1
            seen_lines.add(line_number)
            line_pos = index / max(loc - 1, 1)
            rank = rank_by_index[index]
            attention_rank = 1.0 - ((rank - 1) / max(loc - 1, 1))
            left = max(0, index - 2)
            right = min(loc, index + 3)
            neighbor_values = [base_scores[item] for item in range(left, right) if item != index]
            neighbor_max = max(neighbor_values) if neighbor_values else base_scores[index]
            neighbor_mean = sum(neighbor_values) / len(neighbor_values) if neighbor_values else base_scores[index]
            high_neighbors = sum(1 for value in neighbor_values if value >= 0.80)
            local_features = {
                "neighbor-max-risk": clamp(neighbor_max),
                "neighbor-delta-risk": clamp((base_scores[index] - neighbor_mean + 1.0) / 2.0),
                "local-risk-peak-score": clamp(max(0.0, base_scores[index] - neighbor_max) * 2.0),
                "file-risk-rank-percentile": clamp(attention_rank),
                "same-file-high-risk-context": clamp(high_neighbors / max(len(neighbor_values), 1)),
            }
            lexical_features = enhanced_code_features(source.get("code-line", ""))
            line_label = truthy_label(source.get("line-level-ground-truth", ""))
            out: Dict[str, str] = {
                "line_sample_id": line_sample_id(scope, rel, filename, line_number),
                "scope": scope,
                "relative_csv": rel,
                "project": project,
                "train": source.get("train", ""),
                "test": source.get("test", ""),
                "filename": filename,
                "line-number": line_number,
                "line_label": "True" if line_label else "False",
                "file_label": "True" if truthy_label(source.get("file-level-ground-truth", "")) else "False",
                "original_prediction_prob": fmt10(to_float(source.get("original-prediction-prob", source.get("prediction-prob", "0")))),
                "line-position-score": fmt10(line_pos),
                "file-loc-score": fmt10(min(loc / 500.0, 1.0)),
                "attention-rank-score": fmt10(attention_rank),
                "top20loc-indicator": fmt10(1.0 if rank <= top20 else 0.0),
            }
            for field, value in {**lexical_features, **local_features}.items():
                out[field] = fmt10(value)
            for field in LINE_FEATURE_FIELDS:
                if field not in out:
                    out[field] = fmt10(to_float(source.get(field, "0")))
            for writer in writers:
                writer.writerow(out)
            emitted += 1
            positives += 1 if line_label else 0
        return emitted, positives, duplicates

    with meta_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LINE_META_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for path in select_prediction_csvs(prediction_root, max_splits=max_splits):
            rel = relative_csv(prediction_root, path)
            shard_path = shard_root / rel
            shard_path.parent.mkdir(parents=True, exist_ok=True)
            current_filename = ""
            current_rows: List[Dict[str, str]] = []
            scope = project = ""
            processed_path = False
            with path.open(newline="", encoding="utf-8-sig") as csv_handle, shard_path.open("w", newline="", encoding="utf-8") as shard_handle:
                reader = csv.DictReader(csv_handle)
                shard_writer = csv.DictWriter(shard_handle, fieldnames=LINE_META_FIELDS, extrasaction="ignore")
                shard_writer.writeheader()
                for source in reader:
                    source = {key: (value if value is not None else "") for key, value in source.items()}
                    if not processed_path:
                        scope, project = scope_project(prediction_root, path, source)
                        relative_info[rel] = {
                            "scope": scope,
                            "project": project,
                            "train": source.get("train", ""),
                            "test": source.get("test", ""),
                        }
                        processed_path = True
                    filename = source.get("filename", "")
                    if current_rows and filename != current_filename:
                        emitted, positives, duplicates = emit_file_rows(
                            [writer, shard_writer],
                            rel=rel,
                            scope=scope,
                            project=project,
                            filename=current_filename,
                            file_rows=current_rows,
                        )
                        total_rows += emitted
                        positive_rows += positives
                        duplicate_rows += duplicates
                        relative_counts[rel] += emitted
                        test_counts[relative_info[rel]["test"]] += emitted
                        current_rows = []
                    current_filename = filename
                    current_rows.append(source)
                if current_rows:
                    emitted, positives, duplicates = emit_file_rows(
                        [writer, shard_writer],
                        rel=rel,
                        scope=scope,
                        project=project,
                        filename=current_filename,
                        file_rows=current_rows,
                    )
                    total_rows += emitted
                    positive_rows += positives
                    duplicate_rows += duplicates
                    relative_counts[rel] += emitted
                    test_counts[relative_info[rel]["test"]] += emitted
            if processed_path:
                print(f"  wrote line meta for {rel}: {relative_counts[rel]} rows")

    manifest = [
        manifest_record_from_counts(relative, relative_info[relative], relative_counts, test_counts, total_rows)
        for relative in sorted(relative_counts)
    ]
    write_csv(meta_dir / "line_group_split_manifest.csv", LINE_MANIFEST_FIELDS, manifest)
    write_line_leakage_audit_from_counts(
        meta_dir / "line_leakage_audit.md",
        total_rows=total_rows,
        positive_rows=positive_rows,
        duplicate_rows=duplicate_rows,
        manifest=manifest,
    )
    print(f"Wrote {meta_dir / 'line_meta_features.csv'}")
    print(f"Wrote {meta_dir / 'line_group_split_manifest.csv'}")
    print(f"Wrote {meta_dir / 'line_leakage_audit.md'}")


def manifest_record_from_counts(
    relative: str,
    info: Dict[str, str],
    relative_counts: Counter[str],
    test_counts: Counter[str],
    total_rows: int,
) -> Dict[str, Any]:
    target_test = info["test"]
    eligible_counts = Counter({test: count for test, count in test_counts.items() if test != target_test})
    val_release = sorted(eligible_counts.items(), key=lambda item: (-item[1], item[0]))[0][0] if eligible_counts else ""
    same_test_count = test_counts[target_test]
    val_count = test_counts[val_release] if val_release else 0
    return {
        "relative_csv": relative,
        "scope": info["scope"],
        "project": info["project"],
        "train": info["train"],
        "test": target_test,
        "meta_train_rows": max(0, total_rows - same_test_count - val_count),
        "meta_val_rows": val_count,
        "meta_test_rows": relative_counts[relative],
        "excluded_same_test_rows": max(0, same_test_count - relative_counts[relative]),
        "validation_test_release": val_release,
    }


def manifest_record(rows: Sequence[Dict[str, str]], relative: str) -> Dict[str, Any]:
    split = build_line_split_for_relative(rows, relative, sample=False)
    return {
        "relative_csv": relative,
        "scope": split["scope"],
        "project": split["project"],
        "train": split["train"],
        "test": split["test"],
        "meta_train_rows": len(split["train_rows"]),
        "meta_val_rows": len(split["val_rows"]),
        "meta_test_rows": len(split["test_rows"]),
        "excluded_same_test_rows": split["excluded_same_test_rows"],
        "validation_test_release": split["validation_test_release"],
    }


def select_line_relative_csvs(
    rows: Sequence[Dict[str, str]],
    *,
    relative_csv: str | None = None,
    max_splits: int | None = None,
) -> List[str]:
    all_relative = sorted({row["relative_csv"] for row in rows})
    if relative_csv:
        return [relative_csv]
    if max_splits is None:
        return all_relative
    by_scope: Dict[str, List[str]] = defaultdict(list)
    scope_by_relative = {row["relative_csv"]: row["scope"] for row in rows}
    for item in all_relative:
        by_scope[scope_by_relative.get(item, "")].append(item)
    within = by_scope.get("within-release", [])
    cross = by_scope.get("cross-release", [])
    selected: List[str] = []
    left = right = 0
    while len(selected) < max_splits and (left < len(within) or right < len(cross)):
        if left < len(within) and len(selected) < max_splits:
            selected.append(within[left])
            left += 1
        if right < len(cross) and len(selected) < max_splits:
            selected.append(cross[right])
            right += 1
    return selected


def select_line_relative_csvs_from_manifest(
    manifest_rows: Sequence[Dict[str, str]],
    *,
    relative_csv: str | None = None,
    max_splits: int | None = None,
) -> List[str]:
    if relative_csv:
        return [relative_csv]
    all_relative = sorted({row["relative_csv"] for row in manifest_rows})
    if max_splits is None:
        return all_relative
    scope_by_relative = {row["relative_csv"]: row["scope"] for row in manifest_rows}
    by_scope: Dict[str, List[str]] = defaultdict(list)
    for item in all_relative:
        by_scope[scope_by_relative.get(item, "")].append(item)
    within = by_scope.get("within-release", [])
    cross = by_scope.get("cross-release", [])
    selected: List[str] = []
    left = right = 0
    while len(selected) < max_splits and (left < len(within) or right < len(cross)):
        if left < len(within) and len(selected) < max_splits:
            selected.append(within[left])
            left += 1
        if right < len(cross) and len(selected) < max_splits:
            selected.append(cross[right])
            right += 1
    return selected


def line_shard_path(line_meta_csv: Path, relative_csv: str) -> Path:
    return line_meta_csv.parent / "by_relative" / relative_csv


def stream_csv_rows(path: Path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            yield {key: (value if value is not None else "") for key, value in row.items()}


def sample_lines_from_shards(
    shard_paths: Sequence[Path],
    *,
    max_lines: int,
    negative_positive_ratio: int,
    random_state: int,
) -> List[Dict[str, str]]:
    positives: List[Dict[str, str]] = []
    negatives: List[Dict[str, str]] = []
    negative_seen = 0
    rng = random.Random(random_state)
    for shard_path in shard_paths:
        for row in stream_csv_rows(shard_path):
            if truthy_label(row["line_label"]):
                positives.append(row)
                continue
            negative_seen += 1
            if len(negatives) < max_lines:
                negatives.append(row)
            else:
                index = rng.randrange(negative_seen)
                if index < max_lines:
                    negatives[index] = row
    if not positives:
        rng.shuffle(negatives)
        return negatives[:max_lines]
    max_neg = min(len(negatives), max_lines - len(positives), len(positives) * negative_positive_ratio)
    rng.shuffle(negatives)
    sampled = list(positives) + negatives[:max(0, max_neg)]
    rng.shuffle(sampled)
    return sampled[:max_lines]


def build_line_split_for_relative_from_shards(
    line_meta_csv: Path,
    manifest_rows: Sequence[Dict[str, str]],
    relative_csv: str,
    *,
    sample: bool = True,
    random_state: int = 0,
    max_train_lines: int = 200000,
    max_val_lines: int = 80000,
    negative_positive_ratio: int = 20,
) -> Dict[str, Any]:
    manifest_by_relative = {row["relative_csv"]: row for row in manifest_rows}
    if relative_csv not in manifest_by_relative:
        raise ValueError(f"No manifest row for relative_csv={relative_csv}")
    first = manifest_by_relative[relative_csv]
    target_test = first["test"]
    val_release = first.get("validation_test_release", "")
    test_rows = list(stream_csv_rows(line_shard_path(line_meta_csv, relative_csv)))
    train_shards: List[Path] = []
    val_shards: List[Path] = []
    for row in manifest_rows:
        if row["test"] == target_test:
            continue
        shard = line_shard_path(line_meta_csv, row["relative_csv"])
        if row["test"] == val_release:
            val_shards.append(shard)
        else:
            train_shards.append(shard)
    if sample:
        train_rows = sample_lines_from_shards(
            train_shards,
            max_lines=max_train_lines,
            negative_positive_ratio=negative_positive_ratio,
            random_state=random_state,
        )
        val_rows = sample_lines_from_shards(
            val_shards,
            max_lines=max_val_lines,
            negative_positive_ratio=negative_positive_ratio,
            random_state=random_state + 17,
        )
    else:
        train_rows = [row for shard in train_shards for row in stream_csv_rows(shard)]
        val_rows = [row for shard in val_shards for row in stream_csv_rows(shard)]
    return {
        "relative_csv": relative_csv,
        "scope": first["scope"],
        "project": first["project"],
        "train": first["train"],
        "test": target_test,
        "train_rows": train_rows,
        "val_rows": val_rows,
        "test_rows": test_rows,
        "excluded_same_test_rows": int(first.get("excluded_same_test_rows", "0") or 0),
        "validation_test_release": val_release,
    }


def sample_lines(
    rows: Sequence[Dict[str, str]],
    *,
    max_lines: int,
    negative_positive_ratio: int,
    random_state: int,
) -> List[Dict[str, str]]:
    positives = [row for row in rows if truthy_label(row["line_label"])]
    negatives = [row for row in rows if not truthy_label(row["line_label"])]
    if not positives:
        rng = random.Random(random_state)
        pool = list(negatives)
        rng.shuffle(pool)
        return pool[:max_lines]
    max_neg = min(len(negatives), max_lines - len(positives), len(positives) * negative_positive_ratio)
    rng = random.Random(random_state)
    neg_pool = list(negatives)
    rng.shuffle(neg_pool)
    sampled = list(positives) + neg_pool[:max(0, max_neg)]
    rng.shuffle(sampled)
    return sampled[:max_lines]


def build_line_split_for_relative(
    rows: Sequence[Dict[str, str]],
    relative_csv: str,
    *,
    sample: bool = True,
    random_state: int = 0,
    max_train_lines: int = 200000,
    max_val_lines: int = 80000,
    negative_positive_ratio: int = 20,
) -> Dict[str, Any]:
    test_rows = [row for row in rows if row["relative_csv"] == relative_csv]
    if not test_rows:
        raise ValueError(f"No rows for relative_csv={relative_csv}")
    first = test_rows[0]
    target_test = first["test"]
    same_test_rows = [row for row in rows if row["test"] == target_test]
    eligible = [row for row in rows if row["test"] != target_test]
    release_counts = Counter(row["test"] for row in eligible)
    val_release = sorted(release_counts.items(), key=lambda item: (-item[1], item[0]))[0][0] if release_counts else ""
    val_rows = [row for row in eligible if row["test"] == val_release] if val_release else []
    train_rows = [row for row in eligible if row["test"] != val_release]
    if sample:
        train_rows = sample_lines(
            train_rows,
            max_lines=max_train_lines,
            negative_positive_ratio=negative_positive_ratio,
            random_state=random_state,
        )
        val_rows = sample_lines(
            val_rows,
            max_lines=max_val_lines,
            negative_positive_ratio=negative_positive_ratio,
            random_state=random_state + 17,
        )
    return {
        "relative_csv": relative_csv,
        "scope": first["scope"],
        "project": first["project"],
        "train": first["train"],
        "test": target_test,
        "train_rows": train_rows,
        "val_rows": val_rows,
        "test_rows": test_rows,
        "excluded_same_test_rows": max(0, len(same_test_rows) - len(test_rows)),
        "validation_test_release": val_release,
    }


def line_rows_to_arrays(rows: Sequence[Dict[str, str]]) -> Tuple[np.ndarray, np.ndarray]:
    x = np.asarray([[to_float(row[field]) for field in LINE_FEATURE_FIELDS] for row in rows], dtype=float)
    y = np.asarray([1 if truthy_label(row["line_label"]) else 0 for row in rows], dtype=np.int32)
    return x, y


def write_line_leakage_audit(path: Path, rows: Sequence[Dict[str, str]], manifest: Sequence[Dict[str, Any]]) -> None:
    positives = sum(1 for row in rows if truthy_label(row["line_label"]))
    write_line_leakage_audit_from_counts(
        path,
        total_rows=len(rows),
        positive_rows=positives,
        duplicate_rows=0,
        manifest=manifest,
    )


def write_line_leakage_audit_from_counts(
    path: Path,
    *,
    total_rows: int,
    positive_rows: int,
    duplicate_rows: int,
    manifest: Sequence[Dict[str, Any]],
) -> None:
    lines = [
        "# KFRank-AIFR v3 Line Leakage Audit",
        "",
        f"- total line samples: `{total_rows}`",
        f"- buggy line samples: `{positive_rows}`",
        f"- duplicate line_sample_id count detected within contiguous files: `{duplicate_rows}`",
        f"- unique line_sample_id count: `{total_rows - duplicate_rows}`",
        f"- relative_csv groups: `{len(manifest)}`",
        "",
        "## Rule Input Features",
        "",
        *[f"- `{field}`" for field in LINE_FEATURE_FIELDS],
        "",
        "## Label / Identity Fields",
        "",
        "- `line_label` and `file_label` are supervised/evaluation labels only.",
        "- `filename`, `line-number`, and `code-line` are never used as rule input features.",
        "- For each test `relative_csv`, all rows with the same test release are excluded from membership, rule, and strength learning.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
