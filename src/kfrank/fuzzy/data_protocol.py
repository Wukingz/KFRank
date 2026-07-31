"""KFRank-AIFR file-level meta-dataset and split protocol."""

from __future__ import annotations

import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from .io_utils import fmt10, read_csv_rows, to_float, truthy_label, write_csv
from .schema import FEATURE_FIELDS, MANIFEST_FIELDS, META_FIELDS

def sample_id(scope: str, relative_csv: str, filename: str) -> str:
    return f"{scope}::{relative_csv}::{filename}"


def load_cache_by_key(eval_cache: Path, max_rows: int | None = None) -> Dict[Tuple[str, str], Dict[str, str]]:
    return {
        (row["relative_csv"], row["filename"]): row
        for row in read_csv_rows(eval_cache, max_rows=max_rows)
    }


def derived_file_feature(audit: Dict[str, str], field_name: str) -> float:
    high_ratio = to_float(audit.get("high-risk-line-ratio", "0"))
    medium_ratio = to_float(audit.get("medium-risk-line-ratio", "0"))
    low_ratio = max(0.0, 1.0 - high_ratio - medium_ratio)
    top1 = to_float(audit.get("top1-line-risk", "0"))
    top5 = to_float(audit.get("top5-line-risk-mean", "0"))
    top10 = to_float(audit.get("top10-line-risk-mean", "0"))
    loc = max(to_float(audit.get("loc", "0")), 1.0)
    control = to_float(audit.get("control-risk-density", "0"))
    suspicious = to_float(audit.get("suspicious-risk-density", "0"))
    non_code = to_float(audit.get("non-code-high-risk-ratio", "0"))
    uncertainty = to_float(audit.get("uncertainty-score", "0"))
    if field_name == "risk-entropy":
        entropy = 0.0
        for value in [high_ratio, medium_ratio, low_ratio]:
            if value > 1e-12:
                entropy -= value * math.log(value, 3)
        return min(max(entropy, 0.0), 1.0)
    if field_name == "top-risk-gap":
        return min(max(top1 - top5, 0.0), 1.0)
    if field_name == "top10-risk-coverage":
        return min(max(top10 * min(10.0, loc) / loc, 0.0), 1.0)
    if field_name == "file-uncertainty-band-ratio":
        return min(max(uncertainty, 0.0), 1.0)
    if field_name == "non-code-risk-conflict":
        return min(max(non_code * max(top1, top5), 0.0), 1.0)
    if field_name == "control-suspicious-balance":
        return min(max(1.0 - abs(control - suspicious), 0.0), 1.0)
    if field_name == "project-risk-shift-score":
        return min(max(abs(to_float(audit.get("original-prediction-prob", "0")) - top5), 0.0), 1.0)
    return to_float(audit.get(field_name, "0"))


def build_split_for_relative(rows: Sequence[Dict[str, str]], relative_csv: str) -> Dict[str, Any]:
    test_rows = [row for row in rows if row["relative_csv"] == relative_csv]
    if not test_rows:
        raise ValueError(f"No rows for relative_csv={relative_csv}")
    first = test_rows[0]
    target_test = first["test"]
    same_test_rows = [row for row in rows if row["test"] == target_test]
    eligible = [row for row in rows if row["test"] != target_test]
    release_counts = Counter(row["test"] for row in eligible)
    val_release = ""
    if release_counts:
        val_release = sorted(release_counts.items(), key=lambda item: (-item[1], item[0]))[0][0]
    val_rows = [row for row in eligible if row["test"] == val_release] if val_release else []
    train_rows = [row for row in eligible if row["test"] != val_release]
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


def select_relative_csvs(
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


def run_build_meta_dataset(audit_csv: Path, eval_cache: Path, output_root: Path, max_rows: int | None) -> None:
    cache_by_key = load_cache_by_key(eval_cache, max_rows=max_rows)
    rows: List[Dict[str, str]] = []
    seen: set[str] = set()
    with audit_csv.open(newline="", encoding="utf-8-sig") as handle:
        for index, audit in enumerate(csv.DictReader(handle), start=1):
            if max_rows is not None and index > max_rows:
                break
            relative_csv = audit["relative_csv"]
            filename = audit["filename"]
            cache = cache_by_key.get((relative_csv, filename))
            if cache is None:
                raise KeyError(f"Missing eval-cache row for {relative_csv} :: {filename}")
            sid = sample_id(audit["scope"], relative_csv, filename)
            if sid in seen:
                raise ValueError(f"Duplicate sample_id: {sid}")
            seen.add(sid)
            out: Dict[str, str] = {
                "sample_id": sid,
                "scope": audit["scope"],
                "relative_csv": relative_csv,
                "project": audit["project"],
                "train": audit["train"],
                "test": audit["test"],
                "filename": filename,
                "file_label": "True" if truthy_label(audit["file-level-ground-truth"]) else "False",
                "original_prediction_label": audit["original-prediction-label"],
                "line_recall20loc_v1": cache["line_recall20loc_v1"],
                "line_effort20recall_v1": cache["line_effort20recall_v1"],
                "has_line_bug": "True" if truthy_label(cache["has_line_bug"]) else "False",
            }
            for field_name in FEATURE_FIELDS:
                out[field_name] = fmt10(derived_file_feature(audit, field_name))
            rows.append(out)

    relative_csvs = sorted({row["relative_csv"] for row in rows})
    manifest_rows: List[Dict[str, Any]] = []
    for relative_csv in relative_csvs:
        split = build_split_for_relative(rows, relative_csv)
        manifest_rows.append(
            {
                "relative_csv": relative_csv,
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
        )

    meta_dir = output_root / "meta"
    write_csv(meta_dir / "file_meta_features.csv", META_FIELDS, rows)
    write_csv(meta_dir / "group_split_manifest.csv", MANIFEST_FIELDS, manifest_rows)
    write_leakage_audit(meta_dir / "leakage_audit.md", rows, manifest_rows)
    print(f"Wrote {meta_dir / 'file_meta_features.csv'}")
    print(f"Wrote {meta_dir / 'group_split_manifest.csv'}")
    print(f"Wrote {meta_dir / 'leakage_audit.md'}")


def write_leakage_audit(path: Path, rows: Sequence[Dict[str, str]], manifest_rows: Sequence[Dict[str, Any]]) -> None:
    total = len(rows)
    defects = sum(1 for row in rows if truthy_label(row["file_label"]))
    sample_unique = len({row["sample_id"] for row in rows})
    bad_manifests = [
        row for row in manifest_rows
        if row["meta_train_rows"] <= 0 or row["meta_val_rows"] <= 0 or row["meta_test_rows"] <= 0
    ]
    lines = [
        "# KFRank-AIFR v3 Leakage Audit",
        "",
        f"- total file samples: `{total}`",
        f"- defective file samples: `{defects}`",
        f"- unique sample_id count: `{sample_unique}`",
        f"- relative_csv groups: `{len(manifest_rows)}`",
        f"- invalid split groups: `{len(bad_manifests)}`",
        "",
        "## Rule Input Features",
        "",
        *[f"- `{field}`" for field in FEATURE_FIELDS],
        "",
        "## Label / Evaluation Fields",
        "",
        "- `file_label` is used only as supervised target and evaluation label.",
        "- `line_recall20loc_v1`, `line_effort20recall_v1`, and `has_line_bug` are evaluation-only fields.",
        "- No line-level label field is included in the rule input feature list.",
        "",
        "## Split Policy",
        "",
        "For each evaluated `relative_csv`, all rows with the same `test` release are excluded from meta-train/meta-val membership and rule learning.",
        "The validation release is selected deterministically from the remaining test releases by largest sample count.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def rows_to_arrays(rows: Sequence[Dict[str, str]]) -> Tuple[np.ndarray, np.ndarray]:
    x = np.asarray([[to_float(row[field_name]) for field_name in FEATURE_FIELDS] for row in rows], dtype=float)
    y = np.asarray([1 if truthy_label(row["file_label"]) else 0 for row in rows], dtype=np.int32)
    return x, y

