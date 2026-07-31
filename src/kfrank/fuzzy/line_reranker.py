"""Line-level formula scoring for the KFRank-AIFR dual branch."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence

from .io_utils import clamp, read_csv_rows, to_float


def discover_prediction_csvs(root: Path) -> List[Path]:
    paths: List[Path] = []
    for subdir in ("within-release", "cross-release"):
        paths.extend(sorted((root / subdir).rglob("*.csv")))
    return paths


def select_prediction_csvs(root: Path, max_splits: int | None = None) -> List[Path]:
    paths = discover_prediction_csvs(root)
    if max_splits is None:
        return paths
    within = [path for path in paths if path.relative_to(root).parts[0] == "within-release"]
    cross = [path for path in paths if path.relative_to(root).parts[0] == "cross-release"]
    selected: List[Path] = []
    while len(selected) < max_splits and (within or cross):
        if within and len(selected) < max_splits:
            selected.append(within.pop(0))
        if cross and len(selected) < max_splits:
            selected.append(cross.pop(0))
    return selected


def relative_csv(root: Path, path: Path) -> str:
    return str(path.relative_to(root)).replace("\\", "/")


def row_scope_project(root: Path, path: Path, first_row: Dict[str, Any]) -> tuple[str, str]:
    rel_parts = path.relative_to(root).parts
    scope = rel_parts[0] if rel_parts else str(first_row.get("scope", ""))
    project = str(first_row.get("project", ""))
    if scope == "cross-release" and len(rel_parts) > 1:
        project = rel_parts[1]
    return scope, project


def load_line_rows(root: Path, max_splits: int | None = None) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for path in select_prediction_csvs(root, max_splits):
        csv_rows = read_csv_rows(path)
        if not csv_rows:
            continue
        scope, project = row_scope_project(root, path, csv_rows[0])
        rel = relative_csv(root, path)
        for row in csv_rows:
            rows.append(
                {
                    **row,
                    "scope": scope,
                    "project": project,
                    "relative_csv": rel,
                    "file_label": row.get("file-level-ground-truth", row.get("file_label", "")),
                    "original_prediction_prob": row.get("original-prediction-prob", row.get("prediction-prob", row.get("file_score", "0"))),
                }
            )
    return rows


def base_risk(row: Dict[str, Any]) -> float:
    return to_float(row.get("base-risk-normalized", row.get("line-attention-score", 0.0)))


def fuzzy_risk(row: Dict[str, Any]) -> float:
    return to_float(row.get("fuzzy-score", row.get("final-line-risk", row.get("line-attention-score", 0.0))))


def line_context_gate(row: Dict[str, Any]) -> float:
    return clamp(
        max(
            base_risk(row),
            to_float(row.get("neighbor-risk-score", 0.0)),
            to_float(row.get("suspicious-score", 0.0)),
            to_float(row.get("control-score", 0.0)),
        )
        * (1.0 - to_float(row.get("non-code-score", 0.0)))
    )


def suspicious_control_gate(
    row: Dict[str, Any],
    *,
    suspicious_boost: float,
    control_boost: float,
    neighbor_weight: float,
    non_code_penalty: float,
) -> float:
    signal = max(
        suspicious_boost * to_float(row.get("suspicious-score", 0.0)),
        control_boost * to_float(row.get("control-score", 0.0)),
        neighbor_weight * to_float(row.get("neighbor-risk-score", 0.0)),
    )
    return clamp(signal * (1.0 - non_code_penalty * to_float(row.get("non-code-score", 0.0))))


def score_line_row(
    row: Dict[str, Any],
    *,
    line_formula: str,
    alpha: float,
    file_prior_weight: float,
    suspicious_boost: float,
    control_boost: float,
    neighbor_weight: float,
    non_code_penalty: float,
) -> float:
    base = base_risk(row)
    fuzzy = fuzzy_risk(row)
    file_prior = to_float(row.get("calibrated_file_prob", row.get("original_prediction_prob", 0.0)))
    if line_formula == "line_formula_A":
        return clamp(base)
    if line_formula == "line_formula_B":
        return clamp((1.0 - alpha) * base + alpha * fuzzy)
    if line_formula == "line_formula_C":
        return clamp(0.60 * base + 0.25 * fuzzy + file_prior_weight * file_prior * line_context_gate(row))
    if line_formula == "line_formula_D":
        gate = suspicious_control_gate(
            row,
            suspicious_boost=suspicious_boost,
            control_boost=control_boost,
            neighbor_weight=neighbor_weight,
            non_code_penalty=non_code_penalty,
        )
        return clamp(0.55 * base + 0.30 * fuzzy + 0.15 * gate)
    raise ValueError(f"Unknown line formula: {line_formula}")


def score_line_rows(
    rows: Sequence[Dict[str, Any]],
    *,
    line_formula: str,
    alpha: float,
    file_prior_weight: float,
    suspicious_boost: float,
    control_boost: float,
    neighbor_weight: float,
    non_code_penalty: float,
    calibrated_by_key: Dict[tuple[str, str], float] | None = None,
) -> List[Dict[str, Any]]:
    scored: List[Dict[str, Any]] = []
    for row in rows:
        output = dict(row)
        key = (str(output.get("relative_csv", "")), str(output.get("filename", "")))
        if calibrated_by_key and key in calibrated_by_key:
            output["calibrated_file_prob"] = calibrated_by_key[key]
        else:
            output["calibrated_file_prob"] = output.get("original_prediction_prob", output.get("prediction-prob", "0"))
        output["final_line_score"] = score_line_row(
            output,
            line_formula=line_formula,
            alpha=alpha,
            file_prior_weight=file_prior_weight,
            suspicious_boost=suspicious_boost,
            control_boost=control_boost,
            neighbor_weight=neighbor_weight,
            non_code_penalty=non_code_penalty,
        )
        return_row = output
        scored.append(return_row)
    return scored
