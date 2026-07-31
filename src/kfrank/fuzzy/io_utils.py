"""I/O and scalar helpers for KFRank-AIFR v3."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

def to_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return default if math.isnan(result) or math.isinf(result) else result


def truthy_label(value: Any) -> bool:
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no", ""}:
        return False
    return to_float(text) >= 0.5


def fmt(value: float) -> str:
    return "" if math.isnan(value) else f"{value:.6f}"


def fmt10(value: float) -> str:
    return f"{value:.10f}"


def clamp(value: float, low_value: float = 0.0, high_value: float = 1.0) -> float:
    return max(low_value, min(high_value, value))


def read_csv_rows(path: Path, max_rows: int | None = None) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for index, row in enumerate(csv.DictReader(handle), start=1):
            rows.append({key: (value if value is not None else "") for key, value in row.items()})
            if max_rows is not None and index >= max_rows:
                break
    return rows


def write_csv(path: Path, fields: Sequence[str], rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def parse_grid(text: str, cast: Any = float) -> List[Any]:
    return [cast(item.strip()) for item in text.split(",") if item.strip()]


def markdown_table(fields: Sequence[str], rows: Sequence[Dict[str, Any]]) -> str:
    lines = ["| " + " | ".join(fields) + " |"]
    lines.append("|" + "|".join(["---"] + ["---:"] * (len(fields) - 1)) + "|")
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(field, "")) for field in fields) + " |")
    return "\n".join(lines)

