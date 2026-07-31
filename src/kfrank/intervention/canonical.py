"""Canonical identities, encodings, and hashes for E1."""

from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import PurePosixPath
from typing import Iterable, Mapping, Sequence

US = "\x1f"


def normalize_relative(value: str) -> str:
    value = value.replace("\\", "/")
    normalized = str(PurePosixPath(value))
    if normalized.startswith("/") or normalized == ".." or normalized.startswith("../"):
        raise ValueError(f"not a normalized relative path: {value!r}")
    return normalized


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def release_key(relative_csv: str) -> str:
    return normalize_relative(relative_csv)


def file_key(release: str, filename: str) -> str:
    return sha256_text(release_key(release) + US + normalize_relative(filename))


def line_key(file_identity: str, original_line_ordinal: int) -> str:
    if original_line_ordinal < 0:
        raise ValueError("original_line_ordinal must be nonnegative")
    return sha256_text(file_identity + US + str(int(original_line_ordinal)))


def canonical_json_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True,
                       separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def float64_le(value: float) -> bytes:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("non-finite float forbidden")
    return struct.pack("<d", value)


def projection_hash(rows: Iterable[Mapping[str, object]], primary_key: Sequence[str],
                    float_fields: Sequence[str] = ()) -> str:
    ordered = sorted(rows, key=lambda row: tuple(str(row[key]).encode("utf-8") for key in primary_key))
    digest = hashlib.sha256()
    for row in ordered:
        for key in sorted(row):
            digest.update(key.encode("utf-8") + b"\x00")
            value = row[key]
            if key in float_fields:
                digest.update(float64_le(float(value)))
            else:
                digest.update(canonical_json_bytes(value))
    return digest.hexdigest()


def assert_unique(rows: Iterable[Mapping[str, object]], keys: Sequence[str]) -> None:
    seen: set[tuple[object, ...]] = set()
    for row in rows:
        identity = tuple(row[key] for key in keys)
        if identity in seen:
            raise ValueError(f"duplicate identity: {identity!r}")
        seen.add(identity)

