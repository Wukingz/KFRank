"""Language-agnostic structural and lightweight data-flow line features."""

from __future__ import annotations

import math
import re
from typing import Dict, Mapping, Sequence

from .io_utils import clamp, to_float
from .line_features import enhanced_code_features
from .schema import LINE_FEATURE_FIELDS


STRUCTURAL_EXTRA_FIELDS = [
    "brace-depth-score",
    "paren-depth-score",
    "block-entry-score",
    "block-exit-score",
    "method-declaration-score",
    "constructor-call-score",
    "chained-call-score",
    "array-index-score",
    "comparison-chain-score",
    "boolean-chain-score",
    "null-guard-structural-score",
    "boundary-check-structural-score",
    "exception-path-structural-score",
    "resource-management-score",
    "synchronization-score",
    "mutation-structural-score",
    "variable-definition-score",
    "variable-use-score",
    "def-use-balance-score",
    "previous-control-context-score",
    "next-control-context-score",
    "long-expression-score",
    "cast-score",
    "ternary-score",
    "annotation-score",
]

STRUCTURAL_MODEL_FIELDS = [*LINE_FEATURE_FIELDS, *STRUCTURAL_EXTRA_FIELDS]

IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")
METHOD_DECL_RE = re.compile(
    r"(?:public|private|protected|static|final|synchronized|def|fun|function|void|[A-Z][A-Za-z_0-9<>\[\]]*)"
    r"(?:\s+[A-Za-z_][A-Za-z_0-9<>\[\]]*)?\s+[A-Za-z_][A-Za-z_0-9]*\s*\([^;]*\)\s*(?:\{|$)"
)
CONTROL_RE = re.compile(r"\b(if|else|for|while|switch|case|catch|try|finally|throw|return)\b")
NULL_GUARD_RE = re.compile(r"(?:==|!=)\s*null|\bnull\s*(?:==|!=)|\bNone\b|\bnil\b", re.I)
BOUNDARY_RE = re.compile(r"\b(size|length|index|offset|limit|count)\b|(?:<=|>=|<|>)\s*\w+", re.I)
EXCEPTION_RE = re.compile(r"\b(try|catch|finally|throw|throws|raise|rescue|ensure)\b", re.I)
RESOURCE_RE = re.compile(r"\b(close|dispose|release|shutdown|flush|commit|rollback)\s*\(|try\s*\(", re.I)
SYNC_RE = re.compile(r"\b(synchronized|lock|unlock|volatile|atomic|wait|notify|thread)\b", re.I)
ASSIGN_RE = re.compile(r"(?<![=!<>])=(?!=)|\+=|-=|\*=|/=|%=|\+\+|--")
CAST_RE = re.compile(r"\([A-Z][A-Za-z_0-9<>\[\].]*\)\s*[A-Za-z_(]|\bas\s+[A-Z][A-Za-z_0-9<>]*")
KEYWORDS = {
    "if", "else", "for", "while", "switch", "case", "catch", "try", "finally",
    "throw", "throws", "return", "new", "public", "private", "protected", "static",
    "final", "class", "interface", "def", "true", "false", "null", "none", "nil",
}


def _definition_and_use_counts(code: str) -> tuple[int, int]:
    identifiers = [token for token in IDENTIFIER_RE.findall(code) if token.lower() not in KEYWORDS]
    assignment = re.search(r"(?<![=!<>])=(?!=)|\+=|-=|\*=|/=|%=", code)
    if not assignment:
        return 0, len(identifiers)
    left = code[: assignment.start()]
    right = code[assignment.end() :]
    left_ids = [token for token in IDENTIFIER_RE.findall(left) if token.lower() not in KEYWORDS]
    right_ids = [token for token in IDENTIFIER_RE.findall(right) if token.lower() not in KEYWORDS]
    return (1 if left_ids else 0), len(right_ids)


def structural_file_features(rows: Sequence[Mapping[str, str]]) -> list[Dict[str, float]]:
    """Compute source-only structural features for one file in line order."""
    codes = [str(row.get("code-line", "")) for row in rows]
    before_depth: list[int] = []
    depth = 0
    for code in codes:
        before_depth.append(max(depth, 0))
        clean = re.sub(r"//.*$", "", code)
        depth += clean.count("{") - clean.count("}")

    outputs: list[Dict[str, float]] = []
    for index, code in enumerate(codes):
        stripped = code.strip()
        definitions, uses = _definition_and_use_counts(stripped)
        comparisons = len(re.findall(r"==|!=|<=|>=|(?<!<)<(?![=<])|(?<!>)>(?![=>])", stripped))
        booleans = len(re.findall(r"&&|\|\||\band\b|\bor\b", stripped, re.I))
        paren_depth = 0
        max_paren_depth = 0
        for char in stripped:
            if char == "(":
                paren_depth += 1
                max_paren_depth = max(max_paren_depth, paren_depth)
            elif char == ")":
                paren_depth = max(0, paren_depth - 1)
        previous = codes[index - 1] if index > 0 else ""
        following = codes[index + 1] if index + 1 < len(codes) else ""
        lexical = enhanced_code_features(stripped)
        outputs.append(
            {
                "brace-depth-score": clamp(before_depth[index] / 8.0),
                "paren-depth-score": clamp(max_paren_depth / 5.0),
                "block-entry-score": clamp(stripped.count("{") / 2.0),
                "block-exit-score": clamp(stripped.count("}") / 2.0),
                "method-declaration-score": 1.0 if METHOD_DECL_RE.search(stripped) else 0.0,
                "constructor-call-score": clamp(len(re.findall(r"\bnew\s+[A-Za-z_]", stripped)) / 2.0),
                "chained-call-score": clamp(len(re.findall(r"\.[A-Za-z_][A-Za-z_0-9]*\s*\(", stripped)) / 3.0),
                "array-index-score": clamp(len(re.findall(r"\[[^\]]+\]", stripped)) / 3.0),
                "comparison-chain-score": clamp(comparisons / 3.0),
                "boolean-chain-score": clamp(booleans / 3.0),
                "null-guard-structural-score": 1.0 if NULL_GUARD_RE.search(stripped) else 0.0,
                "boundary-check-structural-score": clamp(len(BOUNDARY_RE.findall(stripped)) / 3.0),
                "exception-path-structural-score": clamp(len(EXCEPTION_RE.findall(stripped)) / 2.0),
                "resource-management-score": clamp(len(RESOURCE_RE.findall(stripped)) / 2.0),
                "synchronization-score": clamp(len(SYNC_RE.findall(stripped)) / 2.0),
                "mutation-structural-score": clamp(len(ASSIGN_RE.findall(stripped)) / 3.0),
                "variable-definition-score": clamp(definitions),
                "variable-use-score": clamp(uses / 8.0),
                "def-use-balance-score": clamp((definitions + min(uses, 8)) / 9.0),
                "previous-control-context-score": 1.0 if CONTROL_RE.search(previous) else 0.0,
                "next-control-context-score": 1.0 if CONTROL_RE.search(following) else 0.0,
                "long-expression-score": clamp(len(stripped) / 160.0),
                "cast-score": clamp(len(CAST_RE.findall(stripped)) / 2.0),
                "ternary-score": clamp(stripped.count("?") / 2.0),
                "annotation-score": 1.0 if stripped.startswith("@") else 0.0,
                **lexical,
            }
        )
    return outputs


def merge_model_features(
    row: Mapping[str, str], structural: Mapping[str, float]
) -> Dict[str, float]:
    return {
        **{field: clamp(to_float(row.get(field, "0"))) for field in LINE_FEATURE_FIELDS},
        **{field: clamp(float(structural.get(field, 0.0))) for field in STRUCTURAL_EXTRA_FIELDS},
    }


def structural_model_rows(rows: Sequence[Mapping[str, str]]) -> list[Dict[str, float]]:
    """Reconstruct v5 line features and append structural features."""
    if not rows:
        return []
    loc = len(rows)
    base = [
        clamp(
            to_float(
                row.get(
                    "base-risk-normalized",
                    row.get("base-line-attention-score", row.get("line-attention-score", "0")),
                )
            )
        )
        for row in rows
    ]
    order = sorted(range(loc), key=lambda index: base[index], reverse=True)
    rank_by_index = {index: rank for rank, index in enumerate(order, start=1)}
    top20 = max(1, int(math.ceil(0.2 * loc)))
    structural = structural_file_features(rows)
    output: list[Dict[str, float]] = []
    for index, row in enumerate(rows):
        left = max(0, index - 2)
        right = min(loc, index + 3)
        neighbors = [base[item] for item in range(left, right) if item != index]
        neighbor_max = max(neighbors) if neighbors else base[index]
        neighbor_mean = sum(neighbors) / len(neighbors) if neighbors else base[index]
        high_neighbors = sum(value >= 0.80 for value in neighbors)
        rank = rank_by_index[index]
        attention_rank = 1.0 - ((rank - 1) / max(loc - 1, 1))
        lexical = enhanced_code_features(str(row.get("code-line", "")))
        reconstructed: Dict[str, float] = {
            "base-risk-normalized": base[index],
            "fuzzy-score": clamp(to_float(row.get("fuzzy-score", "0"))),
            "final-line-risk": clamp(to_float(row.get("final-line-risk", row.get("line-attention-score", "0")))),
            "file-risk-score": clamp(to_float(row.get("file-risk-score", row.get("prediction-prob", "0")))),
            "neighbor-risk-score": clamp(to_float(row.get("neighbor-risk-score", "0"))),
            "complexity-score": clamp(to_float(row.get("complexity-score", "0"))),
            "control-score": clamp(to_float(row.get("control-score", "0"))),
            "suspicious-score": clamp(to_float(row.get("suspicious-score", "0"))),
            "non-code-score": clamp(to_float(row.get("non-code-score", "0"))),
            "line-position-score": clamp(index / max(loc - 1, 1)),
            "file-loc-score": clamp(loc / 500.0),
            "attention-rank-score": clamp(attention_rank),
            "top20loc-indicator": 1.0 if rank <= top20 else 0.0,
            "neighbor-max-risk": clamp(neighbor_max),
            "neighbor-delta-risk": clamp((base[index] - neighbor_mean + 1.0) / 2.0),
            "local-risk-peak-score": clamp(max(0.0, base[index] - neighbor_max) * 2.0),
            "file-risk-rank-percentile": clamp(attention_rank),
            "same-file-high-risk-context": clamp(high_neighbors / max(len(neighbors), 1)),
            **lexical,
            **structural[index],
        }
        output.append({field: clamp(reconstructed.get(field, 0.0)) for field in STRUCTURAL_MODEL_FIELDS})
    return output
