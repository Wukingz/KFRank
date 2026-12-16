"""Line-level feature helpers shared by KFRank-AIFR rerankers."""

from __future__ import annotations

import math
import re
from statistics import mean
from typing import Dict, Sequence, Tuple

from .io_utils import clamp

CONTROL_RE = re.compile(r"\b(if|else|for|while|switch|case|catch|throw|throws|return|try|finally)\b")
SUSPICIOUS_RE = re.compile(
    r"(==|!=|&&|\|\||<=|>=|\bnull\b|\bexception\b|\berror\b|\bindex\b|\bsize\b|\blength\b|"
    r"\bcast\b|\bparse\b|\bcontains\b|\bequals\b|\bget\b|\bset\b|\bremove\b|\bclose\b)",
    re.IGNORECASE,
)
TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|\d+|==|!=|<=|>=|&&|\|\||[+\-*/%<>!=]=?|[(){}\[\].,;:]")
OPERATOR_RE = re.compile(r"==|!=|<=|>=|&&|\|\||[+\-*/%<>!=]=?")
BUG_TOKEN_RE = re.compile(
    r"\b(bug|fix|fixed|fault|fail|failed|failure|wrong|invalid|missing|overflow|underflow|"
    r"leak|race|deadlock|timeout|corrupt|unsafe|assert|todo|fixme)\b",
    re.IGNORECASE,
)
EXCEPTION_ERROR_RE = re.compile(r"\b(exception|error|throw|throws|catch|try|finally|fail|fatal)\b", re.IGNORECASE)
NULL_BOUNDARY_RE = re.compile(r"\b(null|none|empty|size|length|index|bounds?|range|offset|limit|count)\b", re.IGNORECASE)
API_CALL_RE = re.compile(r"\.[A-Za-z_][A-Za-z_0-9]*\s*\(|\b[A-Za-z_][A-Za-z_0-9]*\s*\(")
ASSIGNMENT_RE = re.compile(r"(?<![=!<>])=(?!=)|\+=|-=|\*=|/=|%=|\+\+|--")
BRANCH_RE = re.compile(r"\b(if|else|switch|case|catch|\?)\b")
LOOP_RE = re.compile(r"\b(for|while|do|foreach|iterator|next)\b", re.IGNORECASE)
RETURN_THROW_RE = re.compile(r"\b(return|throw|throws|raise)\b", re.IGNORECASE)
IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")
NUMERIC_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
PUNCTUATION_RE = re.compile(r"[{}()\[\].,;:+\-*/%<>=!&|?]")


def minmax_normalize(values: Sequence[float]) -> list[float]:
    if not values:
        return []
    low = min(values)
    high = max(values)
    if math.isclose(low, high):
        return [0.5 for _ in values]
    return [(value - low) / (high - low) for value in values]


def neighbor_scores(values: Sequence[float], radius: int = 2) -> list[float]:
    scores: list[float] = []
    for index in range(len(values)):
        left = max(0, index - radius)
        right = min(len(values), index + radius + 1)
        neighbors = [values[item] for item in range(left, right) if item != index]
        scores.append(mean(neighbors) if neighbors else values[index])
    return scores


def is_non_code_line(code: str) -> bool:
    stripped = code.strip()
    if not stripped:
        return True
    lower = stripped.lower()
    return (
        lower.startswith("//")
        or lower.startswith("/*")
        or lower.startswith("*")
        or lower.startswith("*/")
        or lower.startswith("package ")
        or lower.startswith("import ")
        or lower in {"{", "}", "};", ");"}
    )


def code_features(code: str) -> Tuple[float, float, float, float]:
    stripped = code.strip()
    if not stripped:
        return 0.0, 0.0, 0.0, 1.0
    tokens = TOKEN_RE.findall(stripped)
    operators = OPERATOR_RE.findall(stripped)
    nesting_chars = stripped.count("(") + stripped.count("[") + stripped.count("{")
    length_score = clamp(len(stripped) / 120.0)
    token_score = clamp(len(tokens) / 24.0)
    operator_score = clamp(len(operators) / 7.0)
    nesting_score = clamp(nesting_chars / 6.0)
    complexity = clamp(0.35 * length_score + 0.25 * token_score + 0.25 * operator_score + 0.15 * nesting_score)
    control = 1.0 if CONTROL_RE.search(stripped) else 0.0
    suspicious = clamp(len(SUSPICIOUS_RE.findall(stripped)) / 3.0)
    non_code = 1.0 if is_non_code_line(stripped) else 0.0
    return complexity, control, suspicious, non_code


def enhanced_code_features(code: str) -> Dict[str, float]:
    stripped = code.strip()
    if not stripped:
        return {
            "lexical-bug-token-score": 0.0,
            "exception-error-score": 0.0,
            "null-boundary-score": 0.0,
            "api-call-score": 0.0,
            "assignment-score": 0.0,
            "branch-condition-score": 0.0,
            "loop-score": 0.0,
            "return-throw-score": 0.0,
            "comment-blank-penalty": 1.0,
            "punctuation-density-score": 0.0,
            "identifier-density-score": 0.0,
            "numeric-literal-score": 0.0,
        }
    tokens = TOKEN_RE.findall(stripped)
    token_count = max(len(tokens), 1)
    identifiers = IDENTIFIER_RE.findall(stripped)
    punctuation = PUNCTUATION_RE.findall(stripped)
    lower = stripped.lower()
    is_comment = (
        lower.startswith("//")
        or lower.startswith("/*")
        or lower.startswith("*")
        or lower.startswith("*/")
    )
    return {
        "lexical-bug-token-score": clamp(len(BUG_TOKEN_RE.findall(stripped)) / 2.0),
        "exception-error-score": clamp(len(EXCEPTION_ERROR_RE.findall(stripped)) / 2.0),
        "null-boundary-score": clamp(len(NULL_BOUNDARY_RE.findall(stripped)) / 3.0),
        "api-call-score": clamp(len(API_CALL_RE.findall(stripped)) / 4.0),
        "assignment-score": clamp(len(ASSIGNMENT_RE.findall(stripped)) / 3.0),
        "branch-condition-score": clamp(len(BRANCH_RE.findall(stripped)) / 2.0),
        "loop-score": clamp(len(LOOP_RE.findall(stripped)) / 2.0),
        "return-throw-score": clamp(len(RETURN_THROW_RE.findall(stripped)) / 2.0),
        "comment-blank-penalty": 1.0 if is_comment else 0.0,
        "punctuation-density-score": clamp(len(punctuation) / token_count),
        "identifier-density-score": clamp(len(identifiers) / token_count),
        "numeric-literal-score": clamp(len(NUMERIC_RE.findall(stripped)) / 3.0),
    }
