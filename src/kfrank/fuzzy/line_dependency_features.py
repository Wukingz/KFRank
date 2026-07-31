"""Source-linked dependency graph features for line-level reranking.

Unlike the existing fixed-window neighbourhood features, these signals connect
non-adjacent lines that share identifiers, definitions/uses, or a lexical code
block.  Graph construction is label-free and uses only source text plus the
frozen base line risk supplied by LineCodeGSeq.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Dict, Mapping, Sequence

from .io_utils import clamp, to_float
from .structural_line_features import STRUCTURAL_MODEL_FIELDS, structural_model_rows


DEPENDENCY_EXTRA_FIELDS = [
    "identifier-graph-degree-score",
    "identifier-graph-risk-mean",
    "identifier-graph-risk-max",
    "identifier-graph-risk-lift",
    "prior-definition-risk-score",
    "forward-use-risk-score",
    "block-risk-mean",
    "block-risk-max",
    "block-risk-lift",
    "dependency-diffusion-score",
]
DEPENDENCY_MODEL_FIELDS = [*STRUCTURAL_MODEL_FIELDS, *DEPENDENCY_EXTRA_FIELDS]

IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")
ASSIGN_RE = re.compile(r"(?<![=!<>])=(?!=)|\+=|-=|\*=|/=|%=")
METHOD_RE = re.compile(
    r"(?:public|private|protected|static|final|synchronized|def|void|[A-Z][A-Za-z_0-9<>\[\]]*)"
    r"(?:\s+[A-Za-z_][A-Za-z_0-9<>\[\]]*)?\s+[A-Za-z_][A-Za-z_0-9]*\s*\([^;]*\)\s*(?:\{|$)"
)
KEYWORDS = {
    "abstract", "assert", "boolean", "break", "byte", "case", "catch", "char",
    "class", "const", "continue", "default", "do", "double", "else", "enum",
    "extends", "false", "final", "finally", "float", "for", "goto", "if",
    "implements", "import", "instanceof", "int", "interface", "long", "native",
    "new", "null", "package", "private", "protected", "public", "return", "short",
    "static", "strictfp", "super", "switch", "synchronized", "this", "throw",
    "throws", "transient", "true", "try", "void", "volatile", "while", "def",
}


def _clean_code(code: str) -> str:
    code = re.sub(r"//.*$", "", code)
    code = re.sub(r'"(?:\\.|[^"\\])*"', '""', code)
    code = re.sub(r"'(?:\\.|[^'\\])*'", "''", code)
    return code


def _identifiers(code: str) -> set[str]:
    return {
        token for token in IDENTIFIER_RE.findall(code)
        if token.lower() not in KEYWORDS and len(token) > 1
    }


def _definition_and_uses(code: str) -> tuple[set[str], set[str]]:
    identifiers = _identifiers(code)
    assignment = ASSIGN_RE.search(code)
    if not assignment:
        return set(), identifiers
    left = [
        token for token in IDENTIFIER_RE.findall(code[: assignment.start()])
        if token in identifiers
    ]
    definitions = {left[-1]} if left else set()
    return definitions, identifiers - definitions


def _block_ids(codes: Sequence[str]) -> list[int]:
    """Create stable lexical method/block groups without a language parser."""
    result: list[int] = []
    depth = 0
    method_id = 0
    for code in codes:
        clean = _clean_code(code)
        if METHOD_RE.search(clean) and depth <= 2:
            method_id += 1
        # The method id prevents unrelated methods at the same brace depth from
        # being pooled; coarse depth buckets retain nested control context.
        result.append(method_id * 16 + min(max(depth, 0), 15))
        depth += clean.count("{") - clean.count("}")
    return result


def dependency_file_features(
    rows: Sequence[Mapping[str, str]],
    base_scores: Sequence[float] | None = None,
    max_link_distance: int = 50,
) -> list[Dict[str, float]]:
    """Compute label-free source-linked risk features for one file."""
    if not rows:
        return []
    codes = [_clean_code(str(row.get("code-line", ""))) for row in rows]
    if base_scores is None:
        base = [
            clamp(to_float(row.get("base-risk-normalized", row.get("fuzzy-score", "0"))))
            for row in rows
        ]
    else:
        if len(base_scores) != len(rows):
            raise ValueError("base_scores and rows have different lengths")
        base = [clamp(float(value)) for value in base_scores]
    identifiers = [_identifiers(code) for code in codes]
    definitions_and_uses = [_definition_and_uses(code) for code in codes]
    occurrences: Dict[str, list[int]] = defaultdict(list)
    definitions: Dict[str, list[int]] = defaultdict(list)
    for index, tokens in enumerate(identifiers):
        for token in tokens:
            occurrences[token].append(index)
        for token in definitions_and_uses[index][0]:
            definitions[token].append(index)
    # Very common identifiers behave like stop words and create spurious hubs.
    max_frequency = max(5, int(math.ceil(0.25 * len(rows))))
    informative = {
        token for token, indices in occurrences.items()
        if 1 < len(indices) <= max_frequency
    }
    block_ids = _block_ids(codes)
    block_members: Dict[int, list[int]] = defaultdict(list)
    for index, block_id in enumerate(block_ids):
        block_members[block_id].append(index)

    output: list[Dict[str, float]] = []
    for index, tokens in enumerate(identifiers):
        neighbor_weight: Dict[int, float] = defaultdict(float)
        for token in tokens & informative:
            frequency = len(occurrences[token])
            inverse_frequency = math.log1p(len(rows) / frequency)
            for other in occurrences[token]:
                distance = abs(other - index)
                if other == index or distance > max_link_distance:
                    continue
                neighbor_weight[other] += inverse_frequency / (1.0 + distance / 5.0)
        if neighbor_weight:
            total_weight = sum(neighbor_weight.values())
            graph_mean = sum(base[other] * weight for other, weight in neighbor_weight.items()) / total_weight
            graph_max = max(base[other] for other in neighbor_weight)
        else:
            graph_mean = base[index]
            graph_max = base[index]

        definitions_here, uses_here = definitions_and_uses[index]
        prior_definition_risks: list[float] = []
        for token in uses_here:
            prior = [item for item in definitions.get(token, []) if item < index]
            if prior:
                source = prior[-1]
                prior_definition_risks.append(base[source] / (1.0 + (index - source) / 20.0))
        forward_use_risks: list[float] = []
        for token in definitions_here:
            following = [
                item for item in occurrences.get(token, [])
                if index < item <= index + max_link_distance
            ]
            forward_use_risks.extend(
                base[item] / (1.0 + (item - index) / 20.0) for item in following
            )

        block_indices = block_members[block_ids[index]]
        block_mean = sum(base[item] for item in block_indices) / len(block_indices)
        block_max = max(base[item] for item in block_indices)
        prior_risk = max(prior_definition_risks, default=0.0)
        forward_risk = max(forward_use_risks, default=0.0)
        linked_risk = max(graph_mean, prior_risk, forward_risk)
        diffusion = 0.55 * base[index] + 0.30 * linked_risk + 0.15 * block_mean
        output.append(
            {
                "identifier-graph-degree-score": clamp(len(neighbor_weight) / 12.0),
                "identifier-graph-risk-mean": clamp(graph_mean),
                "identifier-graph-risk-max": clamp(graph_max),
                "identifier-graph-risk-lift": clamp((graph_mean - base[index] + 1.0) / 2.0),
                "prior-definition-risk-score": clamp(prior_risk),
                "forward-use-risk-score": clamp(forward_risk),
                "block-risk-mean": clamp(block_mean),
                "block-risk-max": clamp(block_max),
                "block-risk-lift": clamp((block_mean - base[index] + 1.0) / 2.0),
                "dependency-diffusion-score": clamp(diffusion),
            }
        )
    return output


def dependency_model_rows(rows: Sequence[Mapping[str, str]]) -> list[Dict[str, float]]:
    """Append source-linked graph signals to the existing structural features."""
    structural = structural_model_rows(rows)
    base = [item["base-risk-normalized"] for item in structural]
    dependency = dependency_file_features(rows, base)
    return [
        {
            **{field: structural[index][field] for field in STRUCTURAL_MODEL_FIELDS},
            **{field: dependency[index][field] for field in DEPENDENCY_EXTRA_FIELDS},
        }
        for index in range(len(rows))
    ]

