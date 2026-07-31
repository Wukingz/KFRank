"""Label-free file features from source structure and line-risk propagation."""
from __future__ import annotations

import math
import re
from collections import Counter
from statistics import mean, pstdev
from typing import Dict, Mapping, Sequence

from .io_utils import clamp
from .line_dependency_features import (
    IDENTIFIER_RE, KEYWORDS, dependency_file_features,
)
from .structural_line_features import structural_model_rows


SOURCE_LINKED_FILE_FIELDS = [
    "source-code-density",
    "source-method-density",
    "source-control-density",
    "source-exception-density",
    "source-mutation-density",
    "source-definition-density",
    "source-use-density",
    "source-brace-depth-mean",
    "source-brace-depth-max",
    "source-identifier-richness",
    "source-identifier-entropy",
    "source-line-length-mean",
    "source-line-length-variation",
    "dependency-linked-line-ratio",
    "dependency-degree-mean",
    "dependency-risk-mean",
    "dependency-risk-max",
    "dependency-positive-lift-ratio",
    "dependency-definition-risk-mean",
    "dependency-forward-use-risk-mean",
    "dependency-block-heterogeneity",
    "dependency-diffusion-mean",
    "dependency-diffusion-max",
    "dependency-diffusion-excess",
    "risk-control-alignment",
    "risk-mutation-alignment",
    "risk-linked-concentration",
]


def _average(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _identifier_distribution(rows: Sequence[Mapping[str, str]]) -> tuple[float, float]:
    tokens = [
        token
        for row in rows
        for token in IDENTIFIER_RE.findall(str(row.get("code-line", "")))
        if token.lower() not in KEYWORDS and len(token) > 1
    ]
    if not tokens:
        return 0.0, 0.0
    counts = Counter(tokens)
    richness = len(counts) / len(tokens)
    if len(counts) == 1:
        entropy = 0.0
    else:
        total = float(len(tokens))
        entropy = -sum((count / total) * math.log(count / total) for count in counts.values())
        entropy /= math.log(len(counts))
    return clamp(richness), clamp(entropy)


def source_linked_file_features(rows: Sequence[Mapping[str, str]]) -> Dict[str, float]:
    """Aggregate interpretable source/dependency signals for one file.

    The function never reads file- or line-level labels.  Inputs are source
    text and frozen model/reranker scores available at inference time.
    """
    if not rows:
        return {field: 0.0 for field in SOURCE_LINKED_FILE_FIELDS}
    structural = structural_model_rows(rows)
    base = [item["base-risk-normalized"] for item in structural]
    dependency = dependency_file_features(rows, base)
    loc = len(rows)
    code_density = [1.0 - item["comment-blank-penalty"] for item in structural]
    method = [item["method-declaration-score"] for item in structural]
    control = [
        max(item["control-score"], item["branch-condition-score"], item["loop-score"])
        for item in structural
    ]
    exception = [
        max(item["exception-path-structural-score"], item["exception-error-score"])
        for item in structural
    ]
    mutation = [max(item["mutation-structural-score"], item["assignment-score"]) for item in structural]
    definitions = [item["variable-definition-score"] for item in structural]
    uses = [item["variable-use-score"] for item in structural]
    depth = [item["brace-depth-score"] for item in structural]
    linked = [item["identifier-graph-degree-score"] > 0.0 for item in dependency]
    graph_degree = [item["identifier-graph-degree-score"] for item in dependency]
    graph_risk = [item["identifier-graph-risk-mean"] for item in dependency]
    graph_max = [item["identifier-graph-risk-max"] for item in dependency]
    positive_lift = [item["identifier-graph-risk-lift"] > 0.5 + 1e-12 for item in dependency]
    definition_risk = [item["prior-definition-risk-score"] for item in dependency]
    forward_risk = [item["forward-use-risk-score"] for item in dependency]
    block_gap = [abs(item["block-risk-mean"] - base[index]) for index, item in enumerate(dependency)]
    diffusion = [item["dependency-diffusion-score"] for item in dependency]
    diffusion_excess = [max(0.0, diffusion[index] - base[index]) for index in range(loc)]
    line_lengths = [len(str(row.get("code-line", "")).strip()) for row in rows]
    richness, entropy = _identifier_distribution(rows)
    risk_mass = max(sum(base), 1e-12)
    features = {
        "source-code-density": _average(code_density),
        "source-method-density": _average(method),
        "source-control-density": _average(control),
        "source-exception-density": _average(exception),
        "source-mutation-density": _average(mutation),
        "source-definition-density": _average(definitions),
        "source-use-density": _average(uses),
        "source-brace-depth-mean": _average(depth),
        "source-brace-depth-max": max(depth, default=0.0),
        "source-identifier-richness": richness,
        "source-identifier-entropy": entropy,
        "source-line-length-mean": _average(line_lengths) / 120.0,
        "source-line-length-variation": (pstdev(line_lengths) if len(line_lengths) > 1 else 0.0) / 120.0,
        "dependency-linked-line-ratio": _average(linked),
        "dependency-degree-mean": _average(graph_degree),
        "dependency-risk-mean": _average(graph_risk),
        "dependency-risk-max": max(graph_max, default=0.0),
        "dependency-positive-lift-ratio": _average(positive_lift),
        "dependency-definition-risk-mean": _average(definition_risk),
        "dependency-forward-use-risk-mean": _average(forward_risk),
        "dependency-block-heterogeneity": _average(block_gap),
        "dependency-diffusion-mean": _average(diffusion),
        "dependency-diffusion-max": max(diffusion, default=0.0),
        "dependency-diffusion-excess": _average(diffusion_excess),
        "risk-control-alignment": sum(base[i] * control[i] for i in range(loc)) / risk_mass,
        "risk-mutation-alignment": sum(base[i] * mutation[i] for i in range(loc)) / risk_mass,
        "risk-linked-concentration": sum(base[i] for i in range(loc) if linked[i]) / risk_mass,
    }
    return {field: clamp(float(features[field])) for field in SOURCE_LINKED_FILE_FIELDS}
