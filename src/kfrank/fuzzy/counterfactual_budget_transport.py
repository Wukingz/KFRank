"""Counterfactual budget-swap IT2 fuzzy optimal transport for line ranking.

The implementation is deliberately independent of the file classifier.  It
accepts an already reconstructed v5.4 line anchor and either returns that
array byte-for-byte or applies a small set of disjoint rank swaps selected by
a binary MILP.  Labels are accepted only by the training-sample constructor;
the inference path has no label argument.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix


RELATIONS = ("solid", "dotted", "bold")
EVIDENCE_NAMES = (
    "data_cone_lift",
    "control_cone_lift",
    "sequence_cone_lift",
    "relation_agreement",
    "typed_centrality",
    "risky_motif",
    "graph_isolation",
    "noncode_conflict",
    "boundary_distance",
    "anchor_margin",
)
SWAP_FEATURE_NAMES = tuple(f"delta_{name}" for name in EVIDENCE_NAMES) + (
    "pdg_reachable",
    "shared_relation_fraction",
    "normalized_rank_gap",
    "anchor_score_gap",
)

_NODE_RE = re.compile(r"^\s*([\w.:-]+)\s+\[(.*)\]\s*;?\s*$", re.S)
_EDGE_RE = re.compile(r"^\s*([\w.:-]+)\s*->\s*([\w.:-]+)\s+\[(.*)\]\s*;?\s*$", re.S)
_STYLE_RE = re.compile(r"\bstyle\s*=\s*\"?([A-Za-z]+)\"?", re.I)
_LABEL_RE = re.compile(r"\blabel\s*=\s*\"((?:\\.|[^\"])*)\"", re.S)
_LINE_RANGE_RE = re.compile(r"<\s*(\d+)\s*(?:\.\.\.\s*(\d+)\s*)?>")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _stable_order(scores: Sequence[float]) -> np.ndarray:
    values = np.asarray(scores, dtype=float)
    return np.lexsort((np.arange(len(values)), -values)).astype(np.int64)


@dataclass(frozen=True)
class PDGLineGraph:
    line_count: int
    src: np.ndarray
    dst: np.ndarray
    relation: np.ndarray
    has_label: np.ndarray
    alignment_status: str
    source_path: str = ""
    dot_path: str = ""
    source_sha256: str = ""
    dot_sha256: str = ""
    line_text: Tuple[str, ...] = ()

    @property
    def available(self) -> bool:
        return self.alignment_status == "exact" and bool(self.dot_path)

    def relation_edges(self, relation: str) -> Tuple[np.ndarray, np.ndarray]:
        mask = self.relation == relation
        return self.src[mask], self.dst[mask]


def project_pdg_to_frozen_rows(
    graph: PDGLineGraph, line_numbers: Sequence[int]
) -> PDGLineGraph:
    """Project physical-source PDG lines onto the frozen CSV row sequence.

    LineCodeGSeq omits some physical lines but retains their original 1-based
    ``line-number``.  Projection is exact: duplicated, nonpositive, or
    out-of-source line numbers make the graph unavailable rather than invoking
    a heuristic alignment.
    """

    numbers = np.asarray(line_numbers, dtype=np.int64)
    if len(numbers) == 0:
        return PDGLineGraph(
            0, np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32),
            np.empty(0, dtype="U8"), np.empty(0, dtype=bool), "empty_frozen_rows",
            graph.source_path, graph.dot_path, graph.source_sha256, graph.dot_sha256, (),
        )
    if len(np.unique(numbers)) != len(numbers) or np.min(numbers) < 1 or np.max(numbers) > graph.line_count:
        return PDGLineGraph(
            len(numbers), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32),
            np.empty(0, dtype="U8"), np.empty(0, dtype=bool), "invalid_line_number_mapping",
            graph.source_path, graph.dot_path, graph.source_sha256, graph.dot_sha256, (),
        )
    physical_to_row = {int(number - 1): index for index, number in enumerate(numbers.tolist())}
    edges: set[Tuple[int, int, str, bool]] = set()
    for src, dst, relation, has_label in zip(
        graph.src.tolist(), graph.dst.tolist(), graph.relation.tolist(), graph.has_label.tolist()
    ):
        if src in physical_to_row and dst in physical_to_row:
            edges.add((physical_to_row[src], physical_to_row[dst], relation, bool(has_label)))
    ordered = sorted(edges, key=lambda item: (item[0], item[1], RELATIONS.index(item[2]), item[3]))
    texts = tuple(
        graph.line_text[number - 1] if number - 1 < len(graph.line_text) else ""
        for number in numbers.tolist()
    )
    return PDGLineGraph(
        len(numbers), np.asarray([item[0] for item in ordered], dtype=np.int32),
        np.asarray([item[1] for item in ordered], dtype=np.int32),
        np.asarray([item[2] for item in ordered], dtype="U8"),
        np.asarray([item[3] for item in ordered], dtype=bool),
        "exact", graph.source_path, graph.dot_path, graph.source_sha256, graph.dot_sha256, texts,
    )


@dataclass
class SwapAction:
    promote_index: int
    demote_index: int
    features: np.ndarray
    delta_recall: float | None = None
    delta_effort: float | None = None
    project: str = ""
    release: str = ""
    filename: str = ""
    sample_weight: float = 1.0


@dataclass(frozen=True)
class SwapIntervalPrediction:
    recall_lower: float
    recall_upper: float
    effort_lower: float
    effort_upper: float
    fou: float
    robust_weight: float
    rule_key: str
    support_projects: int
    support_records: int

    @property
    def recall_midpoint(self) -> float:
        return 0.5 * (self.recall_lower + self.recall_upper)

    @property
    def effort_midpoint(self) -> float:
        return 0.5 * (self.effort_lower + self.effort_upper)


@dataclass(frozen=True)
class RuleConsequent:
    key: str
    recall_lower: float
    recall_upper: float
    effort_lower: float
    effort_upper: float
    support_projects: int
    support_records: int


@dataclass
class RerankResult:
    scores: np.ndarray
    swaps: List[Tuple[int, int]]
    explanations: List[Mapping[str, object]]
    fallback_reason: str | None


def _logical_dot_statements(text: str) -> Iterable[str]:
    pending = ""
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith(("digraph", "subgraph", "label =", "}")):
            continue
        pending = f"{pending} {stripped}".strip()
        if "];" in pending or pending.endswith("]"):
            yield pending
            pending = ""
    if pending:
        yield pending


def _node_lines(attributes: str, line_count: int) -> Tuple[int, ...]:
    label_match = _LABEL_RE.search(attributes)
    if not label_match:
        return ()
    ranges = _LINE_RANGE_RE.findall(label_match.group(1))
    if not ranges:
        return ()
    start_text, end_text = ranges[-1]
    start = int(start_text)
    end = int(end_text or start_text)
    if start > end:
        start, end = end, start
    start = max(start, 1)
    end = min(end, line_count)
    if start > end:
        return ()
    return tuple(range(start - 1, end))


def parse_pdg_dot(
    dot_path: Path,
    source_path: Path,
    *,
    expected_line_count: int | None = None,
) -> PDGLineGraph:
    """Parse the three real DOT relations and expand range nodes to lines."""

    source_text = source_path.read_text(encoding="utf-8", errors="replace")
    lines = tuple(source_text.splitlines())
    line_count = len(lines)
    if expected_line_count is not None and line_count != int(expected_line_count):
        return PDGLineGraph(
            int(expected_line_count), np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32), np.empty(0, dtype="U8"),
            np.empty(0, dtype=bool), "source_line_count_mismatch",
            str(source_path), str(dot_path), _sha256(source_path), _sha256(dot_path), lines,
        )
    text = dot_path.read_text(encoding="utf-8", errors="replace")
    nodes: Dict[str, Tuple[int, ...]] = {}
    raw_edges: List[Tuple[str, str, str, bool]] = []
    for statement in _logical_dot_statements(text):
        edge = _EDGE_RE.match(statement)
        if edge:
            style_match = _STYLE_RE.search(edge.group(3))
            style = style_match.group(1).lower() if style_match else ""
            if style in RELATIONS:
                label_match = _LABEL_RE.search(edge.group(3))
                label = label_match.group(1).strip() if label_match else ""
                raw_edges.append((edge.group(1), edge.group(2), style, bool(label)))
            continue
        node = _NODE_RE.match(statement)
        if node:
            nodes[node.group(1)] = _node_lines(node.group(2), line_count)
    expanded: set[Tuple[int, int, str, bool]] = set()
    for left, right, relation, has_label in raw_edges:
        for src in nodes.get(left, ()):
            for dst in nodes.get(right, ()):
                if 0 <= src < line_count and 0 <= dst < line_count:
                    expanded.add((src, dst, relation, has_label))
    ordered = sorted(expanded, key=lambda item: (item[0], item[1], RELATIONS.index(item[2]), item[3]))
    return PDGLineGraph(
        line_count,
        np.asarray([item[0] for item in ordered], dtype=np.int32),
        np.asarray([item[1] for item in ordered], dtype=np.int32),
        np.asarray([item[2] for item in ordered], dtype="U8"),
        np.asarray([item[3] for item in ordered], dtype=bool),
        "exact",
        str(source_path), str(dot_path), _sha256(source_path), _sha256(dot_path), lines,
    )


def locate_pdg_graph(
    pdg_root: Path,
    project: str,
    release: str,
    filename: str,
    *,
    expected_line_count: int | None = None,
) -> PDGLineGraph:
    relative = Path(filename.replace("\\", "/"))
    base = pdg_root / f"gnn_{project}_original_pdg_cache" / project / release
    source = base / relative
    dot = source.with_name(source.stem + "_pdg.dot")
    line_count = int(expected_line_count or 0)
    if not source.is_file():
        return PDGLineGraph(
            line_count, np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32),
            np.empty(0, dtype="U8"), np.empty(0, dtype=bool), "missing_source",
            str(source), str(dot), line_text=(),
        )
    source_lines = tuple(source.read_text(encoding="utf-8", errors="replace").splitlines())
    if not dot.is_file():
        return PDGLineGraph(
            len(source_lines), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32),
            np.empty(0, dtype="U8"), np.empty(0, dtype=bool), "missing_pdg",
            str(source), str(dot), _sha256(source), "", source_lines,
        )
    return parse_pdg_dot(dot, source, expected_line_count=expected_line_count)


def _adjacency(graph: PDGLineGraph, relation: str) -> Tuple[List[List[int]], List[List[int]]]:
    outgoing = [[] for _ in range(graph.line_count)]
    incoming = [[] for _ in range(graph.line_count)]
    src, dst = graph.relation_edges(relation)
    for left, right in zip(src.tolist(), dst.tolist()):
        outgoing[left].append(right)
        incoming[right].append(left)
    return outgoing, incoming


def _cone_lift(scores: np.ndarray, outgoing: Sequence[Sequence[int]], incoming: Sequence[Sequence[int]]) -> np.ndarray:
    # Three typed risk-propagation steps are the weighted cone statistic.  This
    # is equivalent to a random-walk cone average and avoids one BFS per line.
    neighbors = [tuple(dict.fromkeys(tuple(outgoing[i]) + tuple(incoming[i]))) for i in range(len(scores))]
    current = np.asarray(scores, dtype=float)
    accumulated = np.zeros(len(scores), dtype=float)
    normalizer = 0.0
    for depth in range(1, 4):
        propagated = np.asarray([
            float(np.mean(current[list(items)])) if items else float(current[index])
            for index, items in enumerate(neighbors)
        ])
        weight = math.exp(-depth)
        accumulated += weight * propagated
        normalizer += weight
        current = propagated
    return np.maximum(0.0, accumulated / max(normalizer, 1e-12) - scores)


def compute_line_evidence(anchor_scores: Sequence[float], graph: PDGLineGraph) -> np.ndarray:
    """Compress typed graph and source evidence into ten bounded semantic axes."""

    scores = np.asarray(anchor_scores, dtype=float)
    n = len(scores)
    if graph.line_count != n:
        raise ValueError("graph and anchor line counts differ")
    order = _stable_order(scores)
    positions = np.empty(n, dtype=np.int64)
    positions[order] = np.arange(n)
    k = max(1, int(math.ceil(0.20 * n)))
    axes = np.zeros((n, len(EVIDENCE_NAMES)), dtype=np.float64)
    typed_degrees = np.zeros((n, 3), dtype=float)
    incident = np.zeros((n, 3), dtype=bool)
    for relation_index, relation in enumerate(RELATIONS):
        outgoing, incoming = _adjacency(graph, relation)
        axes[:, relation_index] = _cone_lift(scores, outgoing, incoming)
        degrees = np.asarray([len(outgoing[i]) + len(incoming[i]) for i in range(n)], dtype=float)
        typed_degrees[:, relation_index] = degrees
        incident[:, relation_index] = degrees > 0
    axes[:, 3] = np.mean(incident, axis=1) * np.mean(axes[:, :3] > 0, axis=1)
    degree_scale = np.maximum(np.percentile(typed_degrees, 95, axis=0), 1.0)
    normalized_degree = np.clip(typed_degrees / degree_scale, 0.0, 1.0)
    axes[:, 4] = 0.6 * np.mean(normalized_degree, axis=1) + 0.4 * np.min(
        np.stack([np.sum(incident, axis=1) / 3.0, np.ones(n)], axis=1), axis=1
    )
    texts = list(graph.line_text) if graph.line_text else [""] * n
    if len(texts) < n:
        texts.extend([""] * (n - len(texts)))
    risky_patterns = re.compile(
        r"\b(if|else|switch|case|catch|throw|try|finally|return|while|for|new|set|get|add|remove|close|null)\b|[=!<>]=|\[[^]]+\]",
        re.I,
    )
    noncode_patterns = re.compile(r"^\s*(?://|/\*|\*|\*/|$|[{};]+\s*$|(?:public|private|protected)?\s*(?:class|interface|enum)\b)")
    risky = np.asarray([min(len(risky_patterns.findall(text)) / 3.0, 1.0) for text in texts[:n]])
    noncode = np.asarray([bool(noncode_patterns.search(text)) for text in texts[:n]], dtype=float)
    axes[:, 5] = np.clip(0.5 * risky + 0.3 * axes[:, 3] + 0.2 * normalized_degree[:, 0], 0.0, 1.0)
    graph_support = np.clip(np.max(axes[:, :3], axis=1) + 0.25 * axes[:, 3] + 0.25 * axes[:, 4], 0, 1)
    score_rank = 1.0 - positions / max(n - 1, 1)
    axes[:, 6] = np.clip(score_rank * (1.0 - graph_support), 0.0, 1.0)
    axes[:, 7] = np.clip(noncode * score_rank, 0.0, 1.0)
    axes[:, 8] = np.clip(np.abs(positions - (k - 0.5)) / max(n, 1), 0.0, 1.0)
    boundary_score = float(scores[order[min(k - 1, n - 1)]])
    scale = max(float(np.ptp(scores)), 1e-12)
    axes[:, 9] = np.clip((scores - boundary_score) / scale, -1.0, 1.0)
    return np.nan_to_num(axes, nan=0.0, posinf=1.0, neginf=-1.0)


def _reachable_with_types(graph: PDGLineGraph, start: int, target: int, max_hops: int = 3) -> Tuple[float, float]:
    if start == target:
        return 1.0, 1.0
    used: set[str] = set()
    adjacency: List[List[Tuple[int, str]]] = [[] for _ in range(graph.line_count)]
    for left, right, relation in zip(graph.src.tolist(), graph.dst.tolist(), graph.relation.tolist()):
        adjacency[left].append((right, relation)); adjacency[right].append((left, relation))
    queue = deque([(start, 0, frozenset())])
    seen = {(start, 0)}
    while queue:
        node, depth, relations = queue.popleft()
        if depth >= max_hops:
            continue
        for neighbor, relation in adjacency[node]:
            current = relations | {relation}
            if neighbor == target:
                used.update(current)
                return 1.0 - depth / max_hops, len(used) / 3.0
            key = (neighbor, depth + 1)
            if key not in seen:
                seen.add(key); queue.append((neighbor, depth + 1, current))
    start_types = {r for s, d, r in zip(graph.src, graph.dst, graph.relation) if s == start or d == start}
    target_types = {r for s, d, r in zip(graph.src, graph.dst, graph.relation) if s == target or d == target}
    union = start_types | target_types
    overlap = len(start_types & target_types) / len(union) if union else 0.0
    return 0.0, overlap


def _metric_pair(labels: np.ndarray, order: np.ndarray) -> Tuple[float, float]:
    defects = int(np.sum(labels > 0))
    if defects <= 0:
        return 0.0, 0.0
    k = max(1, int(math.ceil(0.20 * len(labels))))
    recall = float(np.sum(labels[order[:k]] > 0) / defects)
    target = max(1, int(math.ceil(0.20 * defects)))
    cumulative = np.cumsum(labels[order] > 0)
    hit = int(np.flatnonzero(cumulative >= target)[0]) + 1
    return recall, hit / len(labels)


def swap_metric_delta(
    labels: Sequence[int], anchor_scores: Sequence[float], promote_index: int, demote_index: int
) -> Tuple[float, float]:
    labels_array = np.asarray(labels, dtype=np.int8)
    order = _stable_order(anchor_scores)
    before = _metric_pair(labels_array, order)
    positions = np.empty(len(order), dtype=np.int64); positions[order] = np.arange(len(order))
    left, right = int(positions[promote_index]), int(positions[demote_index])
    changed = order.copy(); changed[left], changed[right] = changed[right], changed[left]
    after = _metric_pair(labels_array, changed)
    return after[0] - before[0], after[1] - before[1]


def construct_swap_actions(
    labels: Sequence[int] | None,
    anchor_scores: Sequence[float],
    graph: PDGLineGraph,
    *,
    project: str = "",
    release: str = "",
    filename: str = "",
    max_actions: int | None = None,
    random_state: int = 521,
) -> List[SwapAction]:
    scores = np.asarray(anchor_scores, dtype=float)
    n = len(scores)
    if graph.line_count != n or n < 2:
        return []
    evidence = compute_line_evidence(scores, graph)
    order = _stable_order(scores)
    k = max(1, int(math.ceil(0.20 * n)))
    if k >= n:
        return []
    band = min(50, max(5, int(math.ceil(0.10 * n))))
    outside = order[k:min(n, k + band)]
    boundary_inside = order[max(0, k - band):k]
    isolated_count = min(k, int(math.ceil(band / 2)))
    isolated_inside = order[:k][np.argsort(-evidence[order[:k], 6], kind="stable")[:isolated_count]]
    inside = np.asarray(list(dict.fromkeys(boundary_inside.tolist() + isolated_inside.tolist())), dtype=np.int64)
    positions = np.empty(n, dtype=np.int64); positions[order] = np.arange(n)
    label_array = None if labels is None else np.asarray(labels, dtype=np.int8)
    base_recall = base_effort = 0.0
    defect_positions = np.empty(0, dtype=np.int64)
    effort_target = 0
    if label_array is not None:
        defect_positions = np.sort(positions[np.flatnonzero(label_array > 0)])
        if len(defect_positions):
            base_recall, base_effort = _metric_pair(label_array, order)
            effort_target = max(1, int(math.ceil(0.20 * len(defect_positions))))
    adjacency: List[List[Tuple[int, str]]] = [[] for _ in range(n)]
    incident_types: List[set[str]] = [set() for _ in range(n)]
    for left, right, relation in zip(graph.src.tolist(), graph.dst.tolist(), graph.relation.tolist()):
        adjacency[left].append((right, relation)); adjacency[right].append((left, relation))
        incident_types[left].add(relation); incident_types[right].add(relation)
    reachability: Dict[int, Dict[int, Tuple[float, frozenset[str]]]] = {}
    for promote in outside.tolist():
        reached: Dict[int, Tuple[float, frozenset[str]]] = {}
        queue = deque([(promote, 0, frozenset())])
        best_depth = {promote: 0}
        while queue:
            node, depth, used_types = queue.popleft()
            if depth >= 3:
                continue
            for neighbor, relation in adjacency[node]:
                next_depth = depth + 1
                types = used_types | {relation}
                previous = reached.get(neighbor)
                if previous is None or next_depth < best_depth.get(neighbor, 99):
                    reached[neighbor] = (1.0 - (next_depth - 1) / 3.0, types)
                    best_depth[neighbor] = next_depth
                    queue.append((neighbor, next_depth, types))
        reachability[promote] = reached
    actions: List[SwapAction] = []
    for promote in outside.tolist():
        for demote in inside.tolist():
            reached = reachability[promote].get(demote)
            reachable = reached[0] if reached else 0.0
            union = incident_types[promote] | incident_types[demote]
            shared = len(incident_types[promote] & incident_types[demote]) / len(union) if union else 0.0
            if reached:
                shared = max(shared, len(reached[1]) / 3.0)
            features = np.concatenate([
                evidence[promote] - evidence[demote],
                np.asarray([
                    reachable,
                    shared,
                    (positions[promote] - positions[demote]) / max(n - 1, 1),
                    scores[promote] - scores[demote],
                ]),
            ]).astype(np.float32)
            dr = de = None
            if label_array is not None:
                promote_label = int(label_array[promote] > 0)
                demote_label = int(label_array[demote] > 0)
                dr = (promote_label - demote_label) / max(len(defect_positions), 1)
                de = 0.0
                if promote_label != demote_label and len(defect_positions):
                    removed = int(positions[promote if promote_label else demote])
                    inserted = int(positions[demote if promote_label else promote])
                    changed_positions = defect_positions[defect_positions != removed]
                    changed_positions = np.append(changed_positions, inserted)
                    new_effort_rank = int(np.partition(changed_positions, effort_target - 1)[effort_target - 1]) + 1
                    de = new_effort_rank / n - base_effort
            actions.append(SwapAction(
                promote, demote, features, dr, de, project, release, filename, 1.0
            ))
    if max_actions is not None and len(actions) > max_actions:
        effective = [a for a in actions if abs(float(a.delta_recall or 0)) > 1e-15 or abs(float(a.delta_effort or 0)) > 1e-15]
        other = [a for a in actions if abs(float(a.delta_recall or 0)) <= 1e-15 and abs(float(a.delta_effort or 0)) <= 1e-15]
        seed_payload = f"{random_state}|{project}|{release}|{filename}".encode()
        seed = int.from_bytes(hashlib.sha256(seed_payload).digest()[:8], "little")
        rng = np.random.default_rng(seed)
        rng.shuffle(other)
        negative_cap = min(len(other), max(3 * len(effective), 1))
        actions = effective + other[:negative_cap]
        if len(actions) > max_actions:
            # Preserve all effective actions when possible; otherwise retain the
            # largest absolute true counterfactual effects deterministically.
            actions.sort(key=lambda a: (
                -abs(float(a.delta_recall or 0)) - abs(float(a.delta_effort or 0)),
                a.promote_index, a.demote_index,
            ))
            actions = actions[:max_actions]
    return actions


def sample_discovery_actions(
    actions: Sequence[SwapAction],
    *,
    max_actions: int = 200,
    negatives_per_effective: int = 3,
    random_state: int = 521,
) -> Tuple[List[SwapAction], Mapping[str, float]]:
    """Create a rule-discovery sample without using it for consequents.

    Sampling probabilities are recorded on every retained action even though
    production interval calibration uses the complete stream.
    """

    effective = [
        action for action in actions
        if abs(float(action.delta_recall or 0)) > 1e-15
        or abs(float(action.delta_effort or 0)) > 1e-15
    ]
    background = [
        action for action in actions
        if abs(float(action.delta_recall or 0)) <= 1e-15
        and abs(float(action.delta_effort or 0)) <= 1e-15
    ]
    seed_text = "|".join([
        str(random_state),
        actions[0].project if actions else "",
        actions[0].release if actions else "",
        actions[0].filename if actions else "",
    ])
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(seed_text.encode()).digest()[:8], "little"))
    order = np.arange(len(background)); rng.shuffle(order)
    remaining = max(max_actions - min(len(effective), max_actions), 0)
    background_cap = min(len(background), negatives_per_effective * max(len(effective), 1), remaining)
    selected_background = [background[index] for index in order[:background_cap]]
    background_probability = background_cap / len(background) if background else 1.0
    for action in effective:
        action.sample_weight = 1.0
    for action in selected_background:
        action.sample_weight = 1.0 / max(background_probability, 1e-15)
    selected = effective[:max_actions] + selected_background
    selected = selected[:max_actions]
    return selected, {
        "full_action_count": len(actions),
        "effective_action_count": len(effective),
        "background_action_count": len(background),
        "discovery_action_count": len(selected),
        "background_inclusion_probability": background_probability,
        "effective_truncated_by_file_cap": max(len(effective) - max_actions, 0),
    }


def balance_swap_weights(actions: Sequence[SwapAction]) -> np.ndarray:
    """File/release/project equal weights with mean one."""

    if not actions:
        return np.empty(0, dtype=float)
    project_counts: Dict[str, int] = defaultdict(int)
    release_counts: Dict[Tuple[str, str], int] = defaultdict(int)
    file_counts: Dict[Tuple[str, str, str], int] = defaultdict(int)
    project_releases: Dict[str, set[str]] = defaultdict(set)
    release_files: Dict[Tuple[str, str], set[str]] = defaultdict(set)
    for action in actions:
        project_counts[action.project] += 1
        release_counts[(action.project, action.release)] += 1
        file_counts[(action.project, action.release, action.filename)] += 1
        project_releases[action.project].add(action.release)
        release_files[(action.project, action.release)].add(action.filename)
    projects = max(len(project_counts), 1)
    weights = []
    for action in actions:
        key_r = (action.project, action.release)
        key_f = (action.project, action.release, action.filename)
        value = (
            1.0 / projects
            / max(len(project_releases[action.project]), 1)
            / max(len(release_files[key_r]), 1)
            / max(file_counts[key_f], 1)
        )
        weights.append(value)
    result = np.asarray(weights, dtype=float)
    return result / max(float(np.mean(result)), 1e-15)


def _membership(values: np.ndarray, q20: np.ndarray, q50: np.ndarray, q80: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    eps = 1e-9
    low = np.clip((q50 - values) / np.maximum(q50 - q20, eps), 0, 1)
    high = np.clip((values - q50) / np.maximum(q80 - q50, eps), 0, 1)
    medium = np.where(
        values <= q50,
        np.clip((values - q20) / np.maximum(q50 - q20, eps), 0, 1),
        np.clip((q80 - values) / np.maximum(q80 - q50, eps), 0, 1),
    )
    # Values outside the fitted range retain an extreme-set membership of one.
    low = np.where(values <= q20, 1.0, low)
    high = np.where(values >= q80, 1.0, high)
    return np.stack([low, medium, high], axis=-1)


@dataclass
class HierarchicalIT2SwapExpert:
    random_state: int = 521
    min_projects: int = 3
    min_records: int = 100
    feature_names: Tuple[str, ...] = SWAP_FEATURE_NAMES
    project_quantiles: Dict[str, np.ndarray] = field(default_factory=dict)
    rules: Dict[str, RuleConsequent] = field(default_factory=dict)
    global_rule: RuleConsequent | None = None
    training_projects: Tuple[str, ...] = ()
    training_record_count: int = 0
    calibrated_on_complete_stream: bool = False

    @staticmethod
    def _rule_key(items: Sequence[Tuple[int, int]]) -> str:
        return "&".join(f"{index}:{level}" for index, level in sorted(items))

    def _grades(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        memberships = []
        for project in sorted(self.project_quantiles):
            q = self.project_quantiles[project]
            memberships.append(_membership(x, q[:, 0], q[:, 1], q[:, 2]))
        stacked = np.stack(memberships, axis=0)
        lower = np.quantile(stacked, 0.20, axis=0)
        upper = np.quantile(stacked, 0.80, axis=0)
        return np.minimum(lower, upper), np.maximum(lower, upper)

    @staticmethod
    def _consequent(
        key: str,
        indexes: Sequence[int],
        actions: Sequence[SwapAction],
        weights: np.ndarray,
        min_projects: int,
        min_records: int,
        *,
        allow_sparse: bool = False,
    ) -> RuleConsequent | None:
        if not indexes:
            return None
        by_project: Dict[str, List[int]] = defaultdict(list)
        for index in indexes:
            by_project[actions[index].project].append(index)
        if not allow_sparse and (len(by_project) < min_projects or len(indexes) < min_records):
            return None
        project_r: List[float] = []
        project_e: List[float] = []
        for project in sorted(by_project):
            ids = by_project[project]
            local_weights = weights[ids]
            project_r.append(float(np.average([actions[i].delta_recall for i in ids], weights=local_weights)))
            project_e.append(float(np.average([actions[i].delta_effort for i in ids], weights=local_weights)))
        return RuleConsequent(
            key,
            float(np.quantile(project_r, 0.20)), float(np.quantile(project_r, 0.80)),
            float(np.quantile(project_e, 0.20)), float(np.quantile(project_e, 0.80)),
            len(by_project), len(indexes),
        )

    def _local_rule_items(self, action: SwapAction) -> List[Tuple[int, int]]:
        q = self.project_quantiles[action.project]
        grades = _membership(np.asarray(action.features, dtype=float), q[:, 0], q[:, 1], q[:, 2])
        levels = np.argmax(grades, axis=1)
        confidences = np.max(grades, axis=1)
        best = np.argsort(-confidences, kind="stable")[:2]
        return [(int(axis), int(levels[axis])) for axis in best]

    def fit(
        self,
        actions: Sequence[SwapAction],
        *,
        membership_actions: Sequence[SwapAction] | None = None,
    ) -> "HierarchicalIT2SwapExpert":
        """Discover antecedents from a compact discovery sample.

        Consequents produced here are provisional.  Production runners must
        call :meth:`calibrate` on the complete, unsampled exchange stream
        before inference.
        """
        usable = [
            action for action in actions
            if action.delta_recall is not None and action.delta_effort is not None
            and len(action.features) == len(self.feature_names)
        ]
        projects = sorted({action.project for action in usable})
        if len(projects) < self.min_projects:
            raise ValueError("insufficient source projects for IT2 envelope")
        membership_usable = list(membership_actions or usable)
        if {action.project for action in membership_usable} != set(projects):
            raise ValueError("membership reservoir does not cover every source project")
        x = np.stack([action.features for action in usable]).astype(float)
        weights = balance_swap_weights(usable)
        self.project_quantiles = {}
        for project in projects:
            subset = np.stack([
                action.features for action in membership_usable if action.project == project
            ]).astype(float)
            self.project_quantiles[project] = np.quantile(subset, [0.20, 0.50, 0.80], axis=0).T
        discrete: List[List[Tuple[int, int]]] = []
        for action in usable:
            discrete.append(self._local_rule_items(action))
        buckets: Dict[str, List[int]] = defaultdict(list)
        for index, items in enumerate(discrete):
            for item in items:
                buckets[self._rule_key([item])].append(index)
            buckets[self._rule_key(items)].append(index)
        global_ids = list(range(len(usable)))
        self.global_rule = self._consequent(
            "global", global_ids, usable, weights, self.min_projects, self.min_records,
            allow_sparse=True,
        )
        assert self.global_rule is not None
        self.rules = {}
        # Single parents are kept for hierarchical backoff even when sparse;
        # only sufficiently supported two-antecedent rules can act directly.
        for key, indexes in sorted(buckets.items()):
            item_count = key.count("&") + 1
            rule = self._consequent(
                key, indexes, usable, weights, self.min_projects, self.min_records,
                allow_sparse=item_count == 1,
            )
            if rule is not None:
                self.rules[key] = rule
        self.training_projects = tuple(projects)
        self.training_record_count = len(usable)
        self.calibrated_on_complete_stream = False
        return self

    @staticmethod
    def _calibrated_consequent(
        key: str,
        file_sums: Mapping[Tuple[str, str, str], Sequence[float]],
    ) -> RuleConsequent | None:
        if not file_sums:
            return None
        release_files: Dict[Tuple[str, str], List[Tuple[float, float]]] = defaultdict(list)
        records = 0
        for (project, release, _filename), values in file_sums.items():
            sum_r, sum_e, count = values
            records += int(count)
            release_files[(project, release)].append((sum_r / count, sum_e / count))
        project_releases: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
        for (project, _release), values in release_files.items():
            project_releases[project].append((
                float(np.mean([item[0] for item in values])),
                float(np.mean([item[1] for item in values])),
            ))
        project_r = []
        project_e = []
        for project in sorted(project_releases):
            values = project_releases[project]
            project_r.append(float(np.mean([item[0] for item in values])))
            project_e.append(float(np.mean([item[1] for item in values])))
        return RuleConsequent(
            key, float(np.quantile(project_r, 0.20)), float(np.quantile(project_r, 0.80)),
            float(np.quantile(project_e, 0.20)), float(np.quantile(project_e, 0.80)),
            len(project_r), records,
        )

    def calibrate(self, actions: Iterable[SwapAction]) -> "HierarchicalIT2SwapExpert":
        """Re-estimate interval consequents on the complete unbiased stream.

        Aggregation is file-equal inside each release, release-equal inside each
        project, and project-equal for the 20/80 interval envelope.  Only
        antecedents frozen by discovery are updated.
        """

        if not self.project_quantiles or self.global_rule is None:
            raise RuntimeError("antecedents must be discovered before calibration")
        sums: Dict[str, Dict[Tuple[str, str, str], List[float]]] = defaultdict(dict)
        total = 0
        for action in actions:
            if action.delta_recall is None or action.delta_effort is None:
                continue
            items = self._local_rule_items(action)
            keys = {"global", self._rule_key(items)}
            keys.update(self._rule_key([item]) for item in items)
            file_key = (action.project, action.release, action.filename)
            for key in keys:
                if key != "global" and key not in self.rules:
                    continue
                value = sums[key].setdefault(file_key, [0.0, 0.0, 0.0])
                value[0] += float(action.delta_recall)
                value[1] += float(action.delta_effort)
                value[2] += 1.0
            total += 1
        calibrated_global = self._calibrated_consequent("global", sums.get("global", {}))
        if calibrated_global is None:
            raise RuntimeError("complete calibration stream was empty")
        self.global_rule = calibrated_global
        calibrated_rules: Dict[str, RuleConsequent] = {}
        for key in sorted(self.rules):
            rule = self._calibrated_consequent(key, sums.get(key, {}))
            if rule is not None:
                calibrated_rules[key] = rule
        self.rules = calibrated_rules
        self.training_record_count = total
        self.calibrated_on_complete_stream = True
        return self

    def _select_rule(self, x: np.ndarray) -> Tuple[RuleConsequent, float]:
        lower, upper = self._grades(x)
        midpoint = 0.5 * (lower + upper)
        levels = np.argmax(midpoint, axis=1)
        confidence = np.max(midpoint, axis=1)
        best = np.argsort(-confidence, kind="stable")[:2]
        pair_key = self._rule_key([(int(i), int(levels[i])) for i in best])
        if pair_key in self.rules:
            rule = self.rules[pair_key]
            if rule.support_projects >= self.min_projects and rule.support_records >= self.min_records:
                fou = float(np.mean(upper[best, levels[best]] - lower[best, levels[best]]))
                return rule, fou
        for axis in best:
            key = self._rule_key([(int(axis), int(levels[axis]))])
            if key in self.rules:
                rule = self.rules[key]
                fou = float(upper[axis, levels[axis]] - lower[axis, levels[axis]])
                # Sparse parent consequents shrink toward the project-pooled rule.
                if self.global_rule is not None and (
                    rule.support_projects < self.min_projects or rule.support_records < self.min_records
                ):
                    strength = min(rule.support_records / max(self.min_records, 1), 1.0) * min(
                        rule.support_projects / max(self.min_projects, 1), 1.0
                    )
                    g = self.global_rule
                    rule = RuleConsequent(
                        key + "->global",
                        strength * rule.recall_lower + (1-strength) * g.recall_lower,
                        strength * rule.recall_upper + (1-strength) * g.recall_upper,
                        strength * rule.effort_lower + (1-strength) * g.effort_lower,
                        strength * rule.effort_upper + (1-strength) * g.effort_upper,
                        rule.support_projects, rule.support_records,
                    )
                return rule, fou
        if self.global_rule is None:
            raise RuntimeError("model has not been fitted")
        return self.global_rule, float(np.mean(upper - lower))

    def predict_one(self, features: Sequence[float], rho: float) -> SwapIntervalPrediction:
        if not self.project_quantiles or self.global_rule is None:
            raise RuntimeError("model has not been fitted")
        x = np.asarray(features, dtype=float)
        rule, membership_fou = self._select_rule(x)
        lr, ur = sorted((rule.recall_lower, rule.recall_upper))
        le, ue = sorted((rule.effort_lower, rule.effort_upper))
        interval_fou = (ur - lr) + (ue - le)
        weight = lr - ue - float(rho) * interval_fou
        return SwapIntervalPrediction(
            lr, ur, le, ue, max(0.0, membership_fou + interval_fou), weight,
            rule.key, rule.support_projects, rule.support_records,
        )

    def to_dict(self) -> Mapping[str, object]:
        return {
            "implementation": "KFRank-CBIT2-OT-v5.21L",
            "random_state": self.random_state,
            "min_projects": self.min_projects,
            "min_records": self.min_records,
            "feature_names": list(self.feature_names),
            "project_quantiles": {k: v.tolist() for k, v in sorted(self.project_quantiles.items())},
            "rules": {k: asdict(v) for k, v in sorted(self.rules.items())},
            "global_rule": asdict(self.global_rule) if self.global_rule else None,
            "training_projects": list(self.training_projects),
            "training_record_count": self.training_record_count,
            "calibrated_on_complete_stream": self.calibrated_on_complete_stream,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "HierarchicalIT2SwapExpert":
        model = cls(
            random_state=int(value["random_state"]),
            min_projects=int(value["min_projects"]),
            min_records=int(value["min_records"]),
            feature_names=tuple(value["feature_names"]),
        )
        model.project_quantiles = {
            str(k): np.asarray(v, dtype=float) for k, v in value["project_quantiles"].items()
        }
        model.rules = {str(k): RuleConsequent(**v) for k, v in value["rules"].items()}
        global_value = value.get("global_rule")
        model.global_rule = RuleConsequent(**global_value) if global_value else None
        model.training_projects = tuple(value.get("training_projects", ()))
        model.training_record_count = int(value.get("training_record_count", 0))
        model.calibrated_on_complete_stream = bool(value.get("calibrated_on_complete_stream", False))
        return model

    @property
    def model_sha256(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()


def solve_partial_transport(
    actions: Sequence[SwapAction],
    predictions: Sequence[SwapIntervalPrediction],
    line_count: int,
    k: int,
    *,
    candidate_cap: int = 512,
    max_swaps: int = 1,
    utility_epsilon: float = 1e-6,
) -> List[int]:
    """Solve the binary unit-mass partial-transport matching problem.

    Each outside line supplies one inspection-budget slot and each inside line
    demands at most one slot.  With unit masses, binary coupling ``z_ab``, and
    a cardinality cap this is exactly a maximum-weight bipartite matching
    representation of discrete partial OT.
    """

    eligible = [
        i for i, prediction in enumerate(predictions)
        if prediction.robust_weight > float(utility_epsilon)
        and prediction.recall_lower >= 0.0
        and prediction.effort_upper <= 0.0
    ]
    eligible.sort(key=lambda i: (-predictions[i].robust_weight, actions[i].promote_index, actions[i].demote_index))
    eligible = eligible[:candidate_cap]
    if not eligible:
        return []
    count = len(eligible)
    rows: List[np.ndarray] = []
    upper: List[float] = []
    for line in sorted({actions[i].promote_index for i in eligible} | {actions[i].demote_index for i in eligible}):
        row = np.zeros(count, dtype=float)
        for local, index in enumerate(eligible):
            if line in (actions[index].promote_index, actions[index].demote_index):
                row[local] = 1.0
        rows.append(row); upper.append(1.0)
    swap_cap = min(int(max_swaps), max(1, int(math.ceil(0.02 * max(k, 1)))))
    rows.append(np.ones(count)); upper.append(float(swap_cap))
    # Distributionally robust safety uses worst-case interval endpoints.
    rows.append(-np.asarray([predictions[i].recall_lower for i in eligible])); upper.append(0.0)
    rows.append(np.asarray([predictions[i].effort_upper for i in eligible])); upper.append(0.0)
    matrix = csr_matrix(np.stack(rows))
    constraint = LinearConstraint(matrix, -np.inf * np.ones(len(rows)), np.asarray(upper))
    result = milp(
        c=-np.asarray([predictions[i].robust_weight for i in eligible]),
        integrality=np.ones(count),
        bounds=Bounds(np.zeros(count), np.ones(count)),
        constraints=constraint,
        options={"time_limit": 10.0, "mip_rel_gap": 0.0},
    )
    if not result.success or result.x is None:
        return []
    return [eligible[i] for i, value in enumerate(result.x) if value >= 0.5]


def _scores_from_swaps(anchor: np.ndarray, actions: Sequence[SwapAction], selected: Sequence[int]) -> np.ndarray:
    if not selected:
        return anchor
    order = _stable_order(anchor)
    positions = np.empty(len(order), dtype=np.int64); positions[order] = np.arange(len(order))
    changed = order.copy()
    for index in selected:
        action = actions[index]
        left, right = int(positions[action.promote_index]), int(positions[action.demote_index])
        changed[left], changed[right] = changed[right], changed[left]
        positions[action.promote_index], positions[action.demote_index] = right, left
    # Encode the optimized stable permutation as a continuous score.  The
    # epsilon term is the preregistered v5.4 same-rank tie breaker and is far
    # smaller than one rank step even for the largest source files.
    rank_values = (len(anchor) - np.arange(len(anchor), dtype=float)) / max(len(anchor), 1)
    normalized_anchor = (anchor - float(np.min(anchor))) / max(float(np.ptp(anchor)), 1e-12)
    output = np.empty_like(anchor, dtype=float)
    output[changed] = rank_values
    output += 1e-12 * normalized_anchor
    return output


def rerank_file(
    anchor_scores: Sequence[float],
    graph: PDGLineGraph | None,
    original_prob: float,
    model: HierarchicalIT2SwapExpert,
    *,
    rho: float,
    candidate_cap: int = 512,
    max_swaps: int = 1,
    utility_epsilon: float = 1e-6,
) -> RerankResult:
    """Inference-only entry point; file probabilities and labels are untouched."""

    anchor = np.asarray(anchor_scores, dtype=float)
    if float(original_prob) < 0.5:
        return RerankResult(anchor.copy(), [], [], "original_probability_gate")
    if graph is None or not graph.available:
        return RerankResult(anchor.copy(), [], [], "missing_or_unaligned_pdg")
    if graph.line_count != len(anchor):
        return RerankResult(anchor.copy(), [], [], "line_count_mismatch")
    if not model.calibrated_on_complete_stream:
        raise RuntimeError("inference is forbidden before complete-stream consequent calibration")
    actions = construct_swap_actions(None, anchor, graph)
    predictions = [model.predict_one(action.features, rho) for action in actions]
    k = max(1, int(math.ceil(0.20 * len(anchor))))
    selected = solve_partial_transport(
        actions, predictions, len(anchor), k, candidate_cap=candidate_cap,
        max_swaps=max_swaps, utility_epsilon=utility_epsilon,
    )
    if not selected:
        return RerankResult(anchor.copy(), [], [], "no_positive_feasible_transport")
    explanations: List[Mapping[str, object]] = []
    for index in selected:
        action, prediction = actions[index], predictions[index]
        explanations.append({
            "promote_line": action.promote_index + 1,
            "demote_line": action.demote_index + 1,
            "robust_weight": prediction.robust_weight,
            "recall_interval": [prediction.recall_lower, prediction.recall_upper],
            "effort_interval": [prediction.effort_lower, prediction.effort_upper],
            "fou": prediction.fou,
            "rule_key": prediction.rule_key,
            "support_projects": prediction.support_projects,
            "support_records": prediction.support_records,
        })
    return RerankResult(
        _scores_from_swaps(anchor, actions, selected),
        [(actions[i].promote_index, actions[i].demote_index) for i in selected],
        explanations,
        None,
    )
