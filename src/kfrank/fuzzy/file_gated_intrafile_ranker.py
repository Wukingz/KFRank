"""File-gated pairwise/listwise intra-file ranking for KFRank v5.29."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.nn import functional as F

from .dual_horizon_sequential import EPS, SequentialAction
from .project_conditioned_candidate_selector import beneficial_labels


@dataclass
class FileCandidateGroup:
    project: str
    release: str
    filename: str
    actions: list[SequentialAction]
    predicted_recall: np.ndarray
    predicted_effort: np.ndarray
    beneficial_probability: np.ndarray

    @property
    def utility(self) -> np.ndarray:
        return np.asarray([action.true_utility for action in self.actions], dtype=np.float32)

    @property
    def safe(self) -> np.ndarray:
        return beneficial_labels(self.actions).astype(bool)

    @property
    def actionable(self) -> bool:
        return bool(np.any(self.safe))


def group_oof_actions(
    actions: Sequence[SequentialAction], rows: Sequence[dict],
) -> list[FileCandidateGroup]:
    grouped: dict[tuple[str, str, str], list[tuple[SequentialAction, dict]]] = {}
    for action, row in zip(actions, rows):
        grouped.setdefault((action.project, action.release, action.filename), []).append((action, row))
    result = []
    for (project, release, filename), values in sorted(grouped.items()):
        result.append(FileCandidateGroup(
            project, release, filename,
            [value[0] for value in values],
            np.asarray([value[1]["predicted_recall"] for value in values], dtype=np.float32),
            np.asarray([value[1]["predicted_effort"] for value in values], dtype=np.float32),
            np.asarray([value[1]["beneficial_probability"] for value in values], dtype=np.float32),
        ))
    return result


def _rank01(values: np.ndarray) -> np.ndarray:
    if len(values) <= 1:
        return np.zeros(len(values), dtype=float)
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=float); ranks[order] = np.arange(len(values), dtype=float)
    return ranks / max(len(values) - 1, 1)


def file_context(group: FileCandidateGroup) -> np.ndarray:
    pp = np.asarray(group.beneficial_probability, dtype=float)
    utility = np.asarray(group.predicted_recall - group.predicted_effort, dtype=float)
    order = np.argsort(-pp, kind="stable")
    top1 = float(pp[order[0]]) if len(pp) else 0.0
    top2 = float(pp[order[1]]) if len(pp) > 1 else top1
    top5 = float(pp[order[min(4, len(pp) - 1)]]) if len(pp) else 0.0
    spans = np.asarray([action.normalized_span for action in group.actions], dtype=float)
    dual = np.asarray([
        float(action.loc_supported and action.risk_supported) for action in group.actions
    ], dtype=float)
    pareto = (group.predicted_recall >= 0.0) & (group.predicted_effort <= 0.0)
    head_disagreement = np.mean(np.std(np.column_stack((
        _rank01(group.predicted_recall),
        _rank01(-group.predicted_effort),
        _rank01(group.beneficial_probability),
    )), axis=1))
    return np.asarray([
        math.log1p(len(pp)), top1, float(np.quantile(pp, 0.90)), float(np.quantile(pp, 0.50)),
        float(np.mean(pp)), float(np.std(pp)), top1 - top2, top1 - top5,
        float(np.max(utility)), float(np.quantile(utility, 0.90)),
        float(np.mean(pareto)), float(np.mean(dual)),
        float(np.min(spans)), float(np.quantile(spans, 0.50)),
        float(head_disagreement),
    ], dtype=np.float32)


def action_matrix(group: FileCandidateGroup) -> np.ndarray:
    context = file_context(group)
    base = np.vstack([action.features for action in group.actions]).astype(np.float32)
    point = np.column_stack((
        group.predicted_recall, group.predicted_effort, group.beneficial_probability,
    )).astype(np.float32)
    return np.column_stack((
        base, point, np.repeat(context[None, :], len(base), axis=0),
    )).astype(np.float32)


class ActionableFileGate:
    def __init__(self, random_state: int = 529000) -> None:
        self.random_state = int(random_state)
        self.model = HistGradientBoostingClassifier(
            max_iter=120, learning_rate=0.05, max_leaf_nodes=15, max_depth=3,
            min_samples_leaf=40, l2_regularization=1.0, random_state=self.random_state,
        )

    def fit(self, groups: Sequence[FileCandidateGroup]) -> "ActionableFileGate":
        x = np.vstack([file_context(group) for group in groups])
        y = np.asarray([group.actionable for group in groups], dtype=np.int8)
        projects = sorted({group.project for group in groups})
        weights = np.zeros(len(groups), dtype=float)
        for project in projects:
            indexes = [i for i, group in enumerate(groups) if group.project == project]
            for label in (0, 1):
                selected = [i for i in indexes if y[i] == label]
                if selected:
                    weights[selected] = len(groups) / max(len(projects) * 2 * len(selected), 1)
        self.model.fit(x, y, sample_weight=weights)
        return self

    def predict(self, groups: Sequence[FileCandidateGroup]) -> np.ndarray:
        if not groups:
            return np.empty(0)
        return self.model.predict_proba(np.vstack([file_context(group) for group in groups]))[:, 1]


class _RankMLP(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64), nn.GELU(), nn.Dropout(0.10),
            nn.Linear(64, 32), nn.GELU(), nn.Dropout(0.10),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(-1)


class PairwiseListwiseRanker:
    def __init__(self, random_state: int = 529000, device: str | None = None) -> None:
        self.random_state = int(random_state)
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model: _RankMLP | None = None
        self.mean: np.ndarray | None = None; self.scale: np.ndarray | None = None
        self.best_epoch = 0

    @staticmethod
    def _stable_hash(group: FileCandidateGroup) -> int:
        value = f"{group.project}|{group.release}|{group.filename}".encode()
        return int(hashlib.sha256(value).hexdigest()[:12], 16)

    def _fit_scaler(self, groups: Sequence[FileCandidateGroup]) -> None:
        sample = np.vstack([action_matrix(group) for group in groups])
        self.mean = np.mean(sample, axis=0)
        self.scale = np.maximum(np.std(sample, axis=0), 1e-5)

    def _matrix(self, group: FileCandidateGroup) -> np.ndarray:
        if self.mean is None or self.scale is None:
            raise RuntimeError("ranker scaler not fitted")
        return ((action_matrix(group) - self.mean) / self.scale).astype(np.float32)

    @staticmethod
    def _cap(group: FileCandidateGroup, limit: int = 160) -> FileCandidateGroup:
        if len(group.actions) <= limit:
            return group
        utility = group.utility
        probability = group.beneficial_probability
        required = set(np.argsort(-utility, kind="stable")[: min(32, len(utility))].tolist())
        safe_indexes = np.flatnonzero(group.safe)
        if len(safe_indexes):
            safe_order = safe_indexes[np.argsort(-utility[safe_indexes], kind="stable")]
            required.update(safe_order[: min(32, len(safe_order))].tolist())
        required.update(np.argsort(-probability, kind="stable")[: min(32, len(probability))].tolist())
        remaining = [
            index for index in np.argsort(-np.abs(utility), kind="stable").tolist()
            if index not in required
        ]
        indexes = sorted((list(required) + remaining)[:limit])
        return FileCandidateGroup(
            group.project, group.release, group.filename,
            [group.actions[i] for i in indexes],
            group.predicted_recall[indexes], group.predicted_effort[indexes],
            group.beneficial_probability[indexes],
        )

    def _loss(self, groups: Sequence[FileCandidateGroup]) -> torch.Tensor:
        capped = [
            self._cap(group) for group in groups
            if group.actionable and len(group.actions) > 1
        ]
        if not capped:
            return torch.tensor(0.0, device=self.device, requires_grad=True)
        lengths = [len(group.actions) for group in capped]
        combined = np.vstack([self._matrix(group) for group in capped])
        combined_scores = self.model(torch.from_numpy(combined).to(self.device))
        losses = []; cursor = 0
        for group, length in zip(capped, lengths):
            scores = combined_scores[cursor:cursor + length]; cursor += length
            utility = torch.from_numpy(group.utility).to(self.device)
            safe = torch.from_numpy(group.safe).to(self.device)
            safe_indexes = torch.nonzero(safe, as_tuple=False).flatten()
            best = int(safe_indexes[torch.argmax(utility[safe])].item())
            lower = torch.nonzero(utility < utility[best] - 1e-6, as_tuple=False).flatten()
            if len(lower):
                hard_order = torch.argsort(
                    torch.from_numpy(group.beneficial_probability[lower.cpu().numpy()]).to(self.device),
                    descending=True,
                )
                negatives = lower[hard_order[:32]]
                pairwise = F.softplus(-(scores[best] - scores[negatives])).mean()
            else:
                pairwise = scores.sum() * 0.0
            nonzero = torch.abs(utility[torch.abs(utility) > EPS])
            effect_scale = torch.median(nonzero) if len(nonzero) else torch.tensor(1.0, device=self.device)
            safety_aware = torch.where(safe, utility, torch.minimum(utility, torch.zeros_like(utility)))
            normalized = torch.clamp(safety_aware / torch.clamp(effect_scale, min=EPS), -5.0, 5.0)
            target = torch.softmax(normalized / 0.50, dim=0)
            listwise = -(target * torch.log_softmax(scores, dim=0)).sum()
            harmful = ~safe
            if torch.any(harmful):
                safe_score = torch.logsumexp(scores[safe], dim=0)
                harmful_score = torch.logsumexp(scores[harmful], dim=0)
                top1_safe = F.softplus(harmful_score - safe_score)
            else:
                top1_safe = scores.sum() * 0.0
            losses.append(pairwise + 0.5 * listwise + 0.2 * top1_safe)
        return torch.stack(losses).mean()

    def _validation_score(self, groups: Sequence[FileCandidateGroup]) -> float:
        metrics = ranking_metrics(groups, self.predict(groups))
        return float(metrics["ndcg_at5"] + metrics["top1_safe_precision"])

    def fit(self, groups: Sequence[FileCandidateGroup]) -> "PairwiseListwiseRanker":
        torch.manual_seed(self.random_state)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.random_state)
        actionable = [group for group in groups if group.actionable and len(group.actions) > 1]
        train = [group for group in actionable if self._stable_hash(group) % 10 != 0]
        validation = [group for group in actionable if self._stable_hash(group) % 10 == 0]
        if not validation:
            validation = train[-max(1, len(train) // 10):]
            train = train[:-len(validation)]
        self._fit_scaler(train)
        self.model = _RankMLP(len(self.mean)).to(self.device)
        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=0.001, weight_decay=0.0001,
        )
        rng = np.random.default_rng(self.random_state)
        best_state = None; best_score = -float("inf"); stale = 0
        for epoch in range(24):
            self.model.train()
            order = rng.permutation(len(train))
            for start in range(0, len(order), 64):
                batch = [train[index] for index in order[start:start + 64]]
                optimizer.zero_grad(set_to_none=True)
                loss = self._loss(batch); loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                optimizer.step()
            self.model.eval()
            score = self._validation_score(validation)
            if score > best_score + 1e-6:
                best_score = score; stale = 0; self.best_epoch = epoch + 1
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in self.model.state_dict().items()
                }
            else:
                stale += 1
                if stale >= 4:
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return self

    def predict(self, groups: Sequence[FileCandidateGroup]) -> list[np.ndarray]:
        if self.model is None:
            raise RuntimeError("ranker not fitted")
        self.model.eval(); output = []
        with torch.no_grad():
            for start in range(0, len(groups), 64):
                batch = groups[start:start + 64]
                lengths = [len(group.actions) for group in batch]
                if not sum(lengths):
                    output.extend([np.empty(0) for _ in batch]); continue
                x = np.vstack([self._matrix(group) for group in batch if len(group.actions)])
                scores = self.model(torch.from_numpy(x).to(self.device)).detach().cpu().numpy()
                cursor = 0
                for length in lengths:
                    output.append(scores[cursor:cursor + length]); cursor += length
        return output

    def __getstate__(self):
        state = self.__dict__.copy()
        if self.model is not None:
            state["_model_state"] = {
                key: value.detach().cpu() for key, value in self.model.state_dict().items()
            }
            state["_input_dim"] = len(self.mean)
            state["model"] = None
        state["device"] = torch.device("cpu")
        return state

    def __setstate__(self, state):
        model_state = state.pop("_model_state", None); input_dim = state.pop("_input_dim", None)
        self.__dict__.update(state)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if model_state is not None:
            self.model = _RankMLP(input_dim).to(self.device)
            self.model.load_state_dict(model_state)


def ranking_metrics(
    groups: Sequence[FileCandidateGroup], score_arrays: Sequence[np.ndarray],
) -> dict[str, float]:
    top1_safe = []; best_top5 = []; ndcg = []; best_ranks = []
    for group, scores in zip(groups, score_arrays):
        if not group.actionable or not len(scores):
            continue
        utility = group.utility; safe = group.safe
        order = np.argsort(-np.asarray(scores), kind="stable")
        safe_indexes = np.flatnonzero(safe)
        best = int(safe_indexes[np.argmax(utility[safe_indexes])])
        rank = order.tolist().index(best) + 1
        best_ranks.append(rank); best_top5.append(int(rank <= 5))
        top1_safe.append(int(safe[order[0]]))
        gains = np.where(safe, np.maximum(utility, 0.0), 0.0)
        ideal = np.argsort(-gains, kind="stable")[:5]
        predicted = order[:5]
        discounts = 1.0 / np.log2(np.arange(2, 2 + len(predicted)))
        dcg = float(np.sum(gains[predicted] * discounts))
        idcg = float(np.sum(gains[ideal] * discounts[:len(ideal)]))
        ndcg.append(dcg / idcg if idcg > EPS else 1.0)
    return {
        "top1_safe_precision": float(np.mean(top1_safe)) if top1_safe else 0.0,
        "oracle_best_in_top5": float(np.mean(best_top5)) if best_top5 else 0.0,
        "ndcg_at5": float(np.mean(ndcg)) if ndcg else 0.0,
        "mean_oracle_best_rank": float(np.mean(best_ranks)) if best_ranks else float("inf"),
    }


def gate_auc(groups: Sequence[FileCandidateGroup], probability: Sequence[float]) -> float:
    truth = np.asarray([group.actionable for group in groups], dtype=np.int8)
    return float("nan") if len(set(truth.tolist())) < 2 else float(roc_auc_score(truth, probability))


class ProjectFuzzyConfidence:
    """IT2 lower/upper confidence from project-specific quantile3 contexts."""

    def __init__(self, minimum_context: int = 100) -> None:
        self.minimum_context = int(minimum_context)
        self.boundaries: dict[str, np.ndarray] = {}
        self.rates: dict[str, np.ndarray] = {}
        self.global_rate = 0.0

    @staticmethod
    def _membership(values: np.ndarray, boundaries: np.ndarray) -> np.ndarray:
        result = np.zeros((len(values), values.shape[1], 3), dtype=float)
        for axis in range(values.shape[1]):
            q20, q50, q80 = boundaries[axis]
            left = max(q50 - q20, EPS); right = max(q80 - q50, EPS)
            low = np.clip((q50 - values[:, axis]) / left, 0, 1)
            high = np.clip((values[:, axis] - q50) / right, 0, 1)
            result[:, axis] = np.column_stack((low, 1 - np.maximum(low, high), high))
        return result

    def fit(
        self, contexts: np.ndarray, success: Sequence[int], projects: Sequence[str],
    ) -> "ProjectFuzzyConfidence":
        y = np.asarray(success, dtype=float); p = np.asarray(projects, dtype=object)
        self.global_rate = float(np.mean(y))
        for project in sorted(set(p.tolist())):
            mask = p == project; x = contexts[mask]; local_y = y[mask]
            boundaries = np.quantile(x, [0.20, 0.50, 0.80], axis=0).T
            membership = self._membership(x, boundaries)
            rates = np.full((x.shape[1], 3), self.global_rate)
            for axis in range(x.shape[1]):
                for fuzzy_set in range(3):
                    weights = membership[:, axis, fuzzy_set]
                    support = weights > 0
                    if int(np.sum(support)) >= self.minimum_context:
                        rates[axis, fuzzy_set] = (
                            float(np.sum(weights * local_y)) + 5.0 * self.global_rate
                        ) / (float(np.sum(weights)) + 5.0)
            self.boundaries[project] = boundaries; self.rates[project] = rates
        return self

    def predict(self, contexts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        estimates = []
        for project in sorted(self.boundaries):
            membership = self._membership(contexts, self.boundaries[project])
            denominator = np.maximum(np.sum(membership, axis=(1, 2)), EPS)
            estimates.append(
                np.sum(membership * self.rates[project][None, :, :], axis=(1, 2))
                / denominator
            )
        matrix = np.vstack(estimates)
        return (
            np.quantile(matrix, 0.20, axis=0),
            np.mean(matrix, axis=0),
            np.quantile(matrix, 0.80, axis=0),
        )


def confidence_contexts(
    groups: Sequence[FileCandidateGroup], gate_probability: Sequence[float],
    score_arrays: Sequence[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    gate_rows = []; rank_rows = []
    for group, gate, scores in zip(groups, gate_probability, score_arrays):
        context = file_context(group)
        order = np.argsort(-scores, kind="stable")
        margin = float(scores[order[0]] - scores[order[1]]) if len(order) > 1 else float("inf")
        gate_rows.append([gate, context[0], context[1], context[-1]])
        rank_rows.append([margin, group.beneficial_probability[order[0]], context[0], context[-1]])
    return np.asarray(gate_rows, dtype=float), np.asarray(rank_rows, dtype=float)


def calibrate_acceptance(
    groups: Sequence[FileCandidateGroup], gate_confidence: np.ndarray,
    rank_confidence: np.ndarray, score_arrays: Sequence[np.ndarray],
    quantiles: Sequence[float], macro_precision_min: float = 0.80,
    worst_precision_min: float = 0.70, projects_with_actions_min: int = 6,
    modified_fraction_min: float = 0.01,
) -> dict:
    gate_thresholds = np.unique(np.quantile(gate_confidence, quantiles))
    rank_thresholds = np.unique(np.quantile(rank_confidence, quantiles))
    projects = sorted({group.project for group in groups}); candidates = []
    selected_safe = np.asarray([
        int(group.safe[np.argmax(scores)]) if len(scores) else 0
        for group, scores in zip(groups, score_arrays)
    ])
    selected_utility = np.asarray([
        float(group.utility[np.argmax(scores)]) if len(scores) else 0.0
        for group, scores in zip(groups, score_arrays)
    ])
    project_array = np.asarray([group.project for group in groups], dtype=object)
    for gate_threshold in gate_thresholds:
        for rank_threshold in rank_thresholds:
            accepted = (gate_confidence >= gate_threshold) & (rank_confidence >= rank_threshold)
            coverage = float(np.mean(accepted))
            per_project = {}
            for project in projects:
                mask = accepted & (project_array == project)
                if np.any(mask):
                    per_project[project] = float(np.mean(selected_safe[mask]))
            if not per_project:
                continue
            macro_precision = float(np.mean(list(per_project.values())))
            worst_precision = float(min(per_project.values()))
            candidates.append({
                "gate_threshold": float(gate_threshold),
                "rank_threshold": float(rank_threshold),
                "modified_file_fraction": coverage,
                "macro_selected_action_precision": macro_precision,
                "worst_source_project_precision": worst_precision,
                "source_projects_with_actions": len(per_project),
                "harmful_action_fraction": 1.0 - macro_precision,
                "mean_selected_true_utility": float(np.mean(selected_utility[accepted])),
                "pass": (
                    macro_precision >= macro_precision_min
                    and worst_precision >= worst_precision_min
                    and len(per_project) >= projects_with_actions_min
                    and coverage >= modified_fraction_min
                ),
            })
    eligible = [candidate for candidate in candidates if candidate["pass"]]
    eligible.sort(key=lambda row: (
        -row["modified_file_fraction"], -row["mean_selected_true_utility"],
        row["gate_threshold"], row["rank_threshold"],
    ))
    return {
        "selected": eligible[0] if eligible else None,
        "candidates": candidates,
        "state": "PASS" if eligible else "STOP_INSUFFICIENT_INTRA_FILE_RANKING_PRECISION",
    }
