"""Graph-sequential representation used by KFRank.

The module fuses bidirectional sequential context with multi-relational graph
context and produces coupled file-level and line-level predictions.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence


class RelGGNNLayer(nn.Module):
    """One relation-aware gated graph propagation layer."""

    def __init__(self, dim: int, num_relations: int) -> None:
        super().__init__()
        self.rel_linears = nn.ModuleList(
            nn.Linear(dim, dim, bias=True) for _ in range(num_relations)
        )
        self.gru = nn.GRUCell(dim, dim)

    def forward(
        self, h: Tensor, edge_index: Tensor, edge_type: Tensor
    ) -> Tensor:
        if edge_type.shape != (edge_index.size(1),):
            raise ValueError("Each directed edge needs exactly one relation ID")
        if torch.any((edge_type < 0) | (edge_type >= len(self.rel_linears))):
            raise ValueError("Relation ID outside the configured graph relation slots")
        if edge_index.numel() == 0:
            return h
        src, dst = edge_index
        aggregate = torch.zeros_like(h)
        for relation, projection in enumerate(self.rel_linears):
            mask = edge_type == relation
            if torch.any(mask):
                aggregate.index_add_(0, dst[mask], projection(h[src[mask]]))
        degree = torch.zeros(h.size(0), device=h.device)
        degree.index_add_(0, dst, torch.ones_like(dst, dtype=torch.float))
        aggregate = aggregate / degree.clamp(min=1.0).unsqueeze(-1)
        return self.gru(aggregate, h)


class RelGGNNEncoder(nn.Module):
    """Stacked relation-aware gated graph propagation."""

    def __init__(
        self,
        dim: int,
        num_relations: int,
        num_layers: int = 3,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            RelGGNNLayer(dim, num_relations) for _ in range(num_layers)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, h: Tensor, edge_index: Tensor, edge_type: Tensor
    ) -> Tensor:
        for layer in self.layers:
            h = self.dropout(layer(h, edge_index, edge_type))
        return h


class GraphSequentialDefectModel(nn.Module):
    """Joint file classifier and line ranker for KFRank.

    Parameters follow the original experiment implementation so existing
    checkpoints and training scripts remain compatible.
    """

    def __init__(
        self,
        embed_dim: int,
        ggnn_hidden_dim: int,
        bafn_output_dim: int,
        dropout: float,
        device: torch.device,
        num_relations: int,
        ggnn_layers: int,
        gru_hidden_dim: int,
        gru_num_layers: int,
    ) -> None:
        super().__init__()
        self.device = device
        self.proj_in = (
            nn.Linear(embed_dim, ggnn_hidden_dim)
            if ggnn_hidden_dim != embed_dim
            else None
        )
        self.bigru = nn.GRU(
            input_size=embed_dim,
            hidden_size=gru_hidden_dim,
            num_layers=gru_num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if gru_num_layers > 1 else 0.0,
        )
        self.ggnn = RelGGNNEncoder(
            dim=ggnn_hidden_dim,
            num_relations=num_relations,
            num_layers=ggnn_layers,
        )
        self.ctx_dim = embed_dim
        self.seq_proj = nn.Linear(gru_hidden_dim * 2, self.ctx_dim)
        self.graph_proj = nn.Linear(ggnn_hidden_dim, self.ctx_dim)
        self.ctx_gate = nn.Linear(self.ctx_dim * 2, self.ctx_dim)

        fusion_dim = embed_dim + self.ctx_dim
        self.line_mlp = nn.Sequential(
            nn.Linear(fusion_dim, bafn_output_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(bafn_output_dim, 1),
        )
        self.file_attn_mlp = nn.Sequential(
            nn.Linear(fusion_dim, bafn_output_dim),
            nn.Tanh(),
            nn.Linear(bafn_output_dim, 1),
        )
        self.file_mlp = nn.Linear(fusion_dim, 1)

    def encode_file(
        self, line_embeddings: Tensor, edge_index: Tensor, edge_type: Tensor
    ) -> Tensor:
        """Fuse sequential and graph context for the lines of one file."""

        sequence, _ = self.bigru(line_embeddings.unsqueeze(0))
        sequence = sequence.squeeze(0)
        graph_input = (
            self.proj_in(line_embeddings)
            if self.proj_in is not None
            else line_embeddings
        )
        graph = self.ggnn(graph_input, edge_index, edge_type)
        sequence_context = F.relu(self.seq_proj(sequence))
        graph_context = F.relu(self.graph_proj(graph))
        gate = torch.sigmoid(
            self.ctx_gate(torch.cat([sequence_context, graph_context], dim=-1))
        )
        return gate * graph_context + (1.0 - gate) * sequence_context

    def forward(
        self,
        line_embedding_batch: Sequence[Tensor],
        edge_index_batch: Sequence[Tensor],
        edge_type_batch: Sequence[Tensor],
    ) -> tuple[Tensor, Tensor]:
        """Return file logits and padded line logits for a batch of files."""

        if not (
            len(line_embedding_batch)
            == len(edge_index_batch)
            == len(edge_type_batch)
        ):
            raise ValueError("representation and graph batch sizes must match")

        contextualized: list[Tensor] = []
        device_embeddings: list[Tensor] = []
        for line_embeddings, edge_index, edge_type in zip(
            line_embedding_batch, edge_index_batch, edge_type_batch
        ):
            line_embeddings = line_embeddings.to(self.device)
            device_embeddings.append(line_embeddings)
            contextualized.append(
                self.encode_file(
                    line_embeddings,
                    edge_index.to(self.device),
                    edge_type.to(self.device),
                )
            )

        code_tensor = pad_sequence(device_embeddings, batch_first=True)
        context_tensor = pad_sequence(contextualized, batch_first=True)
        padding_mask = code_tensor.abs().sum(dim=-1) == 0
        fused = torch.cat([code_tensor, context_tensor], dim=-1)

        line_logits = self.line_mlp(fused).squeeze(-1)
        line_logits = line_logits.masked_fill(padding_mask, float("-inf"))

        attention_scores = self.file_attn_mlp(fused).squeeze(-1)
        attention_scores = attention_scores.masked_fill(padding_mask, -1e9)
        attention = F.softmax(attention_scores, dim=-1)
        file_representation = torch.sum(attention.unsqueeze(-1) * fused, dim=1)
        file_logits = self.file_mlp(file_representation)
        return file_logits, line_logits


# Backward-compatible name used by the original training and prediction scripts.
LineCodeGSeq = GraphSequentialDefectModel


class MultiTaskLoss(nn.Module):
    """Learned uncertainty weighting for file and line objectives."""

    def __init__(self, num_tasks: int = 2) -> None:
        super().__init__()
        if num_tasks != 2:
            raise ValueError("KFRank defines exactly two prediction tasks")
        self.log_vars = nn.Parameter(torch.zeros(num_tasks))

    def forward(self, file_loss: Tensor, line_loss: Tensor) -> Tensor:
        file_precision = torch.exp(-self.log_vars[0])
        line_precision = torch.exp(-self.log_vars[1])
        return (
            file_precision * file_loss
            + 0.5 * self.log_vars[0]
            + line_precision * line_loss
            + 0.5 * self.log_vars[1]
        )
