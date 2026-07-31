from __future__ import annotations

import pytest


torch = pytest.importorskip("torch")

from kfrank.representation import LineCodeGSeq


def test_graph_sequential_model_output_shapes() -> None:
    model = LineCodeGSeq(
        embed_dim=8,
        ggnn_hidden_dim=8,
        bafn_output_dim=6,
        dropout=0.0,
        device=torch.device("cpu"),
        num_relations=2,
        ggnn_layers=1,
        gru_hidden_dim=4,
        gru_num_layers=1,
    )
    files = [torch.randn(3, 8), torch.randn(2, 8)]
    edges = [
        torch.tensor([[0, 1], [1, 2]], dtype=torch.long),
        torch.tensor([[0], [1]], dtype=torch.long),
    ]
    edge_types = [
        torch.tensor([0, 1], dtype=torch.long),
        torch.tensor([1], dtype=torch.long),
    ]
    file_logits, line_logits = model(files, edges, edge_types)
    assert file_logits.shape == (2, 1)
    assert line_logits.shape == (2, 3)
    assert torch.isneginf(line_logits[1, 2])
