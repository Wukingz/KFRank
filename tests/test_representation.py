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


def test_relation_slot_validation():
    from kfrank.representation import RelGGNNLayer
    layer = RelGGNNLayer(4, 2)
    with pytest.raises(ValueError, match="Relation ID"):
        layer(torch.randn(2, 4), torch.tensor([[0], [1]]), torch.tensor([2]))


def test_minimum_joint_loss_and_typed_transfer(tmp_path, monkeypatch):
    """Exercise training, validation and transfer with a tiny offline encoder."""
    from types import SimpleNamespace
    import pandas as pd
    from kfrank.representation import data, train, predict_cross, RelGGNNLayer

    class Encoder(torch.nn.Module):
        def forward(self, tokens, attention_mask):
            return SimpleNamespace(last_hidden_state=torch.ones(*tokens.shape, 8))

    tokenizer = SimpleNamespace(cls_token="<s>", sep_token="</s>", pad_token_id=0,
                                tokenize=str.split, convert_tokens_to_ids=lambda x: [1]*len(x))
    for mod in (train, predict_cross):
        monkeypatch.setattr(mod, "load_encoder", lambda args: (tokenizer, Encoder()))
    monkeypatch.setattr(data, "data_root", str(tmp_path))
    monkeypatch.setattr(data, "file_lvl_gt", str(tmp_path))
    for release in ("activemq-5.0.0", "activemq-5.1.0", "camel-2.10.0"):
        directory = tmp_path / "sourcecode" / release.split("-")[0] / release
        directory.mkdir(parents=True)
        rows = []
        for name, label in (("A", 1), ("B", 0)):
            (directory / (name+"_pdg.txt")).write_text("1 2\n2 3\n")
            (directory / (name+"_label.txt")).write_text("1\n2\n")
            for i in range(3):
                rows.append({"filename":name+".java", "code_line":"call();", "line_number":i+1,
                             "file-label":label, "line-label":label*(i==0), "is_test_file":False})
        pd.DataFrame(rows).to_csv(tmp_path/(release+".csv"), index=False)
    args = SimpleNamespace(save_model_dir=str(tmp_path)+"/", loss_dir=str(tmp_path)+"/",
        prediction_dir=str(tmp_path/"predictions")+"/", seed=0, max_train_LOC=1200,
        block_size=7, embed_dim=8, bafn_hidden_dim=4, dropout=0., device=torch.device("cpu"),
        num_relations=3, ggnn_layers=1, gru_hidden_dim=4, gru_num_layers=1,
        batch_size=2, lr_model=.001, lr_mlt=.002, weight_decay=.01, num_epochs=3,
        max_grad_norm=5, metric_topk_loc=.2, metric_target_recall=.2, file_pred_thresh=.5)
    traces = []
    forward = RelGGNNLayer.forward

    def watch(layer, h, index, types):
        traces.append((layer.training, types.tolist()))
        return forward(layer, h, index, types)

    monkeypatch.setattr(RelGGNNLayer, "forward", watch)
    # AUC peaks at epoch 3, joint loss reaches its minimum at epoch 2.
    losses = iter([1., .5, .75])
    auc = iter([.5, .6, .9])
    objective = train.MultiTaskLoss.forward

    def loss(module, file_loss, line_loss):
        if torch.is_grad_enabled():
            return objective(module, file_loss, line_loss)
        return file_loss.new_tensor(next(losses))

    monkeypatch.setattr(train.MultiTaskLoss, "forward", loss)
    monkeypatch.setattr(train, "roc_auc_score", lambda *args: next(auc))
    snapshots = []
    step = torch.optim.AdamW.step

    def track(optimizer, *a, **kw):
        result = step(optimizer, *a, **kw)
        snapshots.append(optimizer.param_groups[0]["params"][0].detach().clone())
        return result

    monkeypatch.setattr(torch.optim.AdamW, "step", track)
    quiet = lambda stream, **kwargs: stream
    train.train_model(args, "activemq", progress=quiet)
    ck = torch.load(tmp_path/"activemq/best_model.pth", map_location="cpu", weights_only=True)
    assert (ck["epoch"], ck["best_valid_loss"], ck["best_auc"]) == (2, .5, .6)
    assert next(iter(ck["optimizer_state_dict"]["state"].values()))["step"].item() == 2
    torch.testing.assert_close(next(iter(ck["model_state_dict"].values())), snapshots[1])
    assert len(traces) == 12 and sum(active for active, _ in traces) == 6
    predict_cross.predict_defective_files_in_releases(
        args, "activemq", {"activemq": ["camel-2.10.0"]}, progress=quiet)
    assert len(traces) == 14 and all(types == [1, 2] for _, types in traces)
    output = tmp_path/"predictions/activemq/activemq-5.0.0-camel-2.10.0.csv"
    assert len(pd.read_csv(output)) == 6
