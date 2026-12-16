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
                             "source_line_number":2*i+1, "file-label":label, "line-label":label*(i==0), "is_test_file":False})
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
    predictions = pd.read_csv(output)
    assert predictions["line-number"].tolist() == [1, 2, 3] * 2
    assert predictions["source-line-number"].tolist() == [1, 3, 5] * 2


def test_preprocessing_preserves_source_positions(tmp_path, monkeypatch):
    import pandas as pd
    from kfrank.representation import preprocess

    monkeypatch.setattr(preprocess, "all_releases", {"demo": ["demo-1"]})
    for key in ("file_lvl_dir", "line_lvl_dir", "save_dir"):
        monkeypatch.setattr(preprocess, key, str(tmp_path) + "/")
    pd.DataFrame([{"File": "A.java", "Bug": True, "SRC": "a();\n// note\n\nb();"}]).to_csv(
        tmp_path / "demo-1_ground-truth-files_dataset.csv", index=False)
    pd.DataFrame([{"File": "A.java", "Line_number": 4}]).to_csv(
        tmp_path / "demo-1_defective_lines_dataset.csv", index=False)
    preprocess.preprocess_data("demo")
    rows = pd.read_csv(tmp_path / "demo-1.csv")
    assert rows["line_number"].tolist() == [1, 2]
    assert rows["source_line_number"].tolist() == [1, 4]
    assert rows["line-label"].tolist() == [False, True]


def test_graph_coverage_and_missing_inputs(tmp_path, monkeypatch, capsys):
    import warnings
    from kfrank.representation import data, convert_pdg

    directory = tmp_path / "sourcecode" / "demo" / "demo-1"
    directory.mkdir(parents=True)
    monkeypatch.setattr(data, "data_root", str(tmp_path))
    monkeypatch.setattr(convert_pdg, "preprocessed_file_path", str(tmp_path) + "/")
    monkeypatch.setattr(convert_pdg, "source_code_path", str(tmp_path / "sourcecode"))
    (tmp_path / "demo-1.csv").write_text("filename\nA.java\nB.java\n")
    (directory / "A_pdg.dot").write_text(
        'digraph PDG {\n'
        'a [style = filled, label = "x <1>", fillcolor = white, shape = ellipse];\n'
        'b [style = filled, label = "y <2>", fillcolor = white, shape = ellipse];\n'
        'a -> b [style = dotted, label="x"];\n'
        'b -> a [style = solid, label="y"];\n}\n')
    with pytest.raises(FileNotFoundError, match="B_pdg.dot"):
        convert_pdg.get_all_pdg("demo", "demo-1")
    (directory / "B_pdg.dot").write_text("digraph PDG {\n}\n")
    convert_pdg.get_all_pdg("demo", "demo-1")
    assert "2 graphs converted, 1 with line edges, 1 without" in capsys.readouterr().out
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        edges, types = data.load_graph_for_file("demo", "demo-1", "A.java", 2)
        assert edges.tolist() == [[0, 1], [1, 0]]
        assert types.tolist() == [1, 2]
        empty, _ = data.load_graph_for_file("demo", "demo-1", "B.java", 2)
        assert empty.shape == (2, 0)
    with pytest.warns(RuntimeWarning, match="C_pdg.txt"):
        data.load_graph_for_file("demo", "demo-1", "C.java", 2)


def test_graph_tool_failure_reports_file_and_error(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from kfrank.representation import extract_pdg

    path = str(tmp_path / "source folder" / "A.java")

    def failed(command, **kwargs):
        assert command[-2] == path
        return SimpleNamespace(returncode=1, stderr="tool failed")

    monkeypatch.setattr(extract_pdg.subprocess, "run", failed)
    with pytest.raises(RuntimeError, match="A.java.*tool failed"):
        extract_pdg.extract_graph(path)
