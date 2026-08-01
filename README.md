# KFRank

KFRank is a unified source-calibrated fuzzy decision-and-ranking architecture
for cross-project file-level defect prediction and line-level defect
localization. It integrates graph-sequential source-code representation,
source-calibrated fuzzy evidence, metric-aligned output interventions, and
branch-wise risk control in one method.

The implementation used by the manuscript is frozen as
[`v1.0.0`](https://github.com/Wukingz/KFRank/tree/v1.0.0). Its complete default
method settings are recorded in [`configs/kfrank_default.json`](configs/kfrank_default.json).

This repository contains source code only. It does **not** distribute the
paper's task-level predictions, metric tables, frozen outputs, raw benchmark,
or model checkpoints.

## Architecture

1. **Graph-sequential representation:** CodeBERT line embeddings are enriched
   by a Bi-GRU and a multi-relational GGNN over control- and data-flow edges.
2. **Fuzzy evidence modeling:** source-project observations calibrate fuzzy
   reliability, uncertainty, and action-utility evidence.
3. **Metric-aligned intervention:** separate file and line actions support
   discrimination, fixed-budget recall, and inspection effort.
4. **Branch-wise risk control:** a label-free trust envelope selects the
   conservative or high-trust route without target labels or project-specific
   constants.

## Repository layout

```text
src/kfrank/
  representation/  CodeBERT, Bi-GRU, MR-GGNN, file and line prediction
  fuzzy/           fuzzy calibration, rule utility, residual experts, ranking
  intervention/    exact file/line actions and sparse boundary intervention
  controller.py    source-calibrated branch-wise risk control
scripts/
  run_kfrank.py    command-line entry point for the final controller
configs/
  kfrank_default.json
tests/             synthetic protocol and neural-model smoke tests
docs/              architecture and reproduction instructions
```

## Installation

Python 3.10 or later is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -e ".[full,test]"
pytest -q
```

The base installation supports the final controller. The `full` extra adds the
fuzzy and graph-sequential dependencies required by the complete pipeline.

## Reproduction workflow

Prepare the benchmark and run the graph-sequential stage:

```bash
python -m kfrank.representation.preprocess
python -m kfrank.representation.train --help
python -m kfrank.representation.predict_cross --help
```

Construct the fuzzy evidence and metric-aligned interventions with the modules
under `kfrank.fuzzy` and `kfrank.intervention`, then apply the final controller:

```bash
python scripts/run_kfrank.py \
  --intervened path/to/intervened_release_metrics.csv \
  --reference path/to/reference_release_metrics.csv \
  --routes path/to/unlabeled_routes.csv \
  --output-dir outputs/kfrank
```

Input schemas, directory conventions, and stage ordering are documented in
[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md). No paper-result files are
required by the implementation.

## Python API

```python
from pathlib import Path
from kfrank import run_kfrank_from_files

paths = run_kfrank_from_files(
    intervened_path=Path("intervened.csv"),
    reference_path=Path("reference.csv"),
    routes_path=Path("routes.csv"),
    output_dir=Path("outputs/kfrank"),
    core_variant="KFRank-core",
)
```

## Data availability

Users must obtain the underlying benchmark in accordance with its original
terms. The expected local layout is described in the reproduction guide. Raw
source files, derived embeddings, PDGs, predictions, and paper results are
intentionally excluded from Git.

## Citation

The manuscript is in preparation. Until its final bibliographic record is
available, please cite:

```text
KFRank v1.0.0: https://github.com/Wukingz/KFRank/tree/v1.0.0
```

## License

KFRank is released under the [MIT License](LICENSE).
