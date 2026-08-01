# Reproducing KFRank from source

This repository provides the complete implementation but intentionally omits
raw benchmark data, trained weights, intermediate predictions, and paper
result tables. Reproduction therefore starts from a locally obtained copy of
the benchmark.

The manuscript implementation is frozen at tag `v1.0.0`. The corresponding
global fuzzy-evidence, intervention, and routing settings are recorded in
`configs/kfrank_default.json`; fold-specific quantities are recalibrated from
the source side of each outer-target-excluded fold.

## 1. Environment

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -e ".[full,test]"
pytest -q
```

For GPU execution, install the PyTorch build appropriate for the local CUDA
runtime before installing KFRank.

## 2. Data layout

The graph-sequential loaders expect the following structure by default:

```text
datasets/
  preprocessed_data/
    <release>.csv
  sourcecode/
    <project>/<release>/
      <file>_pdg.txt
      <file>_label.txt
```

Each preprocessed row represents one source line and supplies its filename,
line text, file label, and line label. PDG files contain typed control-flow and
data-flow edges aligned with the source-line order.

## 3. Graph-sequential representation

The modules under `src/kfrank/representation` are the integrated version of
the original multi-relational graph neural network with sequential context
fusion:

- `preprocess.py`: source-line preprocessing;
- `extract_pdg.py` and `convert_pdg.py`: PDG extraction and conversion;
- `model.py`: Bi-GRU/MR-GGNN fusion with file and line heads;
- `train.py`: joint training;
- `predict_cross.py` and `predict_within.py`: prediction generation.

Use each module's `--help` output for run-specific arguments. CodeBERT assets
may be supplied through a local Hugging Face cache in offline environments.

## 4. Fuzzy evidence and intervention

`src/kfrank/fuzzy` contains the source-calibrated fuzzifiers, interval type-2
representations, rule utilities, file experts, residual line models, and
budget-aware ranking components. `src/kfrank/intervention` contains the exact
file/line action operators and sparse boundary-action selection used by the
final architecture.

All calibration must be performed inside the source side of each
leave-one-project-out fold. Target labels must remain unavailable until final
evaluation.

## 5. Final branch-wise control

The controller expects three aligned CSVs identified by `target` and
`release_key`:

- **intervened:** `variant` plus `AUC`, `BA`, `MCC`, `Recall20LOC`, and
  `Effort20Recall` for the metric-aligned KFRank core;
- **reference:** the same five metric columns for the conservative route;
- **routes:** `project_enabled` and label-free `release_trust` evidence.

Run:

```bash
python scripts/run_kfrank.py \
  --intervened path/to/intervened.csv \
  --reference path/to/reference.csv \
  --routes path/to/routes.csv \
  --output-dir outputs/kfrank \
  --core-variant KFRank-core
```

The output directory contains release-level decisions, project-level means,
and a JSON record of fold calibration. The implementation checks identity
alignment and duplicate keys but imposes no fixed project or task count.

## 6. Determinism

The controller and exact action operators are deterministic for fixed inputs.
Neural retraining can vary with the accelerator, CUDA/cuDNN, PyTorch version,
and nondeterministic kernels. Record software versions, seeds, data manifests,
and checkpoint hashes for every full reproduction run.
