# KFRank

KFRank ranks source lines for cross-project defect inspection and shows why
a line enters or leaves the inspection list. Reviewers can trace each fuzzy
rule’s contribution to risk and see which competing lines changed the order
at the budget cutoff.

Across **112 directed tasks spanning 32 releases of nine Java projects**,
KFRank improved end-to-end recall on **all nine targets** at the same
inspection budgets as LineCodeGSeq. Mean recall rose from **35.46% to 37.74%**.
Across tasks, the inspection lists included **1,004 more annotated defective-line
occurrences**, counting each transfer separately.

[Reproduction guide](docs/REPRODUCIBILITY.md) · [Training settings](docs/TRAINING_CONFIGURATION.md) · [75 descriptors](docs/DESCRIPTORS.md) · [Decision rules](docs/ARCHITECTURE.md)

## How KFRank prioritizes lines

1. **Estimate risk.** CodeBERT, a bidirectional GRU and a multi-relational
   graph network produce an initial file probability and line scores.
2. **Trace the evidence.** Seven fuzzy rules combine predictions with local
   code cues. Each rule contributes a signed amount to the line’s risk.
3. **Select files.** Memberships fitted on source data feed separate models
   for file discrimination and classification. Controlled ranking uses the
   initial file probability. End-to-end inspection uses the refined class
   probability. Both select files at or above 0.5.
4. **Rank lines.** When a line’s structural utility percentile exceeds its
   fuzzy risk percentile, KFRank adds 30% of the gap to its risk percentile.
   This preserves the leading line and makes changes near the cutoff traceable.

## Install and test

```bash
python -m pip install -e ".[test]"
python -m pytest -q
python scripts/run_kfrank.py --help
```

Install `.[full,test]` when running the separate representation code as well.
The fitting and prediction interface uses prepared numeric descriptors:

```bash
python scripts/run_kfrank.py fit --file-training file_source.npz --line-training line_source.npz --outer-target camel --model models/camel.joblib
python scripts/run_kfrank.py predict --model models/camel.joblib --inputs target_inputs.npz --output outputs/target_predictions.npz
python scripts/run_kfrank.py predict --gate refined --model models/camel.joblib --inputs all_target_inputs.npz --output outputs/refined.npz
```

Before fitting memberships and evidence models, KFRank excludes tasks that
use the outer project in either role. Prediction takes label-free arrays.
The classification anchor determines the file decision. The discrimination
anchor supplies the continuous score for AUC.

For the matched-budget comparison, `model.inspection_lists(inputs, base_line_scores)`
returns the three inspection orders for a complete task. See the
[evaluation protocol](docs/REPRODUCIBILITY.md#evaluation) for inputs and tie
handling and the [rule decomposition](docs/ARCHITECTURE.md) for signed effects.

## Reproducing the experiments

See the [training configuration](docs/TRAINING_CONFIGURATION.md) for the
CodeBERT encoder, joint objective, source-project checkpoint selection,
hyperparameters and measured fitting costs.

The [descriptor reference](docs/DESCRIPTORS.md) defines the 55 line inputs
and 20 file inputs in model order. Download the
[line dictionary](docs/descriptors/line_descriptors.csv) or
[file dictionary](docs/descriptors/file_descriptors.csv) to check column order.

The representation scripts preserve directed edge types and select each
source model by minimum joint validation loss. The evidence CLI reuses
contextual predictions through [prepared arrays](docs/REPRODUCIBILITY.md).
For a new run, supply the [Java benchmark](https://github.com/awsm-research/line-level-defect-prediction)
and [CodeBERT](https://huggingface.co/microsoft/codebert-base), then prepare
the graphs and feature arrays. Checkpoints, feature pools and archived
predictions are stored separately from this repository.

The primary evaluation uses one [fixed configuration](configs/kfrank_default.json)
across the nine projects used to develop the architecture. A separate nested
analysis selects parameters within that architecture, excluding the outer
project from both task roles in every inner fold.

## Layout

- `src/kfrank/evidence.py`: fixed fuzzy risk, dual file anchors, final API.
- `src/kfrank/fuzzy/`: membership and structural descriptor utilities.
- `src/kfrank/representation/`: graph–sequential training and prediction.
- `scripts/run_kfrank.py`: fit/predict CLI for prepared arrays.
- `configs/kfrank_default.json`: descriptive manifest of fixed settings.
- `tests/`: exclusion, inference, serialization and model checks.

The implementation follows **KFRank-evidence-anchor-v1** in the revised
manuscript. For projects using the earlier API, see the
[migration guide](docs/MIGRATION.md).

## License

[MIT](LICENSE). Obtain benchmark and pretrained assets under their own terms.
