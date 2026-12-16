# KFRank

KFRank connects graph–sequential code representations to inspectable fuzzy
evidence, separate file outputs, and reinforced within-file priorities.
The current development implementation corresponds to
**KFRank-evidence-anchor-v1** in the revised manuscript.

The historical `v1.0.0` tag contains a different controller architecture.
It is preserved for provenance and does not reproduce the revised method.
This development revision is `2.0.0.dev0`; it is not a tagged stable release.

## Current method

1. Contextual representation supplies initial file and line predictions.
2. Seven fixed fuzzy rules combine prediction and local code evidence.
3. Source-fitted memberships feed separate file discrimination and
   classification anchors and a structural line-utility estimator.
4. Controlled ranking selects files at an initial probability of at least 0.5.
   End-to-end inspection applies the same threshold to the refined class
   probability. Both use a fixed 0.30 reinforcement and label-free inputs.

No residual A/B adjustment, C exchange, branch routing, fallback, or earn-back
is used by the current API. Historical experiment modules have been removed
from the active source tree; see [migration notes](docs/MIGRATION.md).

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

The training API excludes the outer project in both source and target roles
before membership/model fitting. The prediction schema rejects annotation
fields. A file classification decision uses the classification anchor, not
the continuous discrimination score.

For the matched-budget comparison, `model.inspection_lists(inputs, base_line_scores)`
returns the three inspection orders for a complete task. See the
[evaluation protocol](docs/REPRODUCIBILITY.md#evaluation) for inputs and tie
handling and the [rule decomposition](docs/ARCHITECTURE.md) for signed effects.

## Scope and reproducibility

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
Supply the benchmark and pretrained encoder separately. Checkpoints, prepared
feature pools and archived predictions are external to this source distribution.

The nine-project benchmark informed architecture development. The primary
evaluation fixes one configuration across targets. A separate nested
experiment selects parameters within the fixed architecture, excluding the
outer project from both source and target roles in every inner fold.

## Layout

- `src/kfrank/evidence.py`: fixed fuzzy risk, dual file anchors, final API.
- `src/kfrank/fuzzy/`: membership and structural descriptor utilities.
- `src/kfrank/representation/`: graph–sequential training and prediction.
- `scripts/run_kfrank.py`: fit/predict CLI for prepared arrays.
- `configs/kfrank_default.json`: descriptive manifest of fixed settings.
- `tests/`: exclusion, inference, serialization and model checks.

The configuration JSON records the fixed settings used by the evidence models.
The CLI uses these settings without a parameter search.

## License

[MIT](LICENSE). Obtain benchmark and pretrained assets under their own terms.
