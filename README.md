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
4. A fixed 0.30 reinforcement forms the final line ordering. Line inference
   uses the initial file probability >= 0.5, never the target defect label.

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
```

The training API excludes the outer project in both source and target roles
before membership/model fitting. The prediction schema rejects annotation
fields. A file classification decision uses the classification anchor, not
the continuous discrimination score.

## Scope and reproducibility

See the [training configuration](docs/TRAINING_CONFIGURATION.md) for the
CodeBERT snapshot, joint objective, source-project checkpoint selection,
hyperparameters and measured fitting costs.

The [descriptor reference](docs/DESCRIPTORS.md) defines the 55 line inputs
and 20 file inputs in model order. Download the
[line dictionary](docs/descriptors/line_descriptors.csv) or
[file dictionary](docs/descriptors/file_descriptors.csv) to check column order.

This source-only repository does not include the benchmark, embeddings,
checkpoints, prepared feature pools, or paper prediction archives.
The CLI is an evidence-stage interface, not a one-command raw-Java-to-paper
reproduction. See [schemas and exact sampling requirements](docs/REPRODUCIBILITY.md).
The paper retains distinct edge types and selects each source model by minimum
validation loss. The evidence experiments reuse the resulting predictions.

The nine-project benchmark informed architecture selection. Independent
post-selection validation is pending. The manuscript reports conditional
line inspection and end-to-end defect coverage under a fixed inspection budget.

## Layout

- `src/kfrank/evidence.py`: fixed fuzzy risk, dual file anchors, final API.
- `src/kfrank/fuzzy/`: membership and structural descriptor utilities.
- `src/kfrank/representation/`: graph–sequential model and historical scripts.
- `scripts/run_kfrank.py`: fit/predict CLI for prepared arrays.
- `configs/kfrank_default.json`: descriptive manifest of fixed settings.
- `tests/`: exclusion, inference, serialization and model checks.

The configuration JSON records the fixed implementation; the CLI does not
offer an unvalidated parameter-search mode. Cite the actual commit used,
rather than the historical v1.0.0 tag, for experiments with this revision.

## License

[MIT](LICENSE). Obtain benchmark and pretrained assets under their own terms.
