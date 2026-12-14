# KFRank training configuration

KFRank trains a graph–sequential predictor for each source project. Its file
probabilities and line scores are stored once for each directed task. The
evidence learners reuse these predictions when fitting and ranking.

[Checkpoint selection](#checkpoint-selection) · [CodeBERT](#codebert-snapshot) · [Training parameters](#representation-parameters) · [Objective](#joint-objective) · [Evidence models](#evidence-models) · [Timing](#computational-cost)

## Checkpoint selection

**Reported experiment.** For each of the nine source projects, retain the
epoch with the **lowest loss on that project's validation release**. Use that
source model for the corresponding cross-project predictions. This criterion
applies to the representation predictor. The supplementary evidence-model
search uses separate criteria described below.

The graph retains directed edges and their types during training, validation
and prediction. Dotted and solid edges in the graph export carry IDs 1 and 2.
ID 0 is reserved for self-loops. With these IDs, the
[relation-indexed layer](../src/kfrank/representation/model.py) requires
three slots to process both dependence types.

The evidence experiments start from the archived contextual predictions.
The sections below specify the reference encoder and training parameters.

## CodeBERT snapshot

The reference encoder and tokenizer use
[`microsoft/codebert-base`](https://huggingface.co/microsoft/codebert-base/tree/3b0952feddeffad0063f274080e3c23d75e7eb39)
at revision `3b0952feddeffad0063f274080e3c23d75e7eb39`. The six files
below match byte for byte across the retained model directory, its ZIP
archive and the cached snapshot. These hashes identify the available
pretrained files. The original server run did not record a revision identifier
in the available artifacts.

| File | SHA-256 |
| --- | --- |
| `config.json` | `742474d6148a061fa975dadc09ce93725fa9673c55421ed316ef75532cc6b7aa` |
| `merges.txt` | `1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5` |
| `pytorch_model.bin` | `28b61fd8fa069f6bc966f4cb9572a4026ab2a784fca8fb224020d91b744e32d6` |
| `special_tokens_map.json` | `7638f5bbbe86ef6d604ef28ad3647dc690d6d117c81c0d63e885416be8da1150` |
| `tokenizer_config.json` | `994f46754c5bf4014f1aa92d34b1374319c3a6b3f702105cd5b742beaecd18ce` |
| `vocab.json` | `06b4d46c8e752d410213d9548eb27a54db70fda0319b6271fb8d59dead5e1cab` |

The reference implementation loads the RoBERTa model and tokenizer from the
same directory. For each source line it masks padding and takes the first
token's last hidden state (`last_hidden_state[:, 0, :]`). CodeBERT runs in
evaluation mode without gradient tracking. The optimizer updates the task
network and the two loss weights.

## Representation parameters

The following reference values come from the retained encoder configuration,
launch settings and [model definitions](../src/kfrank/representation/model.py).

| Component | Parameter | Reference value |
| --- | --- | --- |
| CodeBERT | Transformer layers / attention heads / hidden width | 12 / 12 / 768 |
| Tokenization | Block length per line | 75 tokens |
| Training input | Maximum rows per file | 1,200 |
| Bi-GRU | Layers / hidden width per direction | 1 / 384 |
| MR-GGNN | Propagation layers / state width | 1 / 768 |
| Prediction heads | Hidden width of line MLP and file attention MLP | 512 |
| Regularization | Dropout / weight decay | 0.30 / 0.01 |
| Optimization | Optimizer / model learning rate / task-weight learning rate | AdamW / 0.0002 / 0.002 |
| Optimization | Maximum gradient norm for task network | 5 |
| Schedule | Files per batch / epochs / seed | 16 / 10 / 0 |

## Joint objective

The [two prediction heads and loss module](../src/kfrank/representation/model.py)
share a contextual representation. The [reference loss computation](../src/kfrank/representation/train.py)
uses binary cross-entropy on file logits and positive-weighted binary
cross-entropy on valid line logits. The reference line weight is the number
of negative training lines divided by the number of positive training lines,
with a fallback of 1 when the training set contains no positive lines.
Padding contributes no line targets.

$$
\mathcal L_{\mathrm{rep}} =
\sum_{t\in\{\mathrm{file},\mathrm{line}\}}
\left( e^{-\rho_t}\mathcal L_t + \tfrac{1}{2}\rho_t \right).
$$

Both log-weight parameters start at zero and are optimized with the task
network. These learned weights control supervision during training. The
fixed coefficient 0.30 acts later on within-file rank percentiles.

## Evidence models

For each outer fold, remove the target project in both task roles before
sampling or fitting memberships. See the [array and sampling protocol](REPRODUCIBILITY.md),
[75 input definitions](DESCRIPTORS.md) and [fixed configuration](../configs/kfrank_default.json).

| Primary setting | File level | Line level |
| --- | --- | --- |
| Sampling cap | 12,000 rows per permitted target-role project | 2,000 rows per permitted task |
| Inputs and memberships | 20 to 60 | 55 to 165 |
| Estimator | Two class-balanced logistic regressions | Histogram gradient boosting |
| Capacity | C = 0.03 and 0.10, liblinear, up to 400 iterations | Up to 100 iterations, 31 leaves, at least 25 rows per leaf |
| Other settings | Blends 0.30 and 0.50, classification threshold 0.50 | Learning rate 0.06, L2 0.30, validation fraction 0.10, patience 10 |
| Inference | Initial probability at least 0.50 admits a file to controlled line ranking | Asymmetric rank reinforcement 0.30 |

In the supplementary matched experiment, KFRank tested common multipliers
of 1/3, 1 and 3 for both file C values and boosting limits of 30, 100 and
300 for lines. The selection criteria were maximum mean validation AUC for
files and maximum mean validation recall at 20% LOC minus effort at 20%
recall for lines. We refitted the selected settings on the eight permitted
projects. The fixed primary settings and the fold-specific selections are
separate experiments.

## Computational cost

The primary run across nine projects and 112 directed tasks took approximately
**24 hours on one NVIDIA GeForce RTX 3090**. This elapsed time covers
representation learning, evidence fitting and inference together. The
original run has no separate stage timers in the retained records.

The controlled inference gate admitted 51,513 of 181,464 file instances.
The structural utility model evaluated 13,047,829 of 18,860,240 line
observations. This reduced the number of rows scored by that model by
30.82%. The percentage describes input volume. The stored contextual
predictions support repeated evidence comparisons without retraining the
representation predictor.

### Supplementary matched experiment

These are **KFRank fitting times in seconds**. Each candidate column sums
three fits for one fold and level. Each refit column times the single
selected configuration at that level. A file fit trains both file anchors.
Timers surround the training call after loading the samples and stop before
validation or test prediction. They exclude metric computation and prediction
serialization. Column sums accumulate individual timers across jobs.

| Outer project | File candidates | Line candidates | File refit | Line refit |
| --- | ---: | ---: | ---: | ---: |
| ActiveMQ | 5.312 | 93.032 | 2.047 | 23.594 |
| Camel | 5.547 | 93.656 | 1.875 | 24.938 |
| Derby | 5.391 | 87.297 | 1.735 | 11.828 |
| Groovy | 5.985 | 83.142 | 2.250 | 13.484 |
| HBase | 5.985 | 70.297 | 1.875 | 30.078 |
| Hive | 5.875 | 61.141 | 2.187 | 47.047 |
| JRuby | 5.625 | 49.938 | 2.078 | 20.125 |
| Lucene | 6.515 | 48.095 | 2.296 | 8.625 |
| Wicket | 5.687 | 39.688 | 1.859 | 40.093 |
| **Total** | 51.922 | 626.286 | 18.202 | 219.812 |

Median final refit times were **2.05 s** for files and **23.59 s** for lines.
All 54 candidate fits and 18 final refits reused existing contextual
predictions. The matched jobs used Python 3.12.16, NumPy 2.4.4, pandas
3.0.2, SciPy 1.17.1 and scikit-learn 1.8.0. The primary evidence reruns
used Python 3.12.14, NumPy 2.4.4, pandas 3.0.2 and scikit-learn 1.8.0.
