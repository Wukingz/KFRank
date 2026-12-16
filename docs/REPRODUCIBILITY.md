# Evidence-stage reproduction

This repository provides representation training, cross-project prediction,
and evidence fitting and ranking for prepared arrays. Supply the benchmark
data, pretrained encoder, and prepared features for your runs.

## Environment

The [training configuration](TRAINING_CONFIGURATION.md) records the
reference encoder files, objective, selection rule and timing boundaries.

The audited evidence runs used Python 3.12.14, NumPy 2.4.4, pandas 3.0.2 and
scikit-learn 1.8.0. Package minimum versions permit use of the API but are not
a guarantee of bitwise reproduction. Neural checkpoint provenance is separate.

## Training NPZs

Use the [descriptor reference](DESCRIPTORS.md) for formulas, edge cases and
reconstruction checks. The [line CSV](descriptors/line_descriptors.csv) and
[file CSV](descriptors/file_descriptors.csv) give zero-based column indices
for both training and prediction arrays.

Both `file_source.npz` and `line_source.npz` contain:

- `x`: finite float32 [N,20] for files or [N,55] for lines;
- `labels`: binary [N];
- `source_projects`, `target_projects`: Unicode [N], aligned task roles.

Feature order is `fuzzy.schema.FEATURE_FIELDS` for files and
`fuzzy.structural_line_features.STRUCTURAL_MODEL_FIELDS` for lines. The latter
module builds structural descriptors from prediction/code rows. Primary risk
is exposed in `kfrank.primary_fuzzy_risk`. The caller must prepare the full
descriptor pools and preserve their identities and ordering. Object arrays
are rejected by the CLI loader.

The API filters the outer target in both task roles before fitting. Supply
already sampled source pools to reproduce the manuscript: at most 12,000
file rows per permitted target-role project, sampled proportionally by class;
at most 2,000 line rows per permitted directed task, reserving up to half for
positives and filling the remaining capacity from negatives (or positives
when negatives are insufficient). Preserve all rows when below the cap.
Source observations include all prediction-positive files, not only genuinely
defective ones. Filtering source pools must precede source-fitted preprocessing.

File sampling uses seed `101 + index` in the original alphabetical order of
the nine projects. Sort selected row indices within each project before pooling.
For line sampling, follow the [seed calculation in KFRank.fit](../src/kfrank/evidence.py#L84)
with the original manifest index in place of 101. Preserve the original indices
after excluding a project. The line estimator itself uses index 101.
Keep tasks in manifest order and sort selected row indices within each task.
Reordering a pool may change its early-stopping split. Prepare samples before
calling the fit CLI.

## Label-free prediction NPZ

Exactly these seven fields are accepted:

- `file_x`: [F,20], same file feature order;
- `file_base`: [F] initial probabilities in [0,1];
- `file_names`: unique Unicode [F];
- `line_x`: [L,55], structural feature order;
- `fuzzy_scores`: [L], primary fuzzy risk at original precision;
- `line_file_indices`: integer [L], indices into file arrays;
- `line_numbers`: integer [L], source line identity within a file.

Supply all evaluated lines for each selected file. The default `--gate initial`
selects files with initial probability >= 0.5. Use `--gate refined` or
`model.predict(inputs, gate="refined")` for the end-to-end pipeline, which
thresholds `file_class_probabilities` at 0.5 inclusive. Supplying all files
covers both gates, including newly selected files. The output `line_gate`
records the selected set for that run.
Do not filter using target labels. Input order resolves ties; sort/order rows
as in the recorded prediction manifest. Negative-gate files may have no line
rows. Extra fields, including labels, are rejected. The CLI needs a trusted
local model saved by this version; joblib must not load untrusted objects.

Outputs contain the two file scores, binary decisions, prediction-defined gate,
line scores and ranks, utility and reinforcement. Non-inferred line ranks are
0 and their numeric score fields are NaN. These are exclusion markers, not
valid ranking scores. An eligible file lacking line inputs raises an error.

## Evaluation

Evaluate annotations separately after producing outputs. File AUC uses the
risk score; BA/MCC use `file_decisions`. Line metrics use only eligible files
with at least one annotated defective line. R20 counts defects within
ceil(0.2*LOC); E20 is the rank of the ceil(0.2*defects)-th defect divided by LOC.
Average line metrics over files, then tasks within a project, then equally
across projects. Architecture development and evaluation used the same
nine-project benchmark. The separate nested analysis tests parameter
selection with a fixed architecture and fixed contextual predictions.

For Table 5, call `model.inspection_lists(inputs, base_line_scores)` once
per directed task with **all evaluated lines** in the input arrays. Use the
raw upstream line scores aligned to the rows of `line_x`. The result maps
`LineCodeGSeq`, `initial`, and `refined` to zero-based row indices in
inspection order. Evaluate the returned lists against annotations separately.

The matched-budget comparison orders selected lines by
ascending one-based rank divided by evaluated file length. Break ties by
descending initial file probability, then ascending filename. For each task,
use the smaller of the ceiling of 20% of all evaluated lines and the smallest
selected line count across pipelines. Count all retained defective lines
in the denominator. Inspection of nondefective files consumes this budget.
Average recall across tasks within each target and then across targets.
Sum detections across tasks, counting each line once per task where reached.

## Representation inputs

Use the [source checkpoint selection rule](TRAINING_CONFIGURATION.md#checkpoint-selection)
to identify the predictor for each task. Keep its file probabilities and
line scores fixed across downstream comparisons. Align files and lines by
task, file name and line number before constructing the evidence matrices.
