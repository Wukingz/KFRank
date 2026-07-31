# KFRank architecture

KFRank is exposed as one integrated method, not as a neural predictor followed
by an unrelated post-processing utility. Its learned representations, fuzzy
evidence channel, metric-aligned decisions, and risk controller serve the same
file-discrimination and line-localization objectives.

## 1. Graph-sequential representation

Each source file is represented as a sequence of line embeddings. A
bidirectional GRU models lexical and sequential context, while a
multi-relational gated graph neural network propagates control-flow and
data-flow information. A learned gate fuses the two contextual views. The
result supports an attention-pooled file score and a line-wise ranking score.

The implementation is under `src/kfrank/representation`.

## 2. Source-calibrated fuzzy evidence

KFRank derives source-side evidence variables and calibrates fuzzy membership
functions within each leave-one-project-out fold. The evidence channel makes
the transition from continuous reliability cues to bounded actions explicit.
No label from the held-out target project is available during calibration.

## 3. Metric-aligned output intervention

File and line outputs are treated as distinct but coupled decision branches.
File actions support ranking and threshold-sensitive discrimination, whereas
line actions support fixed-budget recall and inspection effort. Conservative
bounds and utility-aware rules prevent the same action from being assumed
beneficial for every metric.

## 4. Branch-wise risk control

The final controller first tests whether an unlabeled target lies within the
source-calibrated trust envelope. Inside-envelope tasks retain the KFRank core
output. Outside-envelope tasks use conservative recovery for both branches;
the line branch may retain the intervention only when its release trust exceeds
a source-only high-confidence threshold. File and line decisions are therefore
decoupled where their empirical risk differs.

`src/kfrank/controller.py` is the clean public implementation of this final
stage. It does not inspect target labels, target project names, filenames, or
target-specific constants when selecting a route.

The supporting fuzzy components are under `src/kfrank/fuzzy`, and the exact
metric-aligned action operators are under `src/kfrank/intervention`.
