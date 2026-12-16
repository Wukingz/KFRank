# KFRank evidence descriptors

Each row of `line_x` contains 55 values. Each row of `file_x` contains 20.
The IDs below start at 1. The UTF-8 CSV dictionaries include a zero-based
`column_index` and the exact `input_field` used by the model.

[Line dictionary (CSV)](descriptors/line_descriptors.csv) · [File dictionary (CSV)](descriptors/file_descriptors.csv) · [Array and sampling protocol](REPRODUCIBILITY.md)

[Line inputs](#line-inputs) · [File inputs](#file-inputs) · [Membership expansion](#membership-expansion) · [Verification](#verification)

## Construction order

1. Group rows by task and file in their recorded order. Use the initial file probability `p`, initial line scores and source text. Keep defect labels separate.
2. Compute the base risk `b`, code cues, fuzzy risk `q` and mixed score `m` for **every** evaluated line. Normalize `m` within the file to get `r` for file summaries.
3. Construct F01–F20 for every nonempty file. For the controlled ranking comparison, construct the full L01–L55 vector for rows in files with `p >= 0.5`. For end-to-end inspection, supply these vectors for every file selected by the refined class probability at the same 0.5 threshold. Supplying all files supports both modes.
4. Apply source-fitted memberships to each matrix. The file models use the file matrix. The utility estimator uses the line matrix. The rank adjustment follows utility estimation.

### Shared conventions

- `C(x) = min(1, max(0, x))`. A flag is 1 when its condition holds and 0 otherwise.
- `n` counts the evaluated rows of this file. Neighbors are other rows at offsets −2, −1, +1 and +2 within the file. Use recorded positions even if source line numbers have gaps.
- `minmax(x) = (x - min(x)) / (max(x) - min(x))` within a file. The archived preprocessing maps the vector to 0.5 when Python `math.isclose(min(x), max(x))` holds with the default tolerances. Apply this independently to the initial scores and to `m`.
- In the archived preprocessing, L01–L09 were written to ten decimal places after computing the mixed score. File summaries read the stored mixed score from `line-attention-score`. The original score is retained as `base-line-attention-score`. Round file coordinates to ten decimal places after deriving them. Store both model matrices as finite `float32` arrays. Keep the archived fuzzy scores separately at their recorded precision for ranking.
- For prepared inputs, supply all required columns. The [line builder](../src/kfrank/fuzzy/structural_line_features.py) reads precomputed L01–L09. If L01 is absent it tries `base-line-attention-score`, then `line-attention-score`. L03 and L04 fall back to `line-attention-score` and `prediction-prob`, respectively. Other absent numeric inputs default to zero. Missing source text is empty.

### Text conventions

Strip leading and trailing whitespace. Count non-overlapping matches with the flags
specified in [line_features.py](../src/kfrank/fuzzy/line_features.py) for L06–L09
and L14–L25, and [structural_line_features.py](../src/kfrank/fuzzy/structural_line_features.py)
for L31–L55. These modules give the exact regular expressions, including the inline
patterns in `structural_file_features`. The two control patterns differ on `throws`.

- Length counts characters. Tokens and operators use `TOKEN_RE` and `OPERATOR_RE`. Comment prefixes are `//`, `/*`, `*` and `*/`. L09 also checks for a case-insensitive prefix of `package ` or `import ` and the exact forms `{`, `}`, `};` and `);`.
- Only the running brace depth strips the suffix beginning at `//`. For L47–L49, split on the first assignment matched by `_definition_and_use_counts`. Count identifier occurrences using `IDENTIFIER_RE`, excluding tokens whose lowercase form belongs to `KEYWORDS`. Increment and decrement operators alone do not split the row.

### Seven rules for L02

Use `low(x) = C((0.5 - x)/0.3)`, `high(x) = C((x - 0.5)/0.3)` and
`mid(x) = C(min((x - 0.2)/0.3, (0.8 - x)/0.3))`. The table follows
[`primary_fuzzy_risk`](../src/kfrank/evidence.py). L02 uses the weighted mean
of the seven consequents and a prior of weight 0.60 with value `b`.

| Rule | Activation a_j | Weight w_j | Consequent v_j |
| --- | --- | ---: | ---: |
| 1 | `min(high(b), high(p))` | 1.00 | 0.96 |
| 2 | `min(mid(b), high(L05))` | 0.70 | 0.78 |
| 3 | `min(mid(b), high(L06), L07)` | 0.65 | 0.74 |
| 4 | `min(low(b), low(p))` | 0.85 | 0.06 |
| 5 | `min(high(b), low(p))` | 0.55 | 0.38 |
| 6 | `min(mid(b), L08)` | 0.45 | 0.70 |
| 7 | `L09` | 1.15 | 0.02 |

## Line inputs

The order follows `STRUCTURAL_MODEL_FIELDS`. The two base-risk controls replace
L02 and L03 with L01 during utility fitting and inference. In the full model, L03
mixes scores before the later asymmetric reinforcement acts on rank percentiles.

### Risk, position and inspection budget

| ID | Input field | Inputs | Definition and conventions | Range |
| --- | --- | --- | --- | --- |
| L01 | `base-risk-normalized` | Initial line scores | b = minmax(initial line score) within the file. Use 0.5 for a near-constant vector. | [0,1] |
| L02 | `fuzzy-score` | L01, L04-L09 | q = (0.60 b + sum(w_j a_j v_j)) / (0.60 + sum(w_j a_j)). Use the seven rule activations, weights and consequents in DESCRIPTORS.md. The prior keeps the denominator positive. | [0,1] |
| L03 | `final-line-risk` | L01, L02 | m = 0.70 b + 0.30 q. Compute before rounding or rank reinforcement. | [0,1] |
| L04 | `file-risk-score` | Initial file probability | p, shared by all rows in the file. Read the first file row when constructing risk inputs. | [0,1] |
| L05 | `neighbor-risk-score` | L01, row order | Mean b among other rows within two positions. Use b itself for an isolated row. | [0,1] |
| L06 | `complexity-score` | Source text | 0.35 C(length/120) + 0.25 C(tokens/24) + 0.25 C(operators/7) + 0.15 C(openers/6). Count opening parentheses, square brackets and braces. Blank text gives 0. | [0,1] |
| L07 | `control-score` | Source text | 1 if CONTROL_RE in line_features matches. Case sensitive. Includes throws. | {0,1} |
| L08 | `suspicious-score` | Source text | C(count(SUSPICIOUS_RE)/3). Case insensitive. | [0,1] |
| L09 | `non-code-score` | Source text | 1 for blank text, comment prefixes, package or import directives, or a delimiter-only form. Use the exact forms listed in DESCRIPTORS.md. | {0,1} |
| L10 | `line-position-score` | Row order, n | i / max(n - 1, 1), with zero-based row position i. A singleton has position 0. | [0,1] |
| L11 | `file-loc-score` | n | C(n/500). Saturates at 500 rows. | [0,1] |
| L12 | `attention-rank-score` | L01, row order | 1 - (rank - 1) / max(n - 1, 1). Stable descending order of b, starting at rank 1. A singleton scores 1. | [0,1] |
| L13 | `top20loc-indicator` | L01, row order, n | 1 if rank <= ceil(0.20 n). Use the same stable order as L12. | {0,1} |

### Lexical and statement cues

| ID | Input field | Inputs | Definition and conventions | Range |
| --- | --- | --- | --- | --- |
| L14 | `lexical-bug-token-score` | Source text | C(count(BUG_TOKEN_RE)/2). Count non-overlapping matches in stripped text. Blank text gives 0. | [0,1] |
| L15 | `exception-error-score` | Source text | C(count(EXCEPTION_ERROR_RE)/2). Count non-overlapping matches in stripped text. Blank text gives 0. | [0,1] |
| L16 | `null-boundary-score` | Source text | C(count(NULL_BOUNDARY_RE)/3). Count non-overlapping matches in stripped text. Blank text gives 0. | [0,1] |
| L17 | `api-call-score` | Source text | C(count(API_CALL_RE)/4). Count non-overlapping matches in stripped text. Blank text gives 0. | [0,1] |
| L18 | `assignment-score` | Source text | C(count(ASSIGNMENT_RE)/3). Count non-overlapping matches in stripped text. Blank text gives 0. | [0,1] |
| L19 | `branch-condition-score` | Source text | C(count(BRANCH_RE)/2). Count non-overlapping matches in stripped text. Blank text gives 0. | [0,1] |
| L20 | `loop-score` | Source text | C(count(LOOP_RE)/2). Count non-overlapping matches in stripped text. Blank text gives 0. | [0,1] |
| L21 | `return-throw-score` | Source text | C(count(RETURN_THROW_RE)/2). Count non-overlapping matches in stripped text. Blank text gives 0. | [0,1] |
| L22 | `comment-blank-penalty` | Source text | 1 for a blank line or a comment prefix. Test the stripped prefix only. | {0,1} |
| L23 | `punctuation-density-score` | Source text | C(count(PUNCTUATION_RE) / max(tokens, 1)). Count tokens with TOKEN_RE. Blank text gives 0. | [0,1] |
| L24 | `identifier-density-score` | Source text | C(count(IDENTIFIER_RE) / max(tokens, 1)). Count tokens with TOKEN_RE. Blank text gives 0. | [0,1] |
| L25 | `numeric-literal-score` | Source text | C(count(NUMERIC_RE)/3). Blank text gives 0. | [0,1] |

### Local risk and rank

| ID | Input field | Inputs | Definition and conventions | Range |
| --- | --- | --- | --- | --- |
| L26 | `neighbor-max-risk` | L01, row order | Largest b among neighbors. Use b itself for an isolated row. | [0,1] |
| L27 | `neighbor-delta-risk` | L01, row order | C((b - mean of neighboring b + 1)/2). Recompute the mean from b. An isolated row scores 0.5. | [0,1] |
| L28 | `local-risk-peak-score` | L01, L26 | C(2 max(0, b - L26)). An isolated row scores 0. | [0,1] |
| L29 | `file-risk-rank-percentile` | L01, row order | Same stable rank percentile as L12. Retain both columns. | [0,1] |
| L30 | `same-file-high-risk-context` | L01, row order | Number of neighbors with b >= 0.80 divided by max(neighbor count, 1). An isolated row scores 0. | [0,1] |

### Structure and definition-use context

| ID | Input field | Inputs | Definition and conventions | Range |
| --- | --- | --- | --- | --- |
| L31 | `brace-depth-score` | Preceding source rows | C(max(0, net brace depth before this row)/8). Start at 0. Remove // suffixes before updating the running depth. | [0,1] |
| L32 | `paren-depth-score` | Source text | C(maximum parenthesis depth on this row/5). Start at 0 on each row. Floor depth at 0 after a closing parenthesis. | [0,1] |
| L33 | `block-entry-score` | Source text | C(number of opening braces/2). Count literal braces on the current row. | [0,1] |
| L34 | `block-exit-score` | Source text | C(number of closing braces/2). Count literal braces on the current row. | [0,1] |
| L35 | `method-declaration-score` | Source text | 1 if METHOD_DECL_RE matches. Use the structural pattern on stripped text. | {0,1} |
| L36 | `constructor-call-score` | Source text | C(count of new followed by whitespace and an identifier start/2). Use the inline pattern in structural_file_features. | [0,1] |
| L37 | `chained-call-score` | Source text | C(count of dot-prefixed method calls/3). Use the inline pattern in structural_file_features. | [0,1] |
| L38 | `array-index-score` | Source text | C(count of nonempty square-bracket expressions/3). Use the inline pattern in structural_file_features. | [0,1] |
| L39 | `comparison-chain-score` | Source text | C(count of comparison operators/3). Use the inline pattern in structural_file_features. | [0,1] |
| L40 | `boolean-chain-score` | Source text | C(count of Boolean operators/3). Use the inline pattern in structural_file_features. | [0,1] |
| L41 | `null-guard-structural-score` | Source text | 1 if NULL_GUARD_RE matches. Case insensitive. | {0,1} |
| L42 | `boundary-check-structural-score` | Source text | C(count(BOUNDARY_RE)/3). Use the structural pattern on stripped text. | [0,1] |
| L43 | `exception-path-structural-score` | Source text | C(count(EXCEPTION_RE)/2). Use the structural pattern on stripped text. | [0,1] |
| L44 | `resource-management-score` | Source text | C(count(RESOURCE_RE)/2). Use the structural pattern on stripped text. | [0,1] |
| L45 | `synchronization-score` | Source text | C(count(SYNC_RE)/2). Use the structural pattern on stripped text. | [0,1] |
| L46 | `mutation-structural-score` | Source text | C(count(ASSIGN_RE)/3). Use the structural pattern on stripped text. | [0,1] |
| L47 | `variable-definition-score` | Source text | D = 1 if a non-keyword identifier precedes the first assignment. Without an assignment D = 0. | {0,1} |
| L48 | `variable-use-score` | Source text | C(U/8), where U counts non-keyword identifier occurrences after the first assignment. Without an assignment count the entire line. | [0,1] |
| L49 | `def-use-balance-score` | Source text | (D + min(U, 8))/9. Use the raw counts defined for L47 and L48. | [0,1] |
| L50 | `previous-control-context-score` | Previous source row | 1 if structural CONTROL_RE matches the previous row. Missing row gives 0. This pattern excludes throws. | {0,1} |
| L51 | `next-control-context-score` | Next source row | 1 if structural CONTROL_RE matches the next row. Missing row gives 0. This pattern excludes throws. | {0,1} |
| L52 | `long-expression-score` | Source text | C(length/160). Use stripped character length. | [0,1] |
| L53 | `cast-score` | Source text | C(count(CAST_RE)/2). Use the structural pattern. | [0,1] |
| L54 | `ternary-score` | Source text | C(number of question marks/2). Count literal characters. | [0,1] |
| L55 | `annotation-score` | Source text | 1 if stripped text starts with @. Blank text gives 0. | {0,1} |

## File inputs

The order follows [`FEATURE_FIELDS`](../src/kfrank/fuzzy/schema.py).
For each file, sort `r` in descending order for the top-k summaries.
F06 and F07 count overlapping sets. F14 uses both fractions directly.

### Probability and file size

| ID | Input field | Inputs | Definition and conventions | Range |
| --- | --- | --- | --- | --- |
| F01 | `original-prediction-prob` | Initial file probability | p from the first row of the file. Use the initial prediction before refinement. | [0,1] |
| F02 | `loc` | File rows | n, the number of evaluated rows in the file. Keep the raw count. Exclude empty groups. | integer >= 1 |

### Risk distribution and code context

| ID | Input field | Inputs | Definition and conventions | Range |
| --- | --- | --- | --- | --- |
| F03 | `top1-line-risk` | L03 | Maximum r, where r = minmax(m) within the file. Use 0.5 for a near-constant vector. | [0,1] |
| F04 | `top5-line-risk-mean` | L03, F02 | Mean of the largest min(5, n) values of r. Use all rows when n < 5. | [0,1] |
| F05 | `top10-line-risk-mean` | L03, F02 | Mean of the largest min(10, n) values of r. Use all rows when n < 10. | [0,1] |
| F06 | `high-risk-line-ratio` | L03, F02 | Fraction of rows with r >= 0.80. Inclusive threshold. F07 includes the rows counted by F06. | [0,1] |
| F07 | `medium-risk-line-ratio` | L03, F02 | Fraction of rows with r >= 0.50. Inclusive threshold. F07 includes the rows counted by F06. | [0,1] |
| F08 | `risk-concentration` | L03, F02 | Sum of the largest min(5, n) values of r divided by sum(r). Return 0 if sum(r) <= 1e-12. | [0,1] |
| F09 | `control-risk-density` | L03, source text | sum(r times L07) / sum(r), recomputing L07 from text. Return 0 if sum(r) <= 1e-12. | [0,1] |
| F10 | `suspicious-risk-density` | L03, source text | sum(r times L08) / sum(r), recomputing L08 from text. Return 0 if sum(r) <= 1e-12. | [0,1] |
| F11 | `non-code-high-risk-ratio` | L03, source text | Mean of the L09 flags among rows with r >= 0.80. Recompute flags from text. Return 0 for an empty subset. | [0,1] |

### Derived file evidence

| ID | Input field | Inputs | Definition and conventions | Range |
| --- | --- | --- | --- | --- |
| F12 | `loc-score` | F02 | C(ln(1 + n) / ln(2001)). Saturates at 2,000 rows. | [0,1] |
| F13 | `uncertainty-score` | F01 | 1 - abs(2p - 1). Maximum at p = 0.5. | [0,1] |
| F14 | `risk-entropy` | F06, F07 | C(-sum(v log_3(v))) over F06, F07 and max(0, 1 - F06 - F07). Skip values <= 1e-12. The two threshold fractions overlap. | [0,1] |
| F15 | `top-risk-gap` | F03, F04 | C(F03 - F04).  | [0,1] |
| F16 | `top10-risk-coverage` | F02, F05 | C(F05 min(10, n) / n). The denominator is the full file length. | [0,1] |
| F17 | `file-uncertainty-band-ratio` | F13 | C(F13). Retain this second uncertainty coordinate. | [0,1] |
| F18 | `non-code-risk-conflict` | F03, F04, F11 | C(F11 max(F03, F04)). Compute the product even when it equals F11. | [0,1] |
| F19 | `control-suspicious-balance` | F09, F10 | C(1 - abs(F09 - F10)).  | [0,1] |
| F20 | `project-risk-shift-score` | F01, F04 | C(abs(p - F04)). Uses only the current file. | [0,1] |

## Membership expansion

For each outer fold, exclude the held-out project in both task roles before
sampling and fitting. Fit [quantile memberships](../src/kfrank/fuzzy/fuzzifier.py)
separately for line and file coordinates on their permitted training rows.
Enforce increasing knots over the 10th, 25th, 50th, 75th and 90th percentiles
with `monotonic5`. The middle three knots define the low, medium and high
memberships. Reuse those knots at inference. Each coordinate contributes three
consecutive values, yielding 165 line features and 60 file features.

Keep L12/L29, L18/L46 and F13/F17 in their recorded positions even where the
definitions coincide. F11 and F18 have different formulas and happened to agree
in the checked matrices. F20 uses no project-wide statistics.

## Verification

The checks below refer to the archived experimental inputs. The public CSV
files describe the schema and contain no project observations.

| Check | Coverage | Result |
| --- | --- | --- |
| Initial predictions against evidence inputs | 112 directed tasks, 18,860,240 line observations | File names and line numbers matched. Maximum absolute differences in file probabilities and initial line scores were both 0. |
| Matrix dimensions and finite values | 112 file matrices and 112 line matrices | All 224 passed. The matrices contain 181,464 file observations and 13,047,829 line observations from 51,513 selected file instances. |
| Reconstruction from archived rows before feature caching | ActiveMQ 5.0.0 → Camel 2.10.0 | Maximum absolute difference was 0 for both the 2,559 × 20 file matrix and the 100,015 × 55 line matrix. |

Counts include repeated observations across tasks. Reconstruction used the stored
risk fields. As a separate precision check, recomputing L02 from the rounded
inputs in this task gave a maximum absolute difference of approximately 2.16 × 10⁻¹⁰.
