# Current architecture

Method ID: `KFRank-evidence-anchor-v1`.

The shared code representation combines semantic embeddings, sequential
context and supplied graph context. File and line predictions supply evidence
to the remaining stages. See the [training configuration](TRAINING_CONFIGURATION.md)
for checkpoint selection and the joint objective.

`primary_fuzzy_risk` implements the seven fixed rules and returns both primary
risk and rule activations. Input order is normalized base risk, file risk,
neighborhood risk, lexical complexity, control cue, suspicious cue, non-code
cue. Each input lies in [0,1]. Normalization and descriptor construction must
not use target labels. To recover the signed effects in Equation (10), pass
the normalized base scores and returned activations to
`kfrank.rule_contributions(base, firing)`. Summing the seven effects along
the last axis and adding the base scores recovers primary fuzzy risk.

The file risk anchor uses quantile3 memberships, balanced logistic regression
with C=0.03, seed 2001 and blend 0.30. The class anchor uses C=0.10, seed 2002,
blend 0.50 and threshold 0.50. Both fit 20 descriptors expanded to 60 values.

The line model fits 55 descriptors expanded to 165 values. Histogram gradient
boosting uses learning rate 0.06, up to 100 iterations, 31 leaves, minimum
leaf size 25, L2=0.30, validation fraction 0.10, and patience 10. Class-balanced
weights multiply missed positives by 10, positives inside the initial top-20%
region by 2, and negatives inside that region by 4.

Let R be a stable descending within-file rank percentile. The final score is
`0.70*R(fuzzy risk) + 0.30*max(R(fuzzy risk), R(utility))`.
The operation order is retained to reproduce floating-point tie behavior.
The model adds a nonnegative increment to each risk percentile, then ranks
all lines by their updated scores. Original row order resolves ties.

Controlled ranking uses the initial probability gate. The refined gate uses
the classification anchor for end-to-end inspection. Both use an inclusive
threshold of 0.5 and the same within-file ranking procedure. Every eligible
file receives a line ordering before evaluation reads annotations. Separate
file outputs remain available for all files.

Source-fitted memberships describe the strength of each cue relative to
training observations. The fixed rules quantify signed effects on primary
risk. The increment and competing scores explain the final inspection order.
