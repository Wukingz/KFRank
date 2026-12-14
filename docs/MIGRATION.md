# Migration from historical v1.0.0

The revised manuscript uses evidence anchors directly. The current package
removes the old controller, A/B/C action package, interval/trust routing,
fallback and experimental optimizer modules from its active distribution.
The original implementation remains available under tag v1.0.0.

Breaking API change: `KFRankController` and `run_kfrank_from_files` have been
replaced by `KFRank.fit` and `KFRank.predict`. The CLI now uses `fit` and
`predict` subcommands on feature arrays, not metric CSVs or route flags.
Old controller CSVs and old joblib objects are not current API inputs.

Supporting quantile membership and structural line-estimator code is retained.
`v54_line_anchor.py` keeps its historical filename to aid correspondence with
the experiment source; the class implements the final fixed 0.30 rank union.
The current config records the final settings only. Tests now exercise target
exclusion, annotation-free inference and preservation of ranking semantics.

The current package is a development version.
