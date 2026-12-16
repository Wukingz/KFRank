# Migrating from v1.0.0

Use the **main** branch for the evidence-anchor method in the revised
manuscript. The [v1.0.0 tag](https://github.com/Wukingz/KFRank/tree/v1.0.0)
preserves the previous controller API.

## Updating an existing workflow

1. Prepare the [training and prediction arrays](REPRODUCIBILITY.md) in
   [descriptor order](DESCRIPTORS.md). Earlier controller reports contain
   aggregate metrics, while the evidence models use file and line records.
2. Replace `KFRankController` and `run_kfrank_from_files` with
   `KFRank.fit` and `KFRank.predict`. Fit a fresh model for each outer target
   and save it separately from earlier controller objects.
3. For the command line, use the [fit and predict examples](../README.md#install-and-test).
   Choose `--gate initial` for controlled ranking and `--gate refined` for
   end-to-end inspection.

The [configuration](../configs/kfrank_default.json) lists the settings used
by the evidence models. The [architecture guide](ARCHITECTURE.md) explains
the two file outputs and the 0.30 reinforcement coefficient.
