"""Stable within-file ranks; input order resolves ties."""
import numpy as np

def rank_percentile(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(-values, kind="stable")
    ranked = np.empty(len(values), dtype=np.float64)
    ranked[order] = 1.0 - np.arange(len(values)) / max(len(values) - 1, 1)
    return ranked

def ordinal_ranks(values):
    order = np.argsort(-np.asarray(values), kind="stable")
    ranks = np.empty(len(order), dtype=np.int64)
    ranks[order] = np.arange(1, len(order) + 1)
    return ranks
