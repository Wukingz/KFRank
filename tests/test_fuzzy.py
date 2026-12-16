from __future__ import annotations

import numpy as np

from kfrank.fuzzy import QuantileFuzzifier


def test_source_quantile_fuzzification_shape() -> None:
    x = np.asarray(
        [
            [0.1, 0.9],
            [0.2, 0.7],
            [0.5, 0.5],
            [0.8, 0.3],
            [0.9, 0.1],
        ],
        dtype=float,
    )
    fuzzifier = QuantileFuzzifier(membership="quantile3", random_state=0)
    membership = fuzzifier.fit(x, ["uncertainty", "utility"]).transform(x)
    assert membership.shape == (5, 2, 3)
    assert np.all((membership >= 0.0) & (membership <= 1.0))


def test_line_normalization_uses_descriptor_tolerance():
    from kfrank.fuzzy.line_features import minmax_normalize

    assert minmax_normalize([0.8, 0.8 + 1e-10]) == [0.5, 0.5]
    assert minmax_normalize([0.8, 0.8 + 1e-7]) == [0.0, 1.0]
