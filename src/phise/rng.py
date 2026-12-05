"""Random number generators.

PHISE never draws from the global NumPy state. Every stochastic object or function takes a ``seed`` or an ``rng``:
an integer or ``numpy.random.SeedSequence`` gives reproducible draws, ``None`` gives fresh entropy, and an existing
``numpy.random.Generator`` is used as is.
"""

from __future__ import annotations

import numpy as np


def generator(seed: int | np.random.SeedSequence | np.random.Generator | None = None) -> np.random.Generator:
    """Random number generator from a seed, or the generator itself if one is given."""
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)
