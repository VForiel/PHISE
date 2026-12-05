"""Recovery of the output order of a SuperKN whose outputs are wired in an unknown order.

``rebind_outputs`` must find the permutation that restores the design order of the outputs (bright, then the
three pairs of conjugate darks), so that the kernels keep their sign and their order. Any order that keeps the
pairs adjacent is a valid wiring; it must be undone, for an ideal chip and for a chip with small errors.
"""

from __future__ import annotations

import astropy.units as u
import numpy as np
import pytest

from phise import SuperKN

Λ = 1.55 * u.um

WIRINGS = [
    [0, 2, 1, 3, 4, 5, 6],
    [0, 3, 4, 1, 2, 5, 6],
    [0, 6, 5, 4, 3, 2, 1],
    [0, 4, 3, 6, 5, 1, 2],
    [0, 5, 6, 2, 1, 4, 3],
]


@pytest.mark.parametrize("wiring", WIRINGS)
@pytest.mark.parametrize("error_rms", [0.0, 5.0])
def test_rebind_outputs_restores_the_design_order(wiring, error_rms):
    σ = np.random.default_rng(1).normal(0, error_rms, 14) * u.nm
    chip = SuperKN(φ=np.zeros(14) * u.nm, σ=σ, λ0=Λ, output_order=wiring)
    chip.rebind_outputs(Λ)
    np.testing.assert_array_equal(chip.output_order, np.arange(7))


def test_rebind_outputs_keeps_the_design_order():
    chip = SuperKN(φ=np.zeros(14) * u.nm, σ=np.zeros(14) * u.nm, λ0=Λ)
    chip.rebind_outputs(Λ)
    np.testing.assert_array_equal(chip.output_order, np.arange(7))
