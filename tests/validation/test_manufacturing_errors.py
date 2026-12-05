"""Manufacturing errors of the chips.

A static manufacturing error ``σ_k`` on a phase shifter is an optical path difference added to its set point
``φ_k``: the chip with errors ``σ`` and set points ``φ`` must behave exactly as the error-free chip with set points
``φ + σ``. This holds for every shifter, whatever its layer.
"""

from __future__ import annotations

import astropy.units as u
import numpy as np
import pytest
from helpers import superkn

Λ = 1.55 * u.um


@pytest.mark.parametrize("k", range(14))
def test_error_on_each_superkn_shifter_equals_an_offset_of_its_set_point(k):
    rng = np.random.default_rng(k)
    ψ = rng.normal(size=4) + 1j * rng.normal(size=4)
    φ = rng.uniform(0, 1550, 14) * u.nm
    error = np.zeros(14) * u.nm
    error[k] = 123.0 * u.nm
    with_error = superkn(φ=φ, σ=error).get_output_fields(ψ=ψ, λ=Λ)
    shifted = superkn(φ=φ + error, σ=np.zeros(14) * u.nm).get_output_fields(ψ=ψ, λ=Λ)
    np.testing.assert_allclose(with_error, shifted, atol=1e-12)
