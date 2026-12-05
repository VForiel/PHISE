"""Physical properties of the ideal 4-input kernel nuller (SuperKN, no manufacturing error, design wavelength).

References: Martinache & Ireland (2018), A&A 619, A87, for the kernel-nuller principle; the expansions below are
derived in the docstrings of each test.
"""

from __future__ import annotations

import astropy.units as u
import numpy as np
import pytest
from helpers import context, superkn
from hypothesis import given, settings
from hypothesis import strategies as st

Λ = 1.55 * u.um


def outputs(ψ: np.ndarray) -> np.ndarray:
    return np.abs(superkn().get_output_fields(ψ=np.asarray(ψ, dtype=complex), λ=Λ)) ** 2


complex_inputs = st.lists(
    st.tuples(st.floats(-3, 3), st.floats(-3, 3)).map(lambda c: complex(*c)), min_size=4, max_size=4
)


@given(complex_inputs)
@settings(max_examples=200, deadline=None)
def test_ideal_chip_conserves_energy(ψ):
    """Lossless combiners and splitters: the 7 output intensities add up to the input power."""
    np.testing.assert_allclose(np.sum(outputs(ψ)), np.sum(np.abs(ψ) ** 2), rtol=1e-10, atol=1e-12)


def test_on_axis_star_goes_entirely_to_the_bright_output():
    out = outputs(np.full(4, 0.5 + 0j))
    np.testing.assert_allclose(out[0], 1.0, rtol=1e-12)
    np.testing.assert_allclose(out[1:], 0.0, atol=1e-15)


@given(st.lists(st.floats(-0.05, 0.05), min_size=4, max_size=4))
@settings(max_examples=200, deadline=None)
def test_kernels_are_insensitive_to_first_order_piston(phases):
    """Darks are second order in the phase errors, and their kernel differences are third order."""
    φ = np.asarray(phases)
    out = outputs(0.5 * np.exp(1j * φ))
    kernels = superkn().process_outputs(out)
    scale = np.max(np.abs(φ - np.mean(φ))) + 1e-12
    rounding = 1e-14  # double-precision rounding of outputs of order 1
    assert np.all(np.abs(out[1:]) <= 2 * scale**2 + rounding)
    assert np.all(np.abs(kernels) <= 2 * scale**3 + rounding)


def test_kernel_maps_are_antisymmetric_and_darks_pairwise_symmetric():
    """A source at -s has conjugate input phases; conjugate darks swap within each pair (Martinache & Ireland 2018)."""
    ctx = context(h=0.7 * u.hourangle)
    raw, kernels = ctx.get_transmission_maps(N=31)
    flipped = kernels[:, ::-1, ::-1]
    np.testing.assert_allclose(kernels, -flipped, atol=1e-12)
    for a, b in ((1, 2), (3, 4), (5, 6)):
        np.testing.assert_allclose(raw[a], raw[b][::-1, ::-1], atol=1e-12)


@pytest.mark.slow
def test_kernels_have_zero_mean_without_companion():
    """Under H0 the kernel distributions are centred on zero even with strong piston (Martinache & Ireland 2018)."""
    ctx = context(Γ=100 * u.nm)
    ctx.seed = 0
    out = np.array([ctx.observe() for _ in range(20000)])
    kernels = np.array([ctx.chip.process_outputs(o) for o in out])
    darks = out[:, 1:].mean()
    standard_error = kernels.std(axis=0) / np.sqrt(len(kernels))
    # Zero mean within 5 standard errors, with a standard error small enough to see a bias of a few % of the darks.
    assert np.all(np.abs(kernels.mean(axis=0)) < 5 * standard_error)
    assert np.all(standard_error < 1e-2 * darks)
