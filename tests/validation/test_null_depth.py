"""Null depth of the ideal kernel nuller under piston, from a second-order expansion of the outputs."""

from __future__ import annotations

import astropy.units as u
import numpy as np
import pytest
from helpers import context

Λ = 1.55 * u.um


@pytest.mark.slow
def test_null_depth_under_random_piston():
    """Mean dark power for independent Gaussian pistons of phase RMS ``σφ`` on 4 equal inputs.

    With inputs ``a exp(iφ_k)``, the bright output carries ``|Σ a exp(iφ_k)|² / 4``. Expanding to second order,
    the total dark power is ``a² Σ (φ_k - φ̄)²``, whose expectation is ``3 a² σφ²`` for 4 independent pistons.
    The total input power is ``4 a²``, so ``E[Σ darks] / P = 3 σφ² / 4``.
    """
    Γ = 20 * u.nm
    σφ = 2 * np.pi * (Γ / Λ).decompose().value
    ctx = context(Γ=Γ)
    total = np.sum(ctx.pf.to_value(1 / u.s)) * ctx.camera.e.to_value(u.s)
    darks = np.array([np.sum(ctx.observe()[1:]) for _ in range(20000)]) / total
    expected = 3 * σφ**2 / 4
    assert abs(np.mean(darks) - expected) < 0.03 * expected


def test_dark_power_for_a_given_piston():
    """Second-order expansion of the dark power for a deterministic piston (see test above)."""
    Γ = np.array([0.0, 3.0, -2.0, 5.0]) * u.nm
    φ = 2 * np.pi * (Γ / Λ).decompose().value
    ctx = context()
    total = np.sum(ctx.pf.to_value(1 / u.s)) * ctx.camera.e.to_value(u.s)
    darks = np.sum(ctx.observe(upstream_pistons=Γ)[1:]) / total
    expected = np.sum((φ - np.mean(φ)) ** 2) / 4
    np.testing.assert_allclose(darks, expected, rtol=1e-3)
