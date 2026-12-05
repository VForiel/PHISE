"""Calibration of the phase shifters of any chip."""

from __future__ import annotations

import astropy.units as u
import numpy as np
import pytest

import phise
from phise import calibration, photonics
from phise.examples import contexts


def context_with(chip):
    ctx = contexts.get_SVLTI().replace(Γ=0 * u.nm)
    ctx.target.companions = []
    ctx.chip = chip
    ctx.camera = phise.Camera(e=1 * u.s, ideal=True)
    return ctx


def null_depth(ctx):
    rates = ctx.simulate(pistons=np.zeros((1, 4)) * u.nm)["outputs"][0, 0]
    return rates[1:].sum() / rates[0]


CHIPS = {
    "SuperKN preset": lambda σ: photonics.superkn(σ=σ),
    "SuperKN class": lambda σ: phise.SuperKN(φ=np.zeros(14) * u.nm, σ=σ, λ0=1.55 * u.um),
}


@pytest.mark.parametrize("name", CHIPS)
def test_coordinate_descent_restores_the_null(name):
    σ = np.random.default_rng(0).normal(0, 30, 14) * u.nm
    ctx = context_with(CHIPS[name](σ))
    before = null_depth(ctx)
    result = calibration.coordinate_descent(ctx, β=0.5)
    after = null_depth(ctx)
    assert before > 1e-4 and after < 1e-9
    assert result["metric"][-1] <= result["metric"][0]
    assert result["φ"].shape[1] == 14


def test_coordinate_descent_on_a_mmi_kernel_nuller_with_input_errors():
    """Four input shifters can only equalise the phases of the inputs: the conjugate darks vanish."""
    ctx = context_with(photonics.mmi_kernel_nuller(σ=np.array([0.0, 40.0, -25.0, 60.0]) * u.nm))
    calibration.coordinate_descent(ctx, β=0.5, metric=calibration.dark_sum)
    rates = ctx.simulate(pistons=np.zeros((1, 4)) * u.nm)["outputs"][0, 0]
    assert rates[1:].sum() / rates[0] < 1e-9
