"""Calibration of the phase shifters of any chip."""

from __future__ import annotations

import astropy.units as u
import numpy as np
import pytest

import phise
from phise import calibration, photonics
from phise.examples import contexts


def context_with(chip, ξ=None):
    ctx = contexts.get_SVLTI().replace(Γ=0 * u.nm)
    ctx.target.companions = []
    ctx.chip = chip
    ctx.interferometer.ξ = ξ
    ctx.camera = phise.Camera(e=1 * u.s, ideal=True)
    return ctx


def null_depth(ctx):
    rates = ctx.simulate(pistons=np.zeros((1, 4)) * u.nm)["outputs"][0, 0]
    return rates[1:].sum() / rates[0]


ERRORS = np.random.default_rng(0).normal(0, 30, 14) * u.nm

CONTEXTS = {
    # Static cophasing error of the system, compensated by the input shifters
    "SuperKN preset": lambda: context_with(photonics.superkn(), ξ=ERRORS[:4]),
    # Manufacturing errors on the 14 shifters of the class of version 0.1
    "SuperKN class": lambda: context_with(phise.SuperKN(φ=np.zeros(14) * u.nm, σ=ERRORS, λ0=1.55 * u.um)),
}


@pytest.mark.parametrize("name", CONTEXTS)
def test_coordinate_descent_restores_the_null(name):
    ctx = CONTEXTS[name]()
    before = null_depth(ctx)
    result = calibration.coordinate_descent(ctx, β=0.5)
    after = null_depth(ctx)
    assert before > 1e-4 and after < 1e-9
    assert result["metric"][-1] <= result["metric"][0]
    assert result["φ"].shape[1] == 14


def test_coordinate_descent_on_a_mmi_kernel_nuller_with_a_cophasing_error():
    """Four input shifters can only equalise the phases of the inputs: the conjugate darks vanish."""
    ctx = context_with(photonics.mmi_kernel_nuller(), ξ=np.array([0.0, 40.0, -25.0, 60.0]) * u.nm)
    calibration.coordinate_descent(ctx, β=0.5, metric=calibration.dark_sum)
    rates = ctx.simulate(pistons=np.zeros((1, 4)) * u.nm)["outputs"][0, 0]
    assert rates[1:].sum() / rates[0] < 1e-9


def test_obstruction_calibration_works_on_the_generic_superkn():
    """calibrate_obs masks inputs through the attenuation A of photonics.superkn, as with the class of 0.1."""
    ctx = context_with(photonics.superkn(), ξ=ERRORS[:4])
    np.testing.assert_array_equal(ctx.chip.input_attenuation, np.ones(4))
    before = null_depth(ctx)
    ctx.calibrate_obs(n=200)
    np.testing.assert_array_equal(ctx.chip.input_attenuation, np.ones(4))  # restored
    assert null_depth(ctx) < 1e-3 * before
