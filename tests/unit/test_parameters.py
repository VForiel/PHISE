"""Validation of the parameters: quantities kept as given, clear errors, NumPy numbers accepted."""

from __future__ import annotations

import astropy.units as u
import numpy as np
import pytest

import phise
from phise.examples import contexts


def test_quantities_come_back_exactly_as_given():
    ctx = contexts.get_VLTI().replace(Γ=10 * u.nm, h=1.3 * u.hourangle)
    assert ctx.Γ == 10 * u.nm and ctx.Γ.unit == u.nm
    assert ctx.h == 1.3 * u.hourangle
    ctx.interferometer.λ = 1.55 * u.um
    assert ctx.interferometer.λ == 1.55 * u.um
    ctx.target.δ = -64.71 * u.deg
    assert ctx.target.δ == -64.71 * u.deg
    companion = phise.Companion(c=1e-3, ρ=4 * u.mas, θ=30 * u.deg)
    assert companion.ρ == 4 * u.mas and companion.θ == 30 * u.deg
    assert phise.Camera(e=3 * u.ms).e == 3 * u.ms


def test_wrong_unit_names_the_parameter_and_the_expected_unit():
    with pytest.raises(ValueError, match=r"λ.*length"):
        contexts.get_VLTI().interferometer.λ = 3 * u.s
    with pytest.raises(TypeError, match=r"Γ.*Quantity"):
        contexts.get_VLTI().replace(Γ=10.0)


@pytest.mark.parametrize(
    ("setter", "value"),
    [
        (lambda ctx, v: setattr(ctx.interferometer, "λ", v), -1 * u.um),
        (lambda ctx, v: setattr(ctx.interferometer, "Δλ", v), 0 * u.um),
        (lambda ctx, v: setattr(ctx.interferometer.telescopes[0], "a", v), -1 * u.m**2),
        (lambda ctx, v: setattr(ctx.camera, "e", v), 0 * u.s),
        (lambda ctx, v: setattr(ctx, "Γ", v), -1 * u.nm),
        (lambda ctx, v: setattr(ctx.target.companions[0], "ρ", v), -1 * u.mas),
    ],
)
def test_out_of_range_values_are_rejected(setter, value):
    with pytest.raises(ValueError, match="must be"):
        setter(contexts.get_VLTI(), value)


def test_numpy_numbers_are_accepted_for_dimensionless_parameters():
    companion = phise.Companion(c=np.float32(1e-3), ρ=4 * u.mas, θ=0 * u.deg)
    assert companion.c == pytest.approx(1e-3)
    ctx = contexts.get_VLTI()
    ctx.interferometer.η = np.float64(0.5)
    assert ctx.interferometer.η == 0.5


def test_given_arrays_are_not_shared():
    r = np.array([1.0, 2.0]) * u.m
    t = phise.Telescope(a=1 * u.m**2, r=r)
    r[0] = 100 * u.m
    assert t.r[0] == 1 * u.m
