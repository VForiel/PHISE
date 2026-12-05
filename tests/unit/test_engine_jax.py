"""JAX path of the engine: same noiseless rates as NumPy, exact gradients."""

from __future__ import annotations

import astropy.units as u
import numpy as np
import pytest

from phise import engine
from phise.examples import contexts


def chain():
    ctx = contexts.get_VLTI()
    rates, offsets = ctx._sources(ctx.interferometer.λ, ctx.interferometer.Δλ)
    positions = ctx.p.to_value(u.m)
    matrix = engine.chip_matrix(ctx.chip, ctx.interferometer.λ)
    return rates, positions, offsets, matrix, ctx.interferometer.λ.to_value(u.m)


def test_jax_rates_match_numpy():
    rates, positions, offsets, matrix, λ = chain()
    pistons = np.random.default_rng(0).normal(0, 1e-7, (50, 4))
    expected = engine.output_rates(engine.input_fields(rates, positions, offsets, pistons, λ), matrix)
    np.testing.assert_allclose(
        engine.jax_output_rates(rates, positions, offsets, pistons, λ, matrix), expected, rtol=1e-12
    )


def test_jax_gradient_matches_finite_differences():
    """Gradient of the total dark rate with respect to the pistons."""
    rates, positions, offsets, matrix, λ = chain()
    pistons = np.array([[0.0, 2e-8, -3e-8, 1e-8]])

    def dark(p):
        r = engine.output_rates(engine.input_fields(rates, positions, offsets, p, λ), matrix)
        return r[0, 1:].sum()

    gradient = engine.jax_gradient(lambda r: r[0, 1:].sum(), rates, positions, offsets, pistons, λ, matrix)
    step = 1e-12
    numerical = np.array(
        [(dark(pistons + step * np.eye(4)[k]) - dark(pistons - step * np.eye(4)[k])) / (2 * step) for k in range(4)]
    )
    np.testing.assert_allclose(gradient[0], numerical, rtol=1e-5)


@pytest.mark.gpu
def test_jax_runs_on_the_gpu():
    import jax

    assert jax.devices("gpu"), "no GPU visible to JAX"
    rates, positions, offsets, matrix, λ = chain()
    pistons = np.zeros((10, 4))
    expected = engine.output_rates(engine.input_fields(rates, positions, offsets, pistons, λ), matrix)
    result = engine.jax_output_rates(rates, positions, offsets, pistons, λ, matrix, device=jax.devices("gpu")[0])
    np.testing.assert_allclose(result, expected, rtol=1e-10)
