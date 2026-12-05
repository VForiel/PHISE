"""Reproducible random numbers: explicit seeds and generators, no global state."""

from __future__ import annotations

import astropy.units as u
import numpy as np

import phise
from phise.examples import contexts


def series(ctx, n=50):
    return np.array([ctx.observe() for _ in range(n)])


def test_same_seed_same_observations():
    a = contexts.get_VLTI().replace(seed=42)
    b = contexts.get_VLTI().replace(seed=42)
    np.testing.assert_array_equal(series(a), series(b))


def test_different_seeds_different_observations():
    a = contexts.get_VLTI().replace(seed=1)
    b = contexts.get_VLTI().replace(seed=2)
    assert not np.array_equal(series(a), series(b))


def test_global_numpy_state_has_no_effect():
    np.random.seed(0)
    a = series(contexts.get_VLTI().replace(seed=7))
    np.random.seed(123)
    b = series(contexts.get_VLTI().replace(seed=7))
    np.testing.assert_array_equal(a, b)


def test_explicit_generator_overrides_the_context_one():
    ctx = contexts.get_VLTI()
    a = [ctx.observe(rng=np.random.default_rng(3)) for _ in range(3)]
    np.testing.assert_array_equal(a[0], a[1])


def test_camera_with_a_seed_is_reproducible():
    ψ = np.array([np.sqrt(1e4) + 0j])
    a = phise.Camera(e=1 * u.s, seed=5)
    b = phise.Camera(e=1 * u.s, seed=5)
    np.testing.assert_array_equal([a.get_flux(ψ) for _ in range(20)], [b.get_flux(ψ) for _ in range(20)])


def test_piston_draws_do_not_depend_on_the_detector():
    """Independent streams: changing the camera noise does not change the piston of the next frames."""
    ideal = contexts.get_SVLTI().replace(seed=11)
    ideal.camera = phise.Camera(e=1 * u.s, ideal=True)
    noisy = contexts.get_SVLTI().replace(seed=11)
    noisy.camera = phise.Camera(e=1 * u.s, ron=1.0, dc=1.0)
    noisy.camera.ideal = True  # same detector model, but its darks consumed random numbers
    np.testing.assert_array_equal(series(ideal, 5), series(noisy, 5))


def test_master_dark_is_acquired_when_first_needed():
    """Changing settings costs nothing: the master dark is acquired at the first reading, with the final settings."""
    ψ = np.array([np.sqrt(1e4) + 0j])
    direct = phise.Camera(e=2 * u.s, ron=5.0, dc=20.0, seed=3)
    tuned = phise.Camera(e=1 * u.s, seed=3)
    tuned.ron, tuned.dc, tuned.e = 5.0, 20.0, 2 * u.s
    np.testing.assert_array_equal([direct.get_flux(ψ) for _ in range(5)], [tuned.get_flux(ψ) for _ in range(5)])
