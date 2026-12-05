"""Batch engine: same results as the frame-by-frame path, for every chip."""

from __future__ import annotations

import astropy.units as u
import numpy as np
import pytest

import phise
from phise import engine
from phise.examples import contexts

CHIPS = {
    "SuperKN": lambda λ: phise.SuperKN(φ=np.linspace(0, 700, 14) * u.nm, σ=np.linspace(0, 30, 14) * u.nm, λ0=λ),
    "N4x4_T8": lambda λ: phise.N4x4_T8(φ=np.array([10.0, 200.0, 30.0, 400.0]) * u.nm, σ=np.zeros(4) * u.nm, λ0=λ),
}


@pytest.mark.parametrize("name", CHIPS)
def test_chip_matrix_reproduces_the_chip(name):
    λ = 1.55 * u.um
    chip = CHIPS[name](λ)
    M = engine.chip_matrix(chip, 1.6 * u.um)
    ψ = np.array([0.3 + 0.1j, -0.2j, 0.5, 0.1 - 0.4j])
    np.testing.assert_allclose(M @ ψ, chip.get_output_fields(ψ=ψ, λ=1.6 * u.um), atol=1e-14)


def ideal(ctx):
    ctx = ctx.copy()
    ctx.camera = phise.Camera(e=1 * u.s, ideal=True)
    return ctx


@pytest.mark.parametrize("monochromatic", [True, False])
def test_simulate_matches_observe_without_noise(monochromatic):
    ctx = ideal(contexts.get_VLTI()).replace(monochromatic=monochromatic)
    pistons = np.random.default_rng(1).normal(0, 100, (6, 4)) * u.nm
    batch = ctx.simulate(pistons=pistons, spectral_samples=5)["outputs"][0]
    frames = np.array([ctx.observe(upstream_pistons=p, spectral_samples=5) for p in pistons])
    np.testing.assert_allclose(batch, frames, rtol=1e-12)


def test_simulate_over_hour_angles():
    ctx = ideal(contexts.get_VLTI())
    h = np.array([-1.0, 0.0, 2.0]) * u.hourangle
    pistons = np.zeros((2, 4)) * u.nm
    result = ctx.simulate(hour_angles=h, pistons=pistons)
    assert result["outputs"].shape == (3, 2, 7)
    assert result.axes["outputs"] == ("hour_angle", "frame", "output")
    for i, hi in enumerate(h):
        np.testing.assert_allclose(
            result["outputs"][i, 0], ctx.replace(h=hi).observe(upstream_pistons=pistons[0]), rtol=1e-12
        )
    np.testing.assert_allclose(
        result["kernels"][..., 0], result["outputs"][..., 1] - result["outputs"][..., 2], rtol=1e-12
    )


def test_noisy_simulation_has_the_statistics_of_single_frames():
    ctx = contexts.get_VLTI().replace(seed=4)
    batch = ctx.simulate(n_frames=3000)["outputs"][0]
    frames = np.array([ctx.observe() for _ in range(3000)])
    for o in range(7):
        a, b = batch[:, o], frames[:, o]
        error = np.sqrt(a.var() / len(a) + b.var() / len(b))
        assert abs(a.mean() - b.mean()) < 5 * error
        assert abs(a.std() / b.std() - 1) < 0.1


def test_simulation_is_reproducible():
    a = contexts.get_VLTI().replace(seed=8).simulate(n_frames=50)["outputs"]
    b = contexts.get_VLTI().replace(seed=8).simulate(n_frames=50)["outputs"]
    np.testing.assert_array_equal(a, b)


def test_observation_serie_keeps_its_shape():
    ctx = contexts.get_VLTI().replace(seed=1, Δh=1 * u.hourangle)
    out = ctx.observation_serie(n=4)
    assert out.shape == (4, len(ctx.get_h_range()), 7)


def test_detection_vectors_have_the_statistics_of_single_frames():
    from phise.modules import roc, test_statistics

    ctx = contexts.get_SVLTI().replace(seed=5)
    t0, t1 = test_statistics.get_vectors(ctx, nmc=20, size=100, flatten=False, progress_callback=lambda _: None)
    assert t0.shape == t1.shape == (3, 20, 100)
    h0 = ctx.copy()
    h0.target.companions = []
    reference = np.array([h0.chip.process_outputs(h0.observe()) for _ in range(2000)])
    for k in range(3):
        a, b = t0[k].ravel(), reference[:, k]
        assert abs(a.mean() - b.mean()) < 5 * np.sqrt(a.var() / a.size + b.var() / b.size)
        assert abs(a.std() / b.std() - 1) < 0.1
    d0, d1 = roc.generate_data(ctx, nmc=10, size=50, progress_callback=lambda _: None)
    assert d0.shape == d1.shape == (10, 10, 50)


def test_results_do_not_depend_on_the_number_of_threads():
    a = contexts.get_VLTI().replace(seed=9).simulate(n_frames=20000, n_jobs=1)["outputs"]
    b = contexts.get_VLTI().replace(seed=9).simulate(n_frames=20000, n_jobs=4)["outputs"]
    np.testing.assert_array_equal(a, b)


def test_invalid_number_of_threads():
    with pytest.raises(ValueError, match="n_jobs"):
        contexts.get_VLTI().simulate(n_frames=10, n_jobs=0)


def test_rotation_during_the_exposure():
    """With k sub-exposures, the rates are the mean of the rates at the centres of k equal parts of the exposure."""
    ctx = ideal(contexts.get_VLTI())
    ctx.camera = phise.Camera(e=20 * u.min, ideal=True)
    ctx.Δh = 1 * u.hourangle
    pistons = np.zeros((1, 4)) * u.nm
    one = ctx.simulate(pistons=pistons)["outputs"][0, 0]
    np.testing.assert_allclose(ctx.simulate(pistons=pistons, subexposures=1)["outputs"][0, 0], one, rtol=1e-12)
    e = (20 * u.min).to(u.hour).value * u.hourangle
    centres = ctx.h + (np.arange(3) + 0.5) / 3 * e - e / 2
    expected = np.mean([ctx.replace(h=h).simulate(pistons=pistons)["outputs"][0, 0] for h in centres], axis=0)
    np.testing.assert_allclose(ctx.simulate(pistons=pistons, subexposures=3)["outputs"][0, 0], expected, rtol=1e-12)
