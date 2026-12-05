"""Piston processes, checked against their defining statistics."""

from __future__ import annotations

import astropy.units as u
import numpy as np
import pytest
from helpers import context

import phise
from phise import perturbations

RNG = np.random.default_rng(12)


def test_white_piston_has_the_requested_rms_and_no_memory():
    x = perturbations.WhitePiston(50 * u.nm).sample(200_000, 2, RNG)[:, 0]
    assert x.std() == pytest.approx(50e-9, rel=0.01)
    assert abs(np.corrcoef(x[:-1], x[1:])[0, 1]) < 0.01


def test_ar1_piston_has_an_exponential_autocorrelation():
    """AR(1): x_k+1 = a x_k + sqrt(1 - a²) σ ε with a = exp(-Δt/τ); stationary variance σ², lag-k correlation a^k."""
    process = perturbations.AR1Piston(rms=30 * u.nm, correlation_time=5 * u.ms, frame_period=1 * u.ms)
    x = process.sample(400_000, 1, RNG)[:, 0]
    a = np.exp(-1 / 5)
    assert x.std() == pytest.approx(30e-9, rel=0.02)
    for lag in (1, 3, 10):
        assert np.corrcoef(x[:-lag], x[lag:])[0, 1] == pytest.approx(a**lag, abs=0.01)


def test_psd_piston_has_the_variance_of_its_spectrum():
    """Spectral synthesis: the variance is the integral of the one-sided PSD between 1/T and the Nyquist frequency."""

    def psd(f):
        return 1e-18 / (1 + (f / 10.0) ** 2)  # m²/Hz, Lorentzian of corner 10 Hz

    n, dt = 2**16, 1e-3
    process = perturbations.PSDPiston(psd, frame_period=dt * u.s)
    x = process.sample(n, 50, RNG)
    f = np.fft.rfftfreq(n, dt)[1:]
    expected = np.sum(psd(f)) * (f[1] - f[0])
    assert x.var() == pytest.approx(expected, rel=0.03, abs=0)  # variances of order 1e-17 m²


def test_user_series_are_used_as_given():
    series = np.arange(12.0).reshape(3, 4) * 1e-9
    process = perturbations.SeriesPiston(series * u.m)
    np.testing.assert_array_equal(process.sample(3, 4, RNG), series)


def test_context_uses_its_piston_process():
    ideal = phise.Camera(e=1 * u.ms, ideal=True)
    series = np.random.default_rng(1).normal(0, 50e-9, (20, 4))
    ctx = context(camera=ideal, Γ=0 * u.nm)
    ctx.piston = perturbations.SeriesPiston(series * u.m)
    simulated = ctx.simulate(n_frames=20)["outputs"][0]
    expected = ctx.simulate(pistons=series * u.m)["outputs"][0]
    np.testing.assert_allclose(simulated, expected, rtol=1e-12)


def test_correlated_piston_gives_correlated_frames():
    ctx = context(camera=phise.Camera(e=1 * u.ms, ideal=True), Γ=100 * u.nm)
    ctx.piston = perturbations.AR1Piston(rms=100 * u.nm, correlation_time=50 * u.ms, frame_period=1 * u.ms)
    darks = ctx.simulate(n_frames=20000)["outputs"][0][:, 1:].sum(axis=1)
    assert np.corrcoef(darks[:-1], darks[1:])[0, 1] > 0.8
