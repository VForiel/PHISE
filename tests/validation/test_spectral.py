"""Band-integrated photometry of the polychromatic mode.

For a flat spectral flux ``f`` and a lossless chip, the photons detected over all outputs during ``e`` are
``η e Σa / (h c) ∫ f λ dλ = η f e Σa (λ₂² - λ₁²) / (2 h c)``.

The chip must be lossless at every wavelength of the band: the ideal N4x4 combiner is achromatic and unitary,
whereas the chromatic model of SuperKN is not unitary away from λ0.
"""

from __future__ import annotations

import astropy.units as u
import numpy as np
import pytest
from astropy import constants as const
from helpers import context

import phise


def achromatic_chip(λ0):
    return phise.N4x4_T8_Ideal(φ=np.zeros(4) * u.nm, σ=np.zeros(4) * u.nm, λ0=λ0)


def test_polychromatic_photon_count_over_the_band():
    λ, Δλ = 1.55 * u.um, 0.2 * u.um
    ctx = context(chip=achromatic_chip(λ), λ=λ, Δλ=Δλ, monochromatic=False)
    area = sum(t.a for t in ctx.interferometer.telescopes)
    λ1, λ2 = λ - Δλ / 2, λ + Δλ / 2
    f = ctx.target.f
    expected = (ctx.interferometer.η * f * ctx.camera.e * area * (λ2**2 - λ1**2) / (2 * const.h * const.c)).decompose()
    np.testing.assert_allclose(np.sum(ctx.observe(spectral_samples=7)), expected.value, rtol=1e-9)


def test_monochromatic_mode_puts_all_band_photons_at_the_central_wavelength():
    λ, Δλ = 1.55 * u.um, 0.2 * u.um
    ctx = context(λ=λ, Δλ=Δλ, monochromatic=True)
    area = sum(t.a for t in ctx.interferometer.telescopes)
    expected = (ctx.interferometer.η * ctx.target.f * ctx.camera.e * area * Δλ * λ / (const.h * const.c)).decompose()
    np.testing.assert_allclose(np.sum(ctx.observe()), expected.value, rtol=1e-12)


def _noisy_camera():
    return phise.Camera(e=1 * u.s, qe=0.8, dc=50.0, ron=20.0, gain=2.0)


@pytest.mark.slow
def test_polychromatic_observation_is_read_once_per_frame():
    """Without light, each output carries the dark current and read-out noise of one exposure (Janesick 2007)."""
    camera = _noisy_camera()
    ctx = context(chip=achromatic_chip(1.55 * u.um), camera=camera, f=0 * u.W / u.m**2 / u.nm, monochromatic=False)
    values = np.array([ctx.observe(spectral_samples=5) for _ in range(2000)])
    expected_var = (camera.dc * camera.e.to_value(u.s) + camera.ron**2) / camera.gain**2 + 1 / 12
    np.testing.assert_allclose(values.var(axis=0), expected_var, rtol=0.15)


@pytest.mark.slow
def test_polychromatic_photon_noise_is_that_of_the_band_photon_count():
    """The variance of a bright output is ``(qe N + dc e + ron²) / g²`` with N the photons of the whole band."""
    camera = _noisy_camera()
    ideal = context(chip=achromatic_chip(1.55 * u.um), f=1e-17 * u.W / u.m**2 / u.nm, monochromatic=False)
    photons = ideal.observe(spectral_samples=5)
    ctx = context(chip=achromatic_chip(1.55 * u.um), camera=camera, f=1e-17 * u.W / u.m**2 / u.nm, monochromatic=False)
    values = np.array([ctx.observe(spectral_samples=5) for _ in range(2000)])
    expected_var = (camera.qe * photons + camera.dc + camera.ron**2) / camera.gain**2 + 1 / 12
    np.testing.assert_allclose(values.mean(axis=0), camera.qe * photons / camera.gain, rtol=0.02, atol=1.0)
    np.testing.assert_allclose(values.var(axis=0), expected_var, rtol=0.15)
