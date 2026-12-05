"""Spectral scene: stellar spectra and chromatic contrasts.

References: Planck's law through ``astropy.modeling.models.BlackBody``; photometric zero points of Cohen et al.
(1992) and Tokunaga & Vacca (2005) for the near-infrared bands.
"""

from __future__ import annotations

import astropy.units as u
import numpy as np
import pytest
from astropy import constants as const
from astropy.modeling.models import BlackBody
from helpers import context

import phise
from phise import spectra


def test_blackbody_star_flux():
    T, R, d = 5772 * u.K, 1 * u.R_sun, 10 * u.pc
    f = spectra.blackbody(T, R, d)
    for λ in (0.55, 1.55, 4.0) * u.um:
        expected = (np.pi * u.sr * BlackBody(T)(λ) * (R / d).decompose() ** 2).to(
            u.W / u.m**2 / u.nm, equivalencies=u.spectral_density(λ)
        )
        assert f(λ).to_value(u.W / u.m**2 / u.nm) == pytest.approx(expected.value, rel=1e-10)


def test_magnitude_zero_point():
    f = spectra.magnitude(0, "H")
    assert f(1.65 * u.um).to_value(u.W / u.m**2 / u.um) == pytest.approx(1.133e-9, rel=0.02)
    ratio = (spectra.magnitude(5, "H")(1.65 * u.um) / f(1.65 * u.um)).decompose().value
    assert ratio == pytest.approx(10**-2)


def test_context_uses_the_flux_at_its_wavelength():
    f = spectra.blackbody(10000 * u.K, 2 * u.R_sun, 8 * u.pc)
    ctx = context(f=f, λ=2.2 * u.um, Δλ=0.01 * u.um)
    flat = context(f=f(2.2 * u.um), λ=2.2 * u.um, Δλ=0.01 * u.um)
    np.testing.assert_allclose(ctx.pf.value, flat.pf.value, rtol=1e-12)


def test_band_integration_follows_the_spectrum():
    """Over a wide band, the detected photons are the integral of f(λ) λ / (h c) (achromatic lossless chip)."""
    f = spectra.blackbody(3500 * u.K, 0.5 * u.R_sun, 5 * u.pc)
    λ, Δλ = 2.2 * u.um, 0.4 * u.um
    chip = phise.N4x4_T8_Ideal(φ=np.zeros(4) * u.nm, σ=np.zeros(4) * u.nm, λ0=λ)
    ctx = context(chip=chip, f=f, λ=λ, Δλ=Δλ, monochromatic=False)
    grid = np.linspace(λ - Δλ / 2, λ + Δλ / 2, 2001)
    area = sum(t.a for t in ctx.interferometer.telescopes)
    integrand = (f(grid) * grid / (const.h * const.c)).to(1 / (u.m**2 * u.s * u.nm))
    expected = (ctx.interferometer.η * area * ctx.camera.e * np.trapezoid(integrand, grid)).decompose()
    np.testing.assert_allclose(ctx.observe(spectral_samples=101).sum(), expected.value, rtol=1e-4)


def test_chromatic_contrast():
    """A companion with contrast c(λ) contributes c(λ) times the stellar flux at each wavelength."""
    contrast = lambda λ: 1e-3 * (λ / (2 * u.um)).decompose().value ** 2  # noqa: E731
    companion = phise.Companion(c=contrast, ρ=0 * u.mas, θ=0 * u.deg)
    ctx = context(companions=[companion], λ=2 * u.um, monochromatic=True)
    star_only = context(λ=2 * u.um, monochromatic=True)
    ratio = ctx.observe().sum() / star_only.observe().sum()
    assert ratio == pytest.approx(1 + 1e-3)
