"""Photon rates collected by the telescopes.

Expected values are computed with astropy units and constants from the photon energy ``h c / λ``.
"""

from __future__ import annotations

import astropy.units as u
import numpy as np
from astropy import constants as const
from helpers import VLTI_UT_EAST_NORTH, context, telescopes


def test_photon_rate_of_a_flat_spectrum_in_a_band():
    f = 1.13e-12 * u.W / u.m**2 / u.nm  # Vega in H band (Cohen et al. 1992)
    λ, Δλ, η = 1.65 * u.um, 0.3 * u.um, 0.1
    diameters = np.array([8.2, 8.2, 1.8, 1.8]) * u.m
    tels = [telescopes(VLTI_UT_EAST_NORTH[i : i + 1], d)[0] for i, d in enumerate(diameters)]
    ctx = context(tels=tels, f=f, λ=λ, Δλ=Δλ, η=η)

    power = η * f * np.pi * (diameters / 2) ** 2 * Δλ
    expected = (power / (const.h * const.c / λ)).to(1 / u.s)
    np.testing.assert_allclose(ctx.pf.to_value(1 / u.s), expected.value, rtol=1e-12)


def test_photon_rate_scales_with_every_parameter():
    reference = context().pf.to_value(1 / u.s)
    np.testing.assert_allclose(context(η=0.04).pf.to_value(1 / u.s), 2 * reference, rtol=1e-12)
    np.testing.assert_allclose(context(Δλ=0.2 * u.um).pf.to_value(1 / u.s), 2 * reference, rtol=1e-12)
    np.testing.assert_allclose(context(f=3e-12 * u.W / u.m**2 / u.nm).pf.to_value(1 / u.s), 3 * reference, rtol=1e-12)
