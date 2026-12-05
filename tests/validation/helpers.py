"""Small builders shared by the validation tests.

They only assemble PHISE objects; expected values are always computed in the tests from independent formulas.
"""

from __future__ import annotations

import astropy.units as u
import numpy as np

import phise

VLTI_UT_EAST_NORTH = np.array([[0.0, 0.0], [24.812, 50.837], [54.840, 86.518], [113.231, 64.334]])
"""Positions of UT2-UT4 relative to UT1, east and north components in metres (ESO VLTI station table)."""


def telescopes(positions: np.ndarray, diameter: u.Quantity = 8.2 * u.m) -> list[phise.Telescope]:
    area = np.pi * (diameter / 2) ** 2
    return [phise.Telescope(a=area, r=p * u.m, name=f"T{i + 1}") for i, p in enumerate(positions)]


def superkn(σ=None, φ=None, λ0=1.55 * u.um) -> phise.SuperKN:
    return phise.SuperKN(
        φ=np.zeros(14) * u.nm if φ is None else φ,
        σ=np.zeros(14) * u.nm if σ is None else σ,
        λ0=λ0,
    )


def context(
    *,
    chip=None,
    tels=None,
    camera=None,
    companions=(),
    f=1e-12 * u.W / u.m**2 / u.nm,
    h=0 * u.hourangle,
    δ=-64.71 * u.deg,
    l=-24.6275 * u.deg,
    λ=1.55 * u.um,
    Δλ=0.1 * u.um,
    η=0.02,
    Γ=0 * u.nm,
    monochromatic=True,
) -> phise.Context:
    camera = phise.Camera(e=1 * u.s, ideal=True) if camera is None else camera
    return phise.Context(
        interferometer=phise.Interferometer(
            l=l,
            λ=λ,
            Δλ=Δλ,
            fov=10 * u.mas,
            η=η,
            telescopes=telescopes(VLTI_UT_EAST_NORTH) if tels is None else tels,
            chip=superkn(λ0=λ) if chip is None else chip,
            camera=camera,
        ),
        target=phise.Target(f=f, δ=δ, companions=list(companions)),
        h=h,
        Δh=camera.e.to(u.hour).value * u.hourangle,
        Γ=Γ,
        monochromatic=monochromatic,
    )
