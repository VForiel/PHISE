"""Shared builder of the ready-made kernel-nulling contexts."""

from __future__ import annotations

import astropy.units as u
import numpy as np

MANUFACTURING_ERROR_RMS_NM = 10.0
"""Typical RMS of the static phase errors of the photonic chips, in nm (thesis, chapter 2)."""

VEGA_H_BAND = 1e-12 * u.W / u.m**2 / u.nm
"""Spectral flux of a magnitude 0 star in H band, about that of Vega (Cohen et al. 1992)."""


def manufacturing_errors(seed: int, n: int = 14) -> u.Quantity:
    """Static OPD errors of the chip shifters, drawn reproducibly from ``seed``."""
    rng = np.random.default_rng(seed)
    return u.Quantity(np.abs(rng.normal(0, MANUFACTURING_ERROR_RMS_NM, n)), u.nm)


def kernel_nulling_context(
    *,
    name: str,
    telescopes: list,
    latitude: u.Quantity | None,
    λ: u.Quantity,
    Δλ: u.Quantity,
    Γ: u.Quantity,
    Δh: u.Quantity,
    companion_contrast: float,
    seed: int,
):
    """Context with a SuperKN kernel nuller, a magnitude 0 star and one companion at 4 mas."""
    import phise

    return phise.Context(
        name=name,
        h=0 * u.hourangle,
        Δh=Δh,
        Γ=Γ,
        monochromatic=True,
        interferometer=phise.Interferometer(
            name=name,
            l=latitude,
            λ=λ,
            Δλ=Δλ,
            fov=10 * u.mas,
            η=0.02,
            telescopes=telescopes,
            chip=phise.SuperKN(
                φ=np.zeros(14) * u.nm,
                σ=manufacturing_errors(seed),
                λ0=λ,
                name="First generation kernel nuller",
            ),
            camera=phise.Camera(e=5 * u.min, name="Default camera"),
        ),
        target=phise.Target(
            f=VEGA_H_BAND,
            δ=-64.71 * u.deg,
            name="Magnitude 0 star",
            companions=[phise.Companion(c=companion_contrast, ρ=4 * u.mas, θ=0 * u.deg, name="Companion")],
        ),
    )
