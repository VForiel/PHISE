"""Shared builder of the ready-made kernel-nulling contexts."""

from __future__ import annotations

import astropy.units as u
import numpy as np

COPHASING_ERROR_RMS = 10 * u.nm
"""RMS of the static cophasing error of the system (value of the manufacturing errors of the thesis, chapter 2)."""

CROSSTALK_LEVEL = 0.03
"""Crosstalk level ε of the chips, close to the N4x4-T8 measured on the PHOBos bench (off-diagonal RMS 0.028)."""

VEGA_H_BAND = 1e-12 * u.W / u.m**2 / u.nm
"""Spectral flux of a magnitude 0 star in H band, about that of Vega (Cohen et al. 1992)."""


def static_errors(seed: int) -> tuple[np.random.SeedSequence, np.random.SeedSequence]:
    """Independent seeds of the crosstalk of the chip and of the cophasing error, both derived from ``seed``."""
    crosstalk, cophasing = np.random.SeedSequence(seed).spawn(2)
    return crosstalk, cophasing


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
    from phise import photonics
    from phise.perturbations import draw_cophasing_error

    crosstalk_seed, cophasing_seed = static_errors(seed)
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
            chip=photonics.superkn(
                λ0=λ,
                ε=CROSSTALK_LEVEL,
                seed=crosstalk_seed,
                name="First generation kernel nuller",
            ),
            ξ=draw_cophasing_error(COPHASING_ERROR_RMS, len(telescopes), cophasing_seed),
            camera=phise.Camera(e=5 * u.min, name="Default camera"),
        ),
        target=phise.Target(
            f=VEGA_H_BAND,
            δ=-64.71 * u.deg,
            name="Magnitude 0 star",
            companions=[phise.Companion(c=companion_contrast, ρ=4 * u.mas, θ=0 * u.deg, name="Companion")],
        ),
    )
