"""VLTI scenario: the four Unit Telescopes in H band, with the cophasing residual of a ground-based array."""

from __future__ import annotations

import astropy.units as u

from ._common import kernel_nulling_context


def get(seed: int = 0):
    """VLTI with the 4 UTs, a SuperKN at 1.55 µm, 100 nm RMS of piston residual (thesis, chapter 3).

    Target: magnitude 0 star at declination -64.71°, companion of contrast 1e-2 at 4 mas. Observation of 8 h
    centred on the meridian, exposures of 5 min.

    Args:
        seed: Seed of the static errors: crosstalk of the chip (ε = 0.03) and cophasing error (10 nm RMS).
    """
    import phise

    return kernel_nulling_context(
        name="VLTI",
        telescopes=phise.telescope.get_VLTI_UTs(),
        latitude=-24.6275 * u.deg,  # Paranal
        λ=1.55 * u.um,
        Δλ=0.1 * u.um,
        Γ=100 * u.nm,
        Δh=8 * u.hourangle,
        companion_contrast=1e-2,
        seed=seed,
    )
