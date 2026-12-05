"""LIFE scenario: four 2 m collectors in space, observing in the thermal infrared."""

from __future__ import annotations

import astropy.units as u

from ._common import kernel_nulling_context


def get(seed: int = 0, λ: u.Quantity = 4 * u.um):
    """LIFE with 4 collectors on a 100 m × 600 m rectangle, a SuperKN, 1 nm RMS of piston residual.

    Wavelength 4 µm (thesis, chapter 3; version 0.1 used 1.55 µm, still available with ``λ=1.55 * u.um``).
    Target: magnitude 0 star, companion of contrast 1e-6 at 4 mas. The array is in space: it turns around the line of
    sight, a full turn over the 24 h of hour-angle span.

    Args:
        seed: Seed of the static errors: crosstalk of the chip (ε = 0.03) and cophasing error (10 nm RMS).
        λ: Central wavelength.
    """
    import phise

    return kernel_nulling_context(
        name="LIFE",
        telescopes=phise.telescope.get_LIFE_telescopes(),
        latitude=None,  # space array
        λ=λ,
        Δλ=0.1 * u.um,
        Γ=1 * u.nm,
        Δh=24 * u.hourangle,
        companion_contrast=1e-6,
        seed=seed,
    )
