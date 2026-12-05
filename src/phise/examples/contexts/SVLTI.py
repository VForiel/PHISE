"""SVLTI scenario: the VLTI moved out of the atmosphere, with the cophasing stability of a space mission.

It isolates the effect of the atmosphere (VLTI versus SVLTI) from that of the array and the wavelength (SVLTI
versus LIFE).
"""

from __future__ import annotations

import astropy.units as u

from ._common import kernel_nulling_context


def get(seed: int = 0):
    """VLTI preset with 1 nm RMS of piston residual instead of 100 nm (thesis, chapter 3).

    Args:
        seed: Seed of the static errors: crosstalk of the chip (ε = 0.03) and cophasing error (10 nm RMS).
    """
    import phise

    return kernel_nulling_context(
        name="SVLTI",
        telescopes=phise.telescope.get_VLTI_UTs(),
        latitude=-24.6275 * u.deg,
        λ=1.55 * u.um,
        Δλ=0.1 * u.um,
        Γ=1 * u.nm,
        Δh=8 * u.hourangle,
        companion_contrast=1e-2,
        seed=seed,
    )
