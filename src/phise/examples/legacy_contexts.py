"""Ready-made contexts of version 0.2, with the chips of version 0.1 and their manufacturing errors σ (deprecated).

The contexts of :mod:`phise.examples.contexts` now model the static errors of the system as crosstalk of the chip and
static cophasing error of the interferometer. The functions of this module rebuild the contexts of
version 0.2 exactly: same scene, chip of version 0.1 (``SuperKN``, ``N4x4_T8``) with errors σ drawn from the seed,
no cophasing error. They keep the analyses written for version 0.2 (PhD-Theory) running with the same results, and
disappear at the API freeze with the classes of version 0.1.
"""

from __future__ import annotations

import warnings
from typing import Any

import astropy.units as u
import numpy as np

from . import contexts

MANUFACTURING_ERROR_RMS_NM = 10.0
"""RMS of the manufacturing errors σ of version 0.2, in nm (thesis, chapter 2)."""


def _warn(name: str) -> None:
    warnings.warn(
        f"legacy_contexts.{name} rebuilds the context of PHISE 0.2 with the errors σ of the chips of version 0.1; "
        f"use phise.examples.contexts.{name} (crosstalk and cophasing error) for new analyses",
        DeprecationWarning,
        stacklevel=3,
    )


def manufacturing_errors(seed: int, n: int = 14) -> u.Quantity:
    """Manufacturing errors of version 0.2: ``|N(0, 10 nm)|`` on each shifter, drawn from ``seed``."""
    rng = np.random.default_rng(seed)
    return u.Quantity(np.abs(rng.normal(0, MANUFACTURING_ERROR_RMS_NM, n)), u.nm)


def _with_superkn(ctx, seed: int):
    """The context with the SuperKN of version 0.1 and the errors σ of version 0.2, without cophasing error."""
    import phise

    λ = ctx.interferometer.λ
    chip = phise.SuperKN(
        φ=np.zeros(14) * u.nm, σ=manufacturing_errors(seed), λ0=λ, name="First generation kernel nuller"
    )
    ctx.interferometer.chip = chip
    ctx.interferometer.ξ = None
    return ctx


def get_VLTI(seed: int = 0):
    """VLTI context of version 0.2 (see :func:`phise.examples.contexts.get_VLTI`)."""
    _warn("get_VLTI")
    return _with_superkn(contexts.get_VLTI(seed=seed), seed)


def get_SVLTI(seed: int = 0):
    """SVLTI context of version 0.2 (see :func:`phise.examples.contexts.get_SVLTI`)."""
    _warn("get_SVLTI")
    return _with_superkn(contexts.get_SVLTI(seed=seed), seed)


def get_LIFE(seed: int = 0, λ: u.Quantity = 4 * u.um):
    """LIFE context of version 0.2 (see :func:`phise.examples.contexts.get_LIFE`)."""
    _warn("get_LIFE")
    return _with_superkn(contexts.get_LIFE(seed=seed, λ=λ), seed)


def get_PHOB(seed: int = 0):
    """PHOBos context of version 0.2: N4x4-T8 of version 0.1 with errors σ uniform over one wavelength."""
    import phise

    _warn("get_PHOB")
    ctx = contexts.get_PHOB(seed=seed)
    λ = ctx.interferometer.λ
    φ: Any = np.zeros(4) * λ  # the annotations of the class of version 0.1 are too narrow
    σ: Any = np.random.default_rng(seed).random(4) * λ
    ctx.interferometer.chip = phise.N4x4_T8(φ=φ, σ=σ, λ0=λ, name="N4x4-T8")
    ctx.interferometer.ξ = None
    return ctx


__all__ = ["get_LIFE", "get_PHOB", "get_SVLTI", "get_VLTI", "manufacturing_errors"]
