"""Spectra of the target and of its companions.

A spectrum is a function of the wavelength returning a spectral flux density (``Target.f``) or a contrast
(``Companion.c``). A plain quantity or number stands for a flat spectrum.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import astropy.units as u
import numpy as np
from astropy import constants

const: Any = constants  # the typing of astropy.constants is incomplete

SpectralFlux = Callable[[u.Quantity], u.Quantity]

_FLUX = u.W / u.m**2 / u.um
ZERO_POINTS: dict[str, tuple[u.Quantity, u.Quantity]] = {
    "J": (u.Quantity(1.235, u.um), u.Quantity(3.129e-9, _FLUX)),
    "H": (u.Quantity(1.662, u.um), u.Quantity(1.133e-9, _FLUX)),
    "K": (u.Quantity(2.159, u.um), u.Quantity(4.283e-10, _FLUX)),
    "L'": (u.Quantity(3.80, u.um), u.Quantity(5.31e-11, _FLUX)),
}
"""Central wavelength and spectral flux of a magnitude 0 star: J, H, K of 2MASS (Cohen et al. 2003, AJ 126, 1090),
L' of MKO (Tokunaga & Vacca 2005, PASP 117, 421)."""


class BlackBody:
    """Spectral flux density of a spherical black body of given temperature, radius and distance.

    ``f(λ) = π B_λ(T) (R / d)²`` with Planck's law ``B_λ(T) = 2 h c² / λ⁵ / (exp(h c / (λ k T)) - 1)``.
    """

    def __init__(self, temperature: u.Quantity, radius: u.Quantity, distance: u.Quantity):
        self.temperature, self.radius, self.distance = temperature, radius, distance

    def __call__(self, λ: u.Quantity) -> u.Quantity:
        exponent = (const.h * const.c / (λ * const.k_B * self.temperature)).decompose().value
        radiance = 2 * const.h * const.c**2 / λ**5 / np.expm1(exponent)
        return (np.pi * radiance * (self.radius / self.distance).decompose() ** 2).to(u.W / u.m**2 / u.nm)

    def to_dict(self) -> dict:
        return {
            "spectrum": "black body",
            "temperature": self.temperature,
            "radius": self.radius,
            "distance": self.distance,
        }


class Magnitude:
    """Flat spectral flux density of a star of the given magnitude in a photometric band (see ``ZERO_POINTS``)."""

    def __init__(self, value: float, band: str):
        if band not in ZERO_POINTS:
            raise ValueError(f"unknown band {band!r}; known bands: {', '.join(ZERO_POINTS)}")
        self.value, self.band = value, band

    def __call__(self, λ: u.Quantity) -> u.Quantity:
        zero_point: Any = ZERO_POINTS[self.band][1].to_value(u.W / u.m**2 / u.nm)
        return u.Quantity(np.full(np.shape(λ), zero_point * 10 ** (-0.4 * self.value)), u.W / u.m**2 / u.nm)

    def to_dict(self) -> dict:
        return {"spectrum": "magnitude", "value": self.value, "band": self.band}


def blackbody(temperature: u.Quantity, radius: u.Quantity, distance: u.Quantity) -> BlackBody:
    """Black-body spectrum (see :class:`BlackBody`)."""
    return BlackBody(temperature, radius, distance)


def magnitude(value: float, band: str) -> Magnitude:
    """Flat spectrum of a star of the given magnitude in a photometric band (see :class:`Magnitude`)."""
    return Magnitude(value, band)


def from_dict(data: dict):
    """Spectrum described by the ``to_dict`` of :class:`BlackBody` or :class:`Magnitude`."""
    kind = data["spectrum"]
    if kind == "black body":
        return BlackBody(data["temperature"], data["radius"], data["distance"])
    if kind == "magnitude":
        return Magnitude(data["value"], data["band"])
    raise ValueError(f"unknown spectrum {kind!r}")
