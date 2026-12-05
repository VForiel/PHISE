"""Interferometer: site, band, field of view, throughput, telescopes, chip and camera."""

from copy import deepcopy as copy

import numpy as np
from astropy import units as u

from ..aliases import ascii_aliases
from ..units import number, quantity
from .camera import Camera
from .chip import Chip
from .telescope import Telescope


@ascii_aliases(latitude="l", wavelength="λ", bandwidth="Δλ", field_of_view="fov", throughput="η", cophasing_error="ξ")
class Interferometer:
    """Interferometer representation.

    Provides global instrument state and utility properties to keep the
    observing context in sync (e.g., recompute projected telescope positions
    or update photon flux when certain parameters change).

    Args:
        l (u.Quantity | None): Array latitude; ``None`` for a space array turning around the line of sight.
        λ (u.Quantity): Central wavelength (nm).
        Δλ (u.Quantity): Bandwidth (nm).
        fov (u.Quantity): Field of view (mas).
        η (float): Global optical efficiency (0..1).
        telescopes (list[Telescope]): Telescopes defining the geometry.
        chip (Chip): Photonic Chip.
        camera (Camera): Associated camera.
        name (str, optional): Instrument name.
        ξ (u.Quantity | None): Static cophasing error of the system, one optical path per telescope (delay lines,
            fringe tracker offsets, alignment); constant during the observation, added to the piston of every frame.
            Zero by default. See :func:`phise.perturbations.draw_cophasing_error`.
    """

    __slots__ = (
        "_parent_ctx",
        "_l",
        "_λ",
        "_Δλ",
        "_fov",
        "_η",
        "_telescopes",
        "_chip",
        "_camera",
        "_name",
        "_ξ",
    )

    def __init__(
        self,
        l: u.Quantity | None,
        λ: u.Quantity,
        Δλ: u.Quantity,
        fov: u.Quantity,
        η: float,
        telescopes: list[Telescope],
        chip: Chip,
        camera: Camera,
        name: str = "Unnamed Interferometer",
        ξ: u.Quantity | None = None,
    ):
        self._parent_ctx = None
        self.l = l
        self.λ = λ
        self.Δλ = Δλ
        self.fov = fov
        self.η = η
        self.telescopes = copy(telescopes)
        for telescope in self.telescopes:
            telescope._parent_interferometer = self
        self.chip = copy(chip)
        self.chip._parent_interferometer = self
        self.camera = copy(camera)
        self.camera._parent_interferometer = self
        self.name = name
        self.ξ = ξ

    def __str__(self) -> str:
        res = f'Interferometer "{self.name}"\n'
        latitude = "none (space array)" if self.l is None else f"{self.l:.2g}"
        res += f"  Latitude: {latitude}\n"
        res += f"  Central wavelength: {self.λ:.2g}\n"
        res += f"  Bandwidth: {self.Δλ:.2g}\n"
        res += f"  Field of view: {self.fov:.2g}\n"
        if np.any(self.ξ.to_value(u.nm) != 0):
            res += f"  Static cophasing error: {np.round(self.ξ.to(u.nm), 2)}\n"
        res += "  Telescopes:\n"
        lines = []
        for telescope in self.telescopes:
            lines += str(telescope).split("\n")
        res += "    " + "\n    ".join(lines) + "\n"
        res += "  " + "\n  ".join(str(self.chip).split("\n")) + "\n"
        res += "  " + "\n  ".join(str(self.camera).split("\n"))
        return res

    def __repr__(self) -> str:
        return self.__str__()

    @property
    def l(self) -> u.Quantity | None:
        """Latitude of the centre of the array; ``None`` for a space array, which turns around the line of sight."""
        return self._l

    @l.setter
    def l(self, l: u.Quantity | None):
        self._l = None if l is None else quantity(l, u.deg, "l")

    @property
    def λ(self) -> u.Quantity:
        """Central wavelength."""
        return self._λ

    @λ.setter
    def λ(self, λ: u.Quantity):
        self._λ = quantity(λ, u.m, "λ", positive=True)

    @property
    def Δλ(self) -> u.Quantity:
        """Bandwidth."""
        return self._Δλ

    @Δλ.setter
    def Δλ(self, Δλ: u.Quantity):
        self._Δλ = quantity(Δλ, u.m, "Δλ", positive=True)

    @property
    def fov(self) -> u.Quantity:
        """Field of view (full width) of the transmission maps."""
        return self._fov

    @fov.setter
    def fov(self, fov: u.Quantity):
        self._fov = quantity(fov, u.mas, "fov", positive=True)

    @property
    def telescopes(self) -> list[Telescope]:
        """List of `Telescope` objects constituting the array"""
        return self._telescopes

    @telescopes.setter
    def telescopes(self, telescopes: list[Telescope]):
        if not isinstance(telescopes, list):
            raise TypeError("telescopes must be a list")
        if not all(isinstance(telescope, Telescope) for telescope in telescopes):
            raise TypeError("telescopes must be a list of Telescope objects")
        if hasattr(self, "_ξ") and len(self._ξ) != len(telescopes):
            if np.any(self._ξ.to_value(u.nm) != 0):
                raise ValueError(
                    f"the static cophasing error ξ has {len(self._ξ)} values for {len(telescopes)} telescopes: "
                    "set ξ for the new telescopes first"
                )
            self._ξ = u.Quantity(np.zeros(len(telescopes)), u.nm)
        self._telescopes = copy(telescopes)
        for telescope in self._telescopes:
            telescope._parent_interferometer = self

    @property
    def chip(self) -> Chip:
        """Associated `Chip` instance"""
        return self._chip

    @chip.setter
    def chip(self, chip: Chip):
        if not isinstance(chip, Chip):
            raise TypeError("chip must be a Chip object")
        self._chip = copy(chip)
        self._chip._parent_interferometer = self

    @property
    def camera(self) -> Camera:
        """Associated `Camera` object"""
        return self._camera

    @camera.setter
    def camera(self, camera: Camera):
        if not isinstance(camera, Camera):
            raise TypeError("camera must be a Camera object")
        self._camera = copy(camera)
        self._camera._parent_interferometer = self

    @property
    def name(self) -> str:
        """Interferometer name"""
        return self._name

    @name.setter
    def name(self, name: str):
        if not isinstance(name, str):
            raise TypeError("name must be a string")
        self._name = name

    @property
    def parent_ctx(self):
        """Parent observing context (read-only)"""
        return self._parent_ctx

    @parent_ctx.setter
    def parent_ctx(self, parent_ctx):
        if self._parent_ctx is not None:
            raise AttributeError("parent_ctx is read-only")
        else:
            self._parent_ctx = parent_ctx

    @property
    def η(self) -> float:
        """Global optical throughput, from the sky to the detector (dimensionless, >= 0)."""
        return self._η

    @η.setter
    def η(self, η: float):
        self._η = number(η, "η", nonnegative=True)

    @property
    def ξ(self) -> u.Quantity:
        """Static cophasing error of each telescope (optical path), added to the piston of every frame."""
        return self._ξ

    @ξ.setter
    def ξ(self, ξ: u.Quantity | None):
        n = len(self.telescopes)
        self._ξ = u.Quantity(np.zeros(n), u.nm) if ξ is None else quantity(ξ, u.m, "ξ", shape=(n,))
