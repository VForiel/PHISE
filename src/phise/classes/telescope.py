"""Telescopes and ready-made arrays (VLTI Unit Telescopes, LIFE)."""

import astropy.units as u
import numpy as np

from ..aliases import ascii_aliases
from ..units import quantity


@ascii_aliases(area="a", position="r")
class Telescope:
    """Telescope of the array.

    Args:
        a (u.Quantity): Collecting area (e.g. ``50 * u.m**2``).
        r (u.Quantity): Position on the ground: east and north components, shape (2,), or east, north and up
            components, shape (3,) (e.g. ``[10, 20] * u.m``).
        name (str): Readable name.
    """

    __slots__ = ("_parent_interferometer", "_a", "_r", "_name")
    _parent_interferometer: object

    def __init__(self, a: u.Quantity, r: u.Quantity, name: str = "Unnamed Telescope"):
        self._parent_interferometer = None
        self.a = a
        self.r = r
        self.name = name

    def __str__(self) -> str:
        position = ", ".join(f"{i:.2g}" for i in self.r.value)
        lines = [
            f'Telescope "{self.name}"',
            f"  Area: {self.a:.2g}",
            f"  Relative position: [{position}] {self.r.unit}",
        ]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.__str__()

    @property
    def a(self) -> u.Quantity:
        """Collecting area."""
        return self._a

    @a.setter
    def a(self, a: u.Quantity):
        self._a = quantity(a, u.m**2, "a", positive=True)

    @property
    def r(self) -> u.Quantity:
        """Position on the ground: east, north (and up) components."""
        return self._r

    @r.setter
    def r(self, r: u.Quantity):
        r = quantity(r, u.m, "r")
        if r.shape not in ((2,), (3,)):
            raise ValueError(f"r must have shape (2,) or (3,) (east, north[, up]), got {r.shape}")
        self._r = r

    @property
    def name(self) -> str:
        """Readable name."""
        return self._name

    @name.setter
    def name(self, name: str):
        if not isinstance(name, str):
            raise TypeError("name must be a string")
        self._name = name

    @property
    def parent_interferometer(self):
        """Interferometer this telescope belongs to (read-only)."""
        return self._parent_interferometer

    @parent_interferometer.setter
    def parent_interferometer(self, _):
        raise ValueError("parent_interferometer is read-only")


def get_VLTI_UTs() -> list[Telescope]:
    """Return the relative geometry of VLTI UTs.

    Returns:
        list[Telescope]: Four `Telescope` objects positioned according to the
            standard UT configuration.
    """
    r = np.array([[0, 0], [24.812, 50.837], [54.840, 86.518], [113.231, 64.334]]) * u.m
    a = np.pi * u.Quantity(8.2, u.m) ** 2 / 4  # 8.2 m primary mirror
    return [Telescope(a=a, r=pos, name=f"UT {i + 1}") for (i, pos) in enumerate(r)]


def get_LIFE_telescopes() -> list[Telescope]:
    """Generate a telescope configuration for the LIFE concept.

    Returns:
        list[Telescope]: Four `Telescope` objects.
    """
    r = np.array([[0, 0], [1, 0], [0, 6], [1, 6]]) * 100 * u.m
    a = np.pi * u.Quantity(2.0, u.m) ** 2 / 4  # 2 m collectors (Quanz et al. 2022)
    return [Telescope(a=a, r=pos, name=f"LIFE telescope {i + 1}") for (i, pos) in enumerate(r)]
