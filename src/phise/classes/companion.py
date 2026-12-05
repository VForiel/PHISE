"""Point-like companion of the target star."""

from __future__ import annotations

from collections.abc import Callable

from astropy import units as u

from ..aliases import ascii_aliases
from ..units import number, quantity


@ascii_aliases(contrast="c", separation="ρ", position_angle="θ")
class Companion:
    """Point-like companion of the target star.

    Args:
        c (float): Contrast: ratio of the spectral fluxes of the companion and of the star (>= 0).
        ρ (u.Quantity): Angular separation (e.g. ``4 * u.mas``).
        θ (u.Quantity): Position angle, from north through east (e.g. ``30 * u.deg``).
        name (str, optional): Readable companion name.
    """

    __slots__ = ("_parent_target", "_c", "_ρ", "_θ", "_name")

    def __init__(self, c: float, ρ: u.Quantity, θ: u.Quantity, name: str = "Unnamed Companion"):
        self._parent_target = None
        self.ρ = ρ
        self.θ = θ
        self.c = c
        self.name = name

    def __repr__(self) -> str:
        return self.__str__()

    def __str__(self) -> str:
        res = f'Companion "{self.name}"\n'
        res += f"  Contrast: {self.contrast_at(1 * u.um) if callable(self.c) else self.c:.2g}\n"
        res += f"  Angular separation: {self.ρ:.2g}\n"
        res += f"  Position angle: {self.θ:.2g}"
        return res

    @property
    def c(self):
        """Contrast with respect to the star (dimensionless, >= 0), or a function of the wavelength returning it."""
        return self._c

    @c.setter
    def c(self, c: float | Callable[[u.Quantity], float]):
        if callable(c):
            number(float(c(1 * u.um)), "c(λ)", nonnegative=True)  # check the value it returns
            self._c = c
        else:
            self._c = number(c, "c", nonnegative=True)

    def contrast_at(self, λ: u.Quantity) -> float:
        """Contrast at wavelength ``λ``."""
        return float(self._c(λ)) if callable(self._c) else self._c

    @property
    def ρ(self) -> u.Quantity:
        """Angular separation from the star."""
        return self._ρ

    @ρ.setter
    def ρ(self, ρ: u.Quantity):
        self._ρ = quantity(ρ, u.mas, "ρ", nonnegative=True)

    @property
    def θ(self) -> u.Quantity:
        """Position angle, from north through east."""
        return self._θ

    @θ.setter
    def θ(self, θ: u.Quantity):
        self._θ = quantity(θ, u.deg, "θ")

    @property
    def parent_target(self):
        """Target this companion belongs to (read-only, set by the target)."""
        return self._parent_target

    @parent_target.setter
    def parent_target(self, _):
        raise ValueError("parent_target is read-only")

    @property
    def name(self) -> str:
        """Readable companion name."""
        return self._name

    @name.setter
    def name(self, name: str):
        if not isinstance(name, str):
            raise TypeError("name must be a string")
        self._name = name
