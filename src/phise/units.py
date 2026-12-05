"""Checks of the parameters given by users.

Physical quantities are ``astropy.units.Quantity`` objects, kept exactly as given (value and unit) and converted
only where a computation needs a number. Dimensionless parameters accept any real number, NumPy scalars included.
Errors name the parameter, the expected kind of unit and the value received.
"""

from __future__ import annotations

import numbers
from typing import Any

import astropy.units as u
import numpy as np


def quantity(
    value,
    unit: u.UnitBase,
    name: str,
    *,
    shape: tuple[int, ...] | None = None,
    positive: bool = False,
    nonnegative: bool = False,
) -> u.Quantity:
    """Check a physical quantity and return a copy of it, in the unit it was given in.

    Args:
        value: The quantity given by the user.
        unit: Any unit of the expected physical type (for instance ``u.m`` for a length).
        name: Name of the parameter, for error messages.
        shape: Expected shape, if any.
        positive: Require values strictly above zero.
        nonnegative: Require values above or equal to zero.

    Raises:
        TypeError: If ``value`` is not a Quantity.
        ValueError: If the unit, the shape or the values are not acceptable.
    """
    kind = unit.physical_type
    if not isinstance(value, u.Quantity):
        raise TypeError(f"{name} must be an astropy Quantity with a unit of {kind} (e.g. 1 * u.{unit}), got {value!r}")
    if value.unit is None or not value.unit.is_equivalent(unit):
        raise ValueError(f"{name} must have a unit of {kind}, got {value.unit}")
    if shape is not None and value.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {value.shape}")
    if positive and np.any(value.value <= 0):
        raise ValueError(f"{name} must be strictly positive, got {value}")
    if nonnegative and np.any(value.value < 0):
        raise ValueError(f"{name} must be positive or zero, got {value}")
    return value.copy()


def number(value, name: str, *, positive: bool = False, nonnegative: bool = False) -> float:
    """Check a dimensionless real number (Python or NumPy) and return it as a float."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    value = float(value)
    if positive and value <= 0:
        raise ValueError(f"{name} must be strictly positive, got {value}")
    if nonnegative and value < 0:
        raise ValueError(f"{name} must be positive or zero, got {value}")
    return value


def to_value(value: u.Quantity, unit: u.UnitBase) -> Any:
    """Value of a quantity in ``unit`` (float or array); typed ``Any`` because the typing of astropy is incomplete."""
    return value.to_value(unit)
