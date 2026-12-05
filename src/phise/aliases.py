"""ASCII aliases of the Greek parameter names.

Greek names (``λ``, ``Δλ``, ``Γ``…) are the canonical names of PHISE: the code reads like the equations. Each one
also has a descriptive ASCII alias, usable as a keyword argument and as an attribute::

    Companion(contrast=1e-3, separation=4 * u.mas, position_angle=30 * u.deg)
    ctx.interferometer.wavelength  # same object as ctx.interferometer.λ
"""

from __future__ import annotations

import functools


def ascii_aliases(**aliases: str):
    """Class decorator giving the attributes named in ``aliases`` (alias=greek) an ASCII alias.

    Each alias is a property that reads and writes the Greek attribute. Keyword arguments of the constructor given
    under an alias are passed under their Greek name; giving both names raises ``TypeError``. The table is kept in
    the class attribute ``ASCII_ALIASES``.
    """

    def decorate(cls):
        for alias, greek in aliases.items():
            setattr(cls, alias, _alias_property(greek))

        init = cls.__init__

        @functools.wraps(init)
        def __init__(self, *args, **kwargs):
            init(self, *args, **rename_aliases(kwargs, aliases))

        cls.__init__ = __init__
        cls.ASCII_ALIASES = {**getattr(cls, "ASCII_ALIASES", {}), **aliases}
        return cls

    return decorate


def rename_aliases(kwargs: dict, aliases: dict[str, str]) -> dict:
    """Keyword arguments with every alias replaced by its Greek name."""
    kwargs = dict(kwargs)
    for alias, greek in aliases.items():
        if alias in kwargs:
            if greek in kwargs:
                raise TypeError(f"give {greek} or its alias {alias}, not both")
            kwargs[greek] = kwargs.pop(alias)
    return kwargs


def _alias_property(greek: str) -> property:
    def get(self):
        return getattr(self, greek)

    def set(self, value):
        setattr(self, greek, value)

    return property(get, set, doc=f"ASCII alias of ``{greek}``.")


def keyword_aliases(**aliases: str):
    """Function decorator: keyword arguments given under an alias (alias=greek) are passed under their Greek name.

    The function counterpart of :func:`ascii_aliases`, for the presets of :mod:`phise.photonics`. The table is kept
    in the attribute ``ASCII_ALIASES`` of the decorated function.
    """

    def decorate(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            return func(*args, **rename_aliases(kwargs, aliases))

        wrapper.ASCII_ALIASES = dict(aliases)  # type: ignore[attr-defined]
        return wrapper

    return decorate
