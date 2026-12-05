"""PHISE: simulation of photonic nulling interferometers for exoplanet detection."""

from importlib.metadata import PackageNotFoundError, version

from . import (
    aliases,
    classes,
    detection,
    engine,
    examples,
    fitting,
    io,
    ml,
    modules,
    perturbations,
    photonics,
    results,
    rng,
    spectra,
    units,
)

# Names exposed by version 0.1 through star imports, kept for existing scripts.
from .classes import (  # noqa: E402
    Camera,
    Chip,
    Companion,
    Context,
    Interferometer,
    N4x4_D8,
    N4x4_T8,
    N4x4_T8_Ideal,
    SuperKN,
    Target,
    Telescope,
    archs,
    camera,
    chip,
    companion,
    context,
    interferometer,
    target,
    telescope,
)
from .classes.archs import n4x4_d8, n4x4_t8, n4x4_t8_ideal, superkn  # noqa: E402
from .modules import calibration, coordinates, laugiergram, mmi, phase, roc, signals, test_statistics, transmission_map

try:
    __version__ = version("phise")
except PackageNotFoundError:  # source tree used without installation
    __version__ = "0+unknown"

__all__ = [
    "Camera",
    "Chip",
    "Companion",
    "Context",
    "Interferometer",
    "N4x4_D8",
    "N4x4_T8",
    "N4x4_T8_Ideal",
    "SuperKN",
    "Target",
    "Telescope",
    "calibration",
    "classes",
    "coordinates",
    "detection",
    "engine",
    "aliases",
    "examples",
    "fitting",
    "io",
    "laugiergram",
    "ml",
    "mmi",
    "modules",
    "perturbations",
    "phase",
    "results",
    "rng",
    "roc",
    "signals",
    "spectra",
    "test_statistics",
    "transmission_map",
    "units",
]
