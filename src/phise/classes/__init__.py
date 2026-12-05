"""Objects of a simulation: scene, array, chip, camera and the context that assembles them."""

from . import archs, camera, chip, companion, context, interferometer, target, telescope
from .archs import N4x4_D8, N4x4_T8, N4x4_T8_Ideal, SuperKN
from .camera import Camera
from .chip import Chip
from .companion import Companion
from .context import Context
from .interferometer import Interferometer
from .target import Target
from .telescope import Telescope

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
    "archs",
    "camera",
    "chip",
    "companion",
    "context",
    "interferometer",
    "target",
    "telescope",
]
