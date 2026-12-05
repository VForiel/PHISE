from importlib.metadata import PackageNotFoundError, version

from . import examples
from .classes import *
from .modules import *

try:
    __version__ = version("phise")
except PackageNotFoundError:  # source tree used without installation
    __version__ = "0+unknown"
