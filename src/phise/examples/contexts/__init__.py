"""Ready-made contexts: VLTI, SVLTI and LIFE scenarios of the thesis, and the PHOBos bench."""

from . import LIFE, PHOB, SVLTI, VLTI
from .LIFE import get as get_LIFE
from .PHOB import get as get_PHOB
from .SVLTI import get as get_SVLTI
from .VLTI import get as get_VLTI

__all__ = ["LIFE", "PHOB", "SVLTI", "VLTI", "get_LIFE", "get_PHOB", "get_SVLTI", "get_VLTI"]
