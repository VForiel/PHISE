"""The N4x4-T8 chip without crosstalk."""

import numpy as np

from ...aliases import ascii_aliases
from .n4x4_t8 import N4x4_T8


@ascii_aliases(set_points="φ", manufacturing_errors="σ", design_wavelength="λ0")
class N4x4_T8_Ideal(N4x4_T8):
    """:class:`N4x4_T8` without crosstalk: ``C_in = C_out = I``. Same arguments, without ``Cin`` and ``Cout``."""

    __slots__ = ()

    def __init__(
        self,
        φ,
        σ,
        λ0,
        output_order=None,
        input_attenuation=None,
        input_opd=None,
        name: str = "Unnamed Kernel-Nuller",
    ):
        identity = np.eye(4, dtype=np.complex128)
        super().__init__(φ, σ, λ0, output_order, input_attenuation, input_opd, name, Cin=identity, Cout=identity)
