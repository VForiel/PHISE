"""Generic model of photonic chips: layers of components described by transfer matrices.

A chip is a sequence of layers applied to the guided fields, one after the other. A layer holds components acting
on separate waveguides; waveguides used by no component go straight through. Components:

- :class:`Combiner`: any fixed complex matrix on some waveguides (MMI, coupler, measured crosstalk…);
- :class:`PhaseShifters`: active shifters, one set point ``φ`` and one manufacturing error ``σ`` each, both
  optical path differences: the phase is ``2π (φ + σ) / λ``;
- :class:`Splitter`: a Y-junction splitting one waveguide into two, in place;
- :class:`Delays`: fixed optical paths, for instance the relative delays of the inputs;
- :class:`Permutation`: reorders the waveguides.

The transfer matrix of the chip is the product of the layer matrices (:meth:`PhotonicChip.matrix`); the processed
outputs (kernels) are a matrix applied to the output intensities.
"""

from __future__ import annotations

import warnings
from typing import Any

import astropy.units as u
import numpy as np
import scipy.linalg

from .classes.chip import Chip
from .units import quantity


def _metres(value: u.Quantity) -> Any:
    """Value in metres (float or array); typed ``Any`` because the typing of astropy is incomplete."""
    return value.to_value(u.m)


# Components ----------------------------------------------------------------------------------------------------------


class Combiner:
    """Fixed transfer matrix applied to some waveguides (an MMI, a coupler, a measured crosstalk…).

    Args:
        matrix: Complex square matrix, one row and one column per waveguide of ``guides``.
        guides: Waveguides the matrix acts on, in the order of its rows and columns.
        chromatic: ``None`` for an achromatic matrix; ``"unitary"`` scales the phases of the eigenmodes of the matrix
            by ``λ / λ0``, as the propagation phases of the modes of an MMI whose beat length varies as ``1/λ``
            (Soldano & Pennings 1995): the matrix stays unitary at every wavelength. ``"phase-scaling"`` multiplies
            the phases of the matrix elements by ``λ0 / λ`` (model of version 0.1, not energy-conserving).
    """

    def __init__(self, matrix, guides: tuple[int, ...], chromatic: str | None = None):
        self.base = np.asarray(matrix, dtype=np.complex128)
        self.guides = tuple(guides)
        self.chromatic = chromatic
        if self.base.shape != (len(self.guides), len(self.guides)):
            raise ValueError(f"a combiner on {len(self.guides)} guides needs a square matrix of that size")

    def to_dict(self) -> dict:
        return {"component": "combiner", "matrix": self.base, "guides": list(self.guides), "chromatic": self.chromatic}

    def matrix(self, λ: float, λ0: float) -> np.ndarray:
        if self.chromatic == "phase-scaling":
            return np.abs(self.base) * np.exp(1j * np.angle(self.base) * λ0 / λ)
        if self.chromatic == "unitary":
            # M = Z T Z† with Z unitary and T diagonal (complex Schur form of a normal matrix); each eigenvalue
            # |t| exp(iθ) becomes |t| exp(iθ λ / λ0).
            T, Z = scipy.linalg.schur(self.base, output="complex")[:2]
            t = np.diag(T)
            return Z @ np.diag(np.abs(t) * np.exp(1j * np.angle(t) * λ / λ0)) @ Z.conj().T
        return self.base


class PhaseShifters:
    """Active phase shifters, one per waveguide of ``guides``.

    Each takes one set point ``φ`` and one manufacturing error ``σ`` (optical paths) from the chip. The phase is
    ``2π (φ + σ) / λ``; with ``chromatic=False`` it is evaluated at the design wavelength ``λ0`` whatever ``λ``
    (approximation of the N4x4 chips of version 0.1).
    """

    def __init__(self, guides: tuple[int, ...], chromatic: bool = True):
        self.guides = tuple(guides)
        self.chromatic = chromatic

    def to_dict(self) -> dict:
        return {"component": "phase shifters", "guides": list(self.guides), "chromatic": self.chromatic}

    def matrix(self, λ: float, λ0: float, opd: np.ndarray) -> np.ndarray:
        wavelength = λ if self.chromatic else λ0
        return np.diag(np.exp(2j * np.pi * opd / wavelength))


class Delays:
    """Fixed optical paths ``opd`` (m) on some waveguides: phase ``-2π opd / λ`` (convention of ``input_opd``)."""

    def __init__(self, opd, guides: tuple[int, ...]):
        self.opd = np.asarray(opd, dtype=float)
        self.guides = tuple(guides)

    def to_dict(self) -> dict:
        return {"component": "delays", "opd": self.opd, "guides": list(self.guides)}

    def matrix(self, λ: float, λ0: float) -> np.ndarray:
        return np.diag(np.exp(-2j * np.pi * self.opd / λ))


class Splitter:
    """Ideal Y-junction: the waveguide ``guide`` is split into two waveguides of amplitude ``1/√2``, in place."""

    def __init__(self, guide: int):
        self.guide = guide

    def to_dict(self) -> dict:
        return {"component": "splitter", "guide": self.guide}


class Permutation:
    """Reorders the waveguides: output waveguide ``i`` is input waveguide ``order[i]``."""

    def __init__(self, order):
        self.order = tuple(order)

    def to_dict(self) -> dict:
        return {"component": "permutation", "order": list(self.order)}


# Chip ----------------------------------------------------------------------------------------------------------------


class PhotonicChip(Chip):
    """Chip described by layers of components.

    Args:
        n_inputs: Number of input waveguides (one per telescope).
        layers: List of layers; a layer is a list of components acting on separate waveguides.
        λ0: Design wavelength.
        φ: Set points of the phase shifters, in the order of the layers (zeros by default).
        σ: Manufacturing errors of the phase shifters (zeros by default).
        kernels: Matrix of the processed outputs: ``kernels @ output intensities`` (none by default).
        output_labels, kernel_labels: Names of the outputs and of the processed outputs.
        name: Readable name.
    """

    def __init__(
        self,
        n_inputs: int,
        layers: list,
        λ0: u.Quantity,
        φ: u.Quantity | None = None,
        σ: u.Quantity | None = None,
        kernels=None,
        output_labels: list[str] | None = None,
        kernel_labels: list[str] | None = None,
        name: str = "Photonic chip",
    ):
        self._parent_interferometer = None
        self.nb_inputs = n_inputs
        self.layers = layers
        self.n_shifters = sum(len(c.guides) for layer in layers for c in layer if isinstance(c, PhaseShifters))
        self.λ0 = quantity(λ0, u.m, "λ0", positive=True)
        self.φ = np.zeros(self.n_shifters) * u.nm if φ is None else φ
        self.σ = np.zeros(self.n_shifters) * u.nm if σ is None else σ
        self.nb_raw_outputs = self.matrix(self.λ0).shape[0]
        self.kernels = np.zeros((0, self.nb_raw_outputs)) if kernels is None else np.asarray(kernels, dtype=float)
        self.nb_processed_outputs = self.kernels.shape[0]
        self._raw_output_labels = output_labels or [f"Output {i + 1}" for i in range(self.nb_raw_outputs)]
        self._processed_output_labels = kernel_labels or [f"Kernel {i + 1}" for i in range(self.nb_processed_outputs)]
        self.name = name
        self._check_energy()

    def __repr__(self) -> str:
        return f'{type(self).__name__} "{self.name}": {self.nb_inputs} inputs, {self.nb_raw_outputs} outputs'

    def to_dict(self) -> dict:
        """Description of the chip: parameters and layers (see :mod:`phise.io`)."""
        return {
            "n_inputs": self.nb_inputs,
            "layers": [[component.to_dict() for component in layer] for layer in self.layers],
            "λ0": self.λ0,
            "φ": self.φ,
            "σ": self.σ,
            "kernels": self.kernels,
            "output_labels": self._raw_output_labels,
            "kernel_labels": self._processed_output_labels,
            "name": self.name,
        }

    @classmethod
    def from_dict(cls, data: dict) -> PhotonicChip:
        """Chip described by the output of :meth:`to_dict` (quantities and arrays already decoded)."""
        builders = {
            "combiner": lambda d: Combiner(d["matrix"], tuple(d["guides"]), d["chromatic"]),
            "phase shifters": lambda d: PhaseShifters(tuple(d["guides"]), d["chromatic"]),
            "delays": lambda d: Delays(d["opd"], tuple(d["guides"])),
            "splitter": lambda d: Splitter(d["guide"]),
            "permutation": lambda d: Permutation(d["order"]),
        }
        layers = [[builders[c["component"]](c) for c in layer] for layer in data["layers"]]
        return cls(
            data["n_inputs"],
            layers,
            data["λ0"],
            data["φ"],
            data["σ"],
            np.asarray(data["kernels"]),
            data["output_labels"],
            data["kernel_labels"],
            data["name"],
        )

    @property
    def φ(self) -> u.Quantity:
        """Set points of the phase shifters (optical paths)."""
        return self._φ

    @φ.setter
    def φ(self, φ: u.Quantity):
        self._φ = quantity(φ, u.m, "φ", shape=(self.n_shifters,))

    @property
    def σ(self) -> u.Quantity:
        """Manufacturing errors of the phase shifters (optical paths)."""
        return self._σ

    @σ.setter
    def σ(self, σ: u.Quantity):
        self._σ = quantity(σ, u.m, "σ", shape=(self.n_shifters,))

    @property
    def parent_interferometer(self):
        return self._parent_interferometer

    def matrix(self, λ: u.Quantity, φ: u.Quantity | None = None, σ: u.Quantity | None = None) -> np.ndarray:
        """Transfer matrix of the chip at ``λ``, shape ``(n_outputs, n_inputs)``."""
        λ_m, λ0_m = _metres(λ), _metres(self.λ0)
        opd = _metres(self.φ if φ is None else φ) + _metres(self.σ if σ is None else σ)
        total = np.eye(self.nb_inputs, dtype=np.complex128)
        used = 0
        for layer in self.layers:
            layer_matrix, used = _layer_matrix(layer, total.shape[0], λ_m, λ0_m, opd, used)
            total = layer_matrix @ total
        return total

    def get_output_fields(
        self, ψ: np.ndarray, λ: u.Quantity, φ: u.Quantity | None = None, σ: u.Quantity | None = None
    ) -> np.ndarray:
        """Complex output fields for the input fields ``ψ`` at wavelength ``λ``."""
        return self.matrix(λ, φ, σ) @ np.asarray(ψ, dtype=np.complex128)

    def process_outputs(self, raw_outs: np.ndarray) -> np.ndarray:
        """Processed outputs (kernels) from the output intensities."""
        return self.kernels @ np.asarray(raw_outs, dtype=float)

    def _check_energy(self) -> None:
        """Warn when the chip amplifies light: a passive chip has singular values at most 1."""
        largest = np.linalg.svd(self.matrix(self.λ0), compute_uv=False).max()
        if largest > 1 + 1e-6:
            warnings.warn(
                f"the transfer matrix of {self.name!r} amplifies light (largest singular value {largest:.4f})",
                UserWarning,
                stacklevel=3,
            )


def _layer_matrix(layer, n: int, λ: float, λ0: float, opd: np.ndarray, used: int) -> tuple[np.ndarray, int]:
    """Matrix of one layer acting on ``n`` waveguides, and the number of shifter set points used so far."""
    splitters = [c.guide for c in layer if isinstance(c, Splitter)]
    if splitters:
        rows = []
        for guide in range(n):
            row = np.zeros(n, dtype=np.complex128)
            row[guide] = 1.0
            rows += [row / np.sqrt(2)] * 2 if guide in splitters else [row]
        return np.array(rows), used
    permutations = [c for c in layer if isinstance(c, Permutation)]
    if permutations:
        return np.eye(n, dtype=np.complex128)[list(permutations[0].order)], used
    matrix = np.eye(n, dtype=np.complex128)
    for component in layer:
        if isinstance(component, PhaseShifters):
            k = len(component.guides)
            block = component.matrix(λ, λ0, opd[used : used + k])
            used += k
        else:
            block = component.matrix(λ, λ0)
        guides = list(component.guides)
        matrix[np.ix_(guides, guides)] = block
    return matrix, used


# Presets -------------------------------------------------------------------------------------------------------------

NULLER_2X2 = np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2)
"""Ideal 2x2 nuller (Hadamard): bright and dark outputs."""

CROSS_RECOMBINER_2X2 = np.array(
    [[np.exp(1j * np.pi / 4), np.exp(-1j * np.pi / 4)], [np.exp(-1j * np.pi / 4), np.exp(1j * np.pi / 4)]]
) / np.sqrt(2)
"""Ideal 2x2 cross recombiner: outputs in phase quadrature (π/2 between the two inputs)."""

MMI_4X4 = np.array(
    [
        [(0.5 + 0j), (0.5 + 0j), (0.5 + 0j), (0.5 + 0j)],
        [(0.5 + 0j), -0.5j, 0.5j, (-0.5 + 0j)],
        [(0.5 + 0j), 0.5j, -0.5j, (-0.5 + 0j)],
        [(0.5 + 0j), (-0.5 + 0j), (-0.5 + 0j), (0.5 + 0j)],
    ]
)
"""Ideal 4x4 MMI kernel nuller: bright output, two conjugate outputs in quadrature, a double-Bracewell output."""

CROSSTALK_IN_T8 = np.array(
    [
        [
            (0.993235600471687 + 0.009237092175691658j),
            (-0.021264580807434843 + 0.03769657190120298j),
            (-0.0051583647234613155 - 0.0042329905582810185j),
            (0.017463492523078383 - 0.004980876913586356j),
        ],
        [
            (-0.0346680758683959 - 0.018530357766726683j),
            (0.9889093932007929 - 0.061123465436237485j),
            (0.026738344890038627 - 0.0014393856537241413j),
            (0.004404623948204579 + 0.019764651573309613j),
        ],
        [
            (-0.028412984445477973 + 0.019923133158339813j),
            (0.03070602561442529 - 0.012119194765006948j),
            (1.0579343864170707 - 0.011527258095511929j),
            (0.039989544678528464 + 0.007601157088749202j),
        ],
        [
            (0.018285951246696873 - 0.019141658304574972j),
            (-0.009439220467160905 - 0.012771119165619722j),
            (0.03584699301231649 - 0.016710419975799848j),
            (1.0238623657867116 - 0.024683838470046862j),
        ],
    ]
)
"""Input crosstalk of the N4x4-T8 chip, measured on the PHOBos bench (thesis, chapter 2)."""

CROSSTALK_OUT_T8 = np.array(
    [
        [
            (0.9730778790933375 - 0.056722375163116436j),
            (-0.028797392063705185 - 0.01948778967495159j),
            (-0.002666088781798851 - 0.003540266278734302j),
            (-0.024288111942176616 - 0.005162868250002706j),
        ],
        [
            (-0.021892304669666688 + 0.021443098378544353j),
            (0.9767787260134642 - 0.01383016643950051j),
            (0.015854522865303682 + 0.007823830803290452j),
            (0.0013032043159456922 - 0.03342304110006464j),
        ],
        [
            (0.0014192768381037528 - 0.013512061286457603j),
            (0.01313567563123009 - 0.0202219623179085j),
            (0.9582292019742786 - 0.03906121603845227j),
            (0.0228181198166124 - 0.0424606000937866j),
        ],
        [
            (-0.03282391798177125 + 0.004483601864926152j),
            (-0.009184126593575653 - 0.015909090105478144j),
            (0.02563732784075978 + 0.009597828972331662j),
            (0.9967355720799685 - 0.041485655747843714j),
        ],
    ]
)
"""Output crosstalk of the N4x4-T8 chip, measured on the PHOBos bench (thesis, chapter 2)."""


def _input_conditioning(n: int, input_attenuation, input_opd) -> list:
    """Layers applying the attenuation and the relative delay of each input."""
    attenuation = np.ones(n) if input_attenuation is None else np.asarray(input_attenuation, dtype=float)
    opd = np.zeros(n) if input_opd is None else input_opd.to_value(u.m)
    guides = tuple(range(n))
    return [[Combiner(np.diag(attenuation), guides)], [Delays(opd, guides)]]


def superkn(
    φ: u.Quantity | None = None,
    σ: u.Quantity | None = None,
    λ0: u.Quantity = 1.55 * u.um,
    output_order=None,
    input_attenuation=None,
    input_opd: u.Quantity | None = None,
    name: str = "SuperKN",
    chromatic: str = "phase-scaling",
) -> PhotonicChip:
    """Four-input kernel nuller with 14 phase shifters, 7 outputs and 3 kernels (thesis, chapter 2).

    Two layers of 2x2 nullers bring the starlight to the bright output; the three dark outputs are split and
    recombined in quadrature by cross recombiners into three pairs of conjugate outputs, whose differences are the
    kernels. ``chromatic`` is the chromatic model of the combiners (see :class:`Combiner`): ``"phase-scaling"``
    reproduces version 0.1, ``"unitary"`` conserves energy at every wavelength.
    """
    layers = _input_conditioning(4, input_attenuation, input_opd) + [
        [PhaseShifters((0, 1, 2, 3))],
        [Combiner(NULLER_2X2, (0, 1), chromatic), Combiner(NULLER_2X2, (2, 3), chromatic)],
        [PhaseShifters((0, 1, 2, 3))],
        [Combiner(NULLER_2X2, (0, 2), chromatic), Combiner(NULLER_2X2, (1, 3), chromatic)],
        [Permutation((0, 2, 1, 3))],
        [Splitter(1), Splitter(2), Splitter(3)],
        [PhaseShifters((1, 2, 3, 4, 5, 6))],
        [
            Combiner(CROSS_RECOMBINER_2X2, (1, 3), chromatic),
            Combiner(CROSS_RECOMBINER_2X2, (2, 5), chromatic),
            Combiner(CROSS_RECOMBINER_2X2, (4, 6), chromatic),
        ],
        [Permutation((0, 1, 3, 2, 5, 4, 6))],
        [Permutation(range(7) if output_order is None else output_order)],
    ]
    kernels = [[0, 1, -1, 0, 0, 0, 0], [0, 0, 0, 1, -1, 0, 0], [0, 0, 0, 0, 0, 1, -1]]
    labels = ["Bright", "Dark 1", "Dark 2", "Dark 3", "Dark 4", "Dark 5", "Dark 6"]
    return PhotonicChip(4, layers, λ0, φ, σ, kernels, labels, ["Kernel 1", "Kernel 2", "Kernel 3"], name)


def n4x4_t8(
    φ: u.Quantity | None = None,
    σ: u.Quantity | None = None,
    λ0: u.Quantity = 1.55 * u.um,
    input_attenuation=None,
    input_opd: u.Quantity | None = None,
    crosstalk_in=CROSSTALK_IN_T8,
    crosstalk_out=CROSSTALK_OUT_T8,
    name: str = "N4x4-T8",
) -> PhotonicChip:
    """4x4 MMI kernel nuller with 4 input phase shifters and the crosstalk measured on the PHOBos bench.

    ``E_out = C_out · M · P · C_in · E_in`` (thesis, chapter 2). As in version 0.1, the shifter phases are evaluated
    at the design wavelength (no chromatic response). Outputs: bright, two dark outputs in phase quadrature and the
    double-Bracewell null; the kernel is the difference of the two quadrature outputs, ``K = I_D1 - I_D2``.
    """
    guides = (0, 1, 2, 3)
    layers = _input_conditioning(4, input_attenuation, input_opd) + [
        [Combiner(crosstalk_in, guides)],
        [PhaseShifters(guides, chromatic=False)],
        [Combiner(MMI_4X4, guides)],
        [Combiner(crosstalk_out, guides)],
    ]
    labels = ["Bright", "Dark 1", "Dark 2", "Null"]
    return PhotonicChip(4, layers, λ0, φ, σ, [[0, 1, -1, 0]], labels, ["Kernel"], name)


def n4x4_t8_ideal(
    φ=None, σ=None, λ0: u.Quantity = 1.55 * u.um, input_attenuation=None, input_opd=None, name: str = "N4x4-T8 ideal"
) -> PhotonicChip:
    """The N4x4-T8 chip without crosstalk."""
    identity = np.eye(4, dtype=np.complex128)
    return n4x4_t8(φ, σ, λ0, input_attenuation, input_opd, identity, identity, name)


def bracewell(φ=None, σ=None, λ0: u.Quantity = 1.55 * u.um, name: str = "Bracewell nuller") -> PhotonicChip:
    """Two-input Bracewell nuller (Bracewell 1978): one shifter per input, then a 2x2 nuller.

    Outputs: bright, dark; the kernel-free dark output transmits ``sin²(π B θ / λ)`` of an off-axis source.
    """
    layers = [[PhaseShifters((0, 1))], [Combiner(NULLER_2X2, (0, 1))]]
    return PhotonicChip(2, layers, λ0, φ, σ, output_labels=["Bright", "Dark"], name=name)


def double_bracewell(φ=None, σ=None, λ0: u.Quantity = 1.55 * u.um, name: str = "Double Bracewell") -> PhotonicChip:
    """Four-input double Bracewell nuller (Angel & Woolf 1997).

    Inputs 1 and 4, then 2 and 3, are combined in phase; the two sums are then combined in opposition. Outputs:
    bright, null ``|(E1 + E4) - (E2 + E3)|² / 4``, and the two dark outputs of the first stage.
    """
    layers = [
        [PhaseShifters((0, 1, 2, 3))],
        [Combiner(NULLER_2X2, (0, 3)), Combiner(NULLER_2X2, (1, 2))],
        [Combiner(NULLER_2X2, (0, 1))],
        [Permutation((0, 1, 3, 2))],
    ]
    labels = ["Bright", "Null", "Dark 1-4", "Dark 2-3"]
    return PhotonicChip(4, layers, λ0, φ, σ, output_labels=labels, name=name)


def mmi_kernel_nuller(
    φ=None, σ=None, λ0: u.Quantity = 1.55 * u.um, name: str = "4x4 MMI kernel nuller"
) -> PhotonicChip:
    """Ideal four-input kernel nuller made of one 4x4 MMI with four input phase shifters (thesis, chapter 2).

    Outputs: bright, two conjugate outputs in quadrature, a double-Bracewell output; one kernel, the difference of
    the conjugate outputs.
    """
    layers = [[PhaseShifters((0, 1, 2, 3))], [Combiner(MMI_4X4, (0, 1, 2, 3))]]
    labels = ["Bright", "Dark 1", "Dark 2", "Double Bracewell"]
    return PhotonicChip(4, layers, λ0, φ, σ, [[0, 1, -1, 0]], labels, ["Kernel"], name)


# Measured matrices ---------------------------------------------------------------------------------------------------


def save_matrix(path, matrix, description: str = "") -> None:
    """Write a complex matrix (measured crosstalk, response matrix…) to a readable JSON file."""
    import json
    from pathlib import Path

    matrix = np.asarray(matrix, dtype=np.complex128)
    data = {"description": description, "real": matrix.real.tolist(), "imag": matrix.imag.tolist()}
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_matrix(path) -> tuple[np.ndarray, str]:
    """Read a matrix written by :func:`save_matrix`: the complex matrix and its description."""
    import json
    from pathlib import Path

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return np.asarray(data["real"]) + 1j * np.asarray(data["imag"]), data.get("description", "")
