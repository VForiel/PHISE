"""Generic model of photonic chips: layers of components described by transfer matrices.

A chip is a sequence of layers applied to the guided fields, one after the other. A layer holds components acting
on separate waveguides; waveguides used by no component go straight through. Components:

- :class:`Combiner`: a fixed complex matrix on some waveguides (MMI, coupler, attenuation…);
- :class:`Crosstalk`: the static imperfections of the chip on some waveguides (leaks between waveguides, unequal
  losses, phase errors, defects of the combiners). Its matrix is drawn around the identity with the crosstalk level
  ``ε`` (:func:`draw_crosstalk`), given (measured matrix), or fitted on measurements (:mod:`phise.fitting`);
- :class:`PhaseShifters`: active shifters, one set point ``φ`` each (optical path): the phase is ``2π φ / λ``;
- :class:`Splitter`: a Y-junction splitting one waveguide into two, in place;
- :class:`Delays`: fixed optical paths, for instance the relative delays of the inputs;
- :class:`Permutation`: reorders the waveguides.

The phase shifters only apply their set points. The static errors of the system are the crosstalk matrices of the
chip and the static cophasing error ``ξ`` of the interferometer, upstream of the chip. Between two layers
of shifters, fixed combiners and crosstalk are degenerate (only their product can be measured), so the presets have
one crosstalk matrix at the entrance and one after each layer of shifters.

The transfer matrix of the chip is the product of the layer matrices (:meth:`PhotonicChip.matrix`); the processed
outputs (kernels) are a matrix applied to the output intensities.
"""

from __future__ import annotations

import copy
import warnings
from dataclasses import dataclass
from typing import Any

import astropy.units as u
import numpy as np
import scipy.linalg

from .aliases import ascii_aliases, keyword_aliases
from .classes.chip import Chip
from .units import quantity

Seed = int | np.random.SeedSequence | np.random.Generator | None
"""Seed of a random draw: an integer, a seed sequence or a generator."""

PRESET_ALIASES = {
    "set_points": "φ",
    "design_wavelength": "λ0",
    "crosstalk_level": "ε",
    "diagonal_crosstalk_level": "ε_diag",
}
"""ASCII aliases of the keyword arguments of the presets."""


def _metres(value: u.Quantity) -> Any:
    """Value in metres (float or array); typed ``Any`` because the typing of astropy is incomplete."""
    return value.to_value(u.m)


def _reject_removed(arguments: dict, where: str) -> None:
    """Explain that the manufacturing errors ``σ`` were removed; reject any other unknown keyword argument."""
    if "σ" in arguments or "manufacturing_errors" in arguments:
        raise TypeError(
            f"{where}: the manufacturing errors σ of the phase shifters were removed in PHISE 0.3. The static errors "
            "are now the crosstalk matrices of the chip (crosstalk level ε, alias crosstalk_level) and the static "
            "cophasing error of the interferometer (Interferometer.ξ, alias cophasing_error). See the migration guide."
        )
    if arguments:
        raise TypeError(f"{where}() got unexpected keyword arguments: {', '.join(sorted(arguments))}")


# Components ----------------------------------------------------------------------------------------------------------


class Combiner:
    """Fixed transfer matrix applied to some waveguides (an MMI, a coupler, an attenuation…).

    Args:
        matrix: Complex square matrix, one row and one column per waveguide of ``guides``.
        guides: Waveguides the matrix acts on, in the order of its rows and columns.
        chromatic: ``None`` for an achromatic matrix; ``"unitary"`` scales the phases of the eigenmodes of the matrix
            by ``λ / λ0``, as the propagation phases of the modes of an MMI whose beat length varies as ``1/λ``
            (Soldano & Pennings 1995): the matrix stays unitary at every wavelength. ``"phase-scaling"`` multiplies
            the phases of the matrix elements by ``λ0 / λ`` (model of version 0.1, not energy-conserving).
        name: Symbol of the matrix in :meth:`PhotonicChip.equation` (``M1``, ``M2``… by default).
    """

    def __init__(self, matrix, guides: tuple[int, ...], chromatic: str | None = None, name: str | None = None):
        self.base = np.asarray(matrix, dtype=np.complex128)
        self.guides = tuple(guides)
        self.chromatic = chromatic
        self.name = name
        if self.base.shape != (len(self.guides), len(self.guides)):
            raise ValueError(f"a combiner on {len(self.guides)} guides needs a square matrix of that size")

    def to_dict(self) -> dict:
        return {
            "component": "combiner",
            "matrix": self.base,
            "guides": list(self.guides),
            "chromatic": self.chromatic,
            "name": self.name,
        }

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


class Crosstalk(Combiner):
    """Static imperfections of the chip on some waveguides, as a complex matrix close to the identity.

    It holds the leaks between waveguides, the unequal losses and phase errors of each waveguide and the defects of
    the neighbouring combiners (between two layers of phase shifters, only the product of the fixed matrices and of
    the crosstalk can be measured). The matrix is achromatic.

    Args:
        matrix: Complex square matrix; the identity by default (no imperfection).
        guides: Waveguides the matrix acts on.
        name: Symbol of the matrix (``C_in``, ``C_out``…); ``C0``, ``C1``… in the order of the layers by default.
        free: ``True`` if the matrix is drawn by :meth:`PhotonicChip.with_crosstalk` and fitted by
            :func:`phise.fitting.fit_matrix_model`; ``False`` keeps it fixed.
    """

    def __init__(self, matrix=None, guides: tuple[int, ...] = (), name: str | None = None, free: bool = True):
        guides = tuple(guides)
        super().__init__(np.eye(len(guides)) if matrix is None else matrix, guides, name=name)
        self.free = free

    def to_dict(self) -> dict:
        return {
            "component": "crosstalk",
            "matrix": self.base,
            "guides": list(self.guides),
            "name": self.name,
            "free": self.free,
        }


def draw_crosstalk(n: int, ε: float, ε_diag: float | None = None, rng=None, passive: bool = True) -> np.ndarray:
    """Random crosstalk matrix of size ``n``: ``C = 1 + ε_diag D + ε G``, scaled down to ``‖C‖₂ ≤ 1``.

    ``D`` is diagonal and ``G`` is zero on the diagonal; their elements are complex Gaussian numbers of variance 1
    (real and imaginary parts of variance 1/2). ``ε`` is the RMS amplitude of the leaks between waveguides,
    ``ε_diag`` the RMS amplitude of the errors of each waveguide (losses and phase); ``ε_diag`` is ``ε`` when it is
    not given. A passive chip cannot amplify light, hence the scaling.

    Args:
        n: Number of waveguides.
        ε: Crosstalk level (off-diagonal terms), dimensionless.
        ε_diag: Level of the diagonal terms; ``ε`` by default.
        rng: Seed or generator.
        passive: Scale the matrix down to ``‖C‖₂ ≤ 1`` (default). The scaling shrinks the whole matrix by a few
            ``ε``; ``False`` returns the raw draw.
    """
    rng = np.random.default_rng(rng)
    ε_diag = ε if ε_diag is None else ε_diag
    G = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) / np.sqrt(2)
    levels = np.where(np.eye(n, dtype=bool), ε_diag, ε)
    C = np.eye(n) + levels * G
    return C / max(1.0, np.linalg.norm(C, 2)) if passive else C


class PhaseShifters:
    """Active phase shifters, one per waveguide of ``guides``.

    Each takes one set point ``φ`` (optical path) from the chip; the phase is ``2π φ / λ``. With
    ``chromatic=False`` it is evaluated at the design wavelength ``λ0`` whatever ``λ`` (approximation of the N4x4
    chips of version 0.1).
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


@dataclass
class FreeMatrix:
    """A crosstalk matrix of a chip that can be drawn or fitted (see :meth:`PhotonicChip.free_parameters`).

    Attributes:
        name: Symbol of the matrix.
        layer: Index of its layer in the chip.
        guides: Waveguides it acts on.
        matrix: Its current value: the first guess of a fit.
    """

    name: str
    layer: int
    guides: tuple[int, ...]
    matrix: np.ndarray

    @property
    def n_real(self) -> int:
        """Number of real parameters: real and imaginary parts of every element."""
        return 2 * self.matrix.size

    def __str__(self) -> str:
        identity = np.allclose(self.matrix, np.eye(len(self.guides)), atol=0)
        guess = (
            "identity"
            if identity
            else f"given matrix (|C - 1| max {np.abs(self.matrix - np.eye(len(self.guides))).max():.3f})"
        )
        return f"{self.name:<6} layer {self.layer}, guides {self.guides}, {self.n_real} real parameters, first guess: {guess}"


# Chip ----------------------------------------------------------------------------------------------------------------


@ascii_aliases(set_points="φ", design_wavelength="λ0")
class PhotonicChip(Chip):
    """Chip described by layers of components.

    Args:
        n_inputs: Number of input waveguides (one per telescope).
        layers: List of layers; a layer is a list of components acting on separate waveguides.
        λ0: Design wavelength.
        φ: Set points of the phase shifters, in the order of the layers (zeros by default).
        kernels: Matrix of the processed outputs: ``kernels @ output intensities`` (none by default).
        output_labels, kernel_labels: Names of the outputs and of the processed outputs.
        name: Readable name.
        bright_shifters, kernel_shifters: Indices of the shifters that send the light to the bright output and of
            those that balance the dark outputs, for the trial-and-error calibration
            (:func:`phise.modules.calibration.calibrate_gen`); none by default.
    """

    def __init__(
        self,
        n_inputs: int,
        layers: list,
        λ0: u.Quantity,
        φ: u.Quantity | None = None,
        *,
        kernels=None,
        output_labels: list[str] | None = None,
        kernel_labels: list[str] | None = None,
        name: str = "Photonic chip",
        bright_shifters: list[int] | None = None,
        kernel_shifters: list[int] | None = None,
        **removed,
    ):
        _reject_removed(removed, "PhotonicChip")
        self._parent_interferometer = None
        self.nb_inputs = n_inputs
        self.layers = layers
        self.n_shifters = sum(len(c.guides) for layer in layers for c in layer if isinstance(c, PhaseShifters))
        self.λ0 = quantity(λ0, u.m, "λ0", positive=True)
        self.φ = np.zeros(self.n_shifters) * u.nm if φ is None else φ
        self._name_crosstalk()
        self.nb_raw_outputs = self.matrix(self.λ0).shape[0]
        self.kernels = np.zeros((0, self.nb_raw_outputs)) if kernels is None else np.asarray(kernels, dtype=float)
        self.nb_processed_outputs = self.kernels.shape[0]
        self._raw_output_labels = output_labels or [f"Output {i + 1}" for i in range(self.nb_raw_outputs)]
        self._processed_output_labels = kernel_labels or [f"Kernel {i + 1}" for i in range(self.nb_processed_outputs)]
        self.name = name
        self._bright_shifters = None if bright_shifters is None else list(bright_shifters)
        self._kernel_shifters = None if kernel_shifters is None else list(kernel_shifters)
        self._check_energy()

    def __repr__(self) -> str:
        return f'{type(self).__name__} "{self.name}": {self.nb_inputs} inputs, {self.nb_raw_outputs} outputs'

    def _name_crosstalk(self) -> None:
        """Give the unnamed crosstalk matrices the names ``C0``, ``C1``… in the order of the layers."""
        crosstalks = [c for layer in self.layers for c in layer if isinstance(c, Crosstalk)]
        for k, component in enumerate(crosstalks):
            if component.name is None:
                component.name = f"C{k}"

    def to_dict(self) -> dict:
        """Description of the chip: parameters and layers (see :mod:`phise.io`)."""
        return {
            "n_inputs": self.nb_inputs,
            "layers": [[component.to_dict() for component in layer] for layer in self.layers],
            "λ0": self.λ0,
            "φ": self.φ,
            "kernels": self.kernels,
            "output_labels": self._raw_output_labels,
            "kernel_labels": self._processed_output_labels,
            "name": self.name,
            "bright_shifters": self._bright_shifters,
            "kernel_shifters": self._kernel_shifters,
        }

    @classmethod
    def from_dict(cls, data: dict) -> PhotonicChip:
        """Chip described by the output of :meth:`to_dict` (quantities and arrays already decoded).

        Files written before the removal of ``σ`` are read when their errors are all zero.
        """
        σ = data.get("σ")
        if σ is not None and np.any(np.asarray(_metres(σ)) != 0):
            _reject_removed({"σ": σ}, "PhotonicChip.from_dict")
        builders = {
            "combiner": lambda d: Combiner(d["matrix"], tuple(d["guides"]), d["chromatic"], d.get("name")),
            "crosstalk": lambda d: Crosstalk(d["matrix"], tuple(d["guides"]), d["name"], d["free"]),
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
            kernels=np.asarray(data["kernels"]),
            output_labels=data["output_labels"],
            kernel_labels=data["kernel_labels"],
            name=data["name"],
            bright_shifters=data.get("bright_shifters"),
            kernel_shifters=data.get("kernel_shifters"),
        )

    @property
    def φ(self) -> u.Quantity:
        """Set points of the phase shifters (optical paths)."""
        return self._φ

    @φ.setter
    def φ(self, φ: u.Quantity):
        self._φ = quantity(φ, u.m, "φ", shape=(self.n_shifters,))

    @property
    def parent_interferometer(self):
        return self._parent_interferometer

    @property
    def bright_shifters_indices(self) -> list[int]:
        """Shifters that send the light to the bright output (trial-and-error calibration)."""
        if self._bright_shifters is None:
            raise AttributeError(f"{self.name!r} does not define bright_shifters")
        return self._bright_shifters

    @property
    def kernel_shifters_indices(self) -> list[int]:
        """Shifters that balance the dark outputs (trial-and-error calibration)."""
        if self._kernel_shifters is None:
            raise AttributeError(f"{self.name!r} does not define kernel_shifters")
        return self._kernel_shifters

    @property
    def input_attenuation(self) -> np.ndarray:
        """Amplitude factor of each input: the diagonal of the matrix named ``A`` of the presets.

        Setting it changes that matrix; the obstruction calibration (``calibrate_obs``) masks inputs with it.
        """
        return np.real(np.diag(self._attenuation().base)).copy()

    @input_attenuation.setter
    def input_attenuation(self, values) -> None:
        values = np.asarray(values, dtype=np.complex128)
        if values.shape != (self.nb_inputs,):
            raise ValueError(f"input_attenuation needs {self.nb_inputs} values, not {values.shape}")
        self._attenuation().base = np.diag(values)

    def _attenuation(self) -> Combiner:
        """The attenuation matrix ``A`` of the inputs."""
        for layer in self.layers:
            for c in layer:
                if isinstance(c, Combiner) and c.name == "A" and c.guides == tuple(range(self.nb_inputs)):
                    return c
        raise AttributeError(f"{self.name!r} has no input attenuation (a combiner named 'A' on every input)")

    def matrix(self, λ: u.Quantity, φ: u.Quantity | None = None) -> np.ndarray:
        """Transfer matrix of the chip at ``λ``, shape ``(n_outputs, n_inputs)``."""
        λ_m, λ0_m = _metres(λ), _metres(self.λ0)
        opd = _metres(self.φ if φ is None else φ)
        total = np.eye(self.nb_inputs, dtype=np.complex128)
        used = 0
        for layer in self.layers:
            layer_matrix, used = _layer_matrix(layer, total.shape[0], λ_m, λ0_m, opd, used)
            total = layer_matrix @ total
        return total

    def get_output_fields(self, ψ: np.ndarray, λ: u.Quantity, φ: u.Quantity | None = None) -> np.ndarray:
        """Complex output fields for the input fields ``ψ`` at wavelength ``λ``."""
        return self.matrix(λ, φ) @ np.asarray(ψ, dtype=np.complex128)

    def process_outputs(self, raw_outs: np.ndarray) -> np.ndarray:
        """Processed outputs (kernels) from the output intensities."""
        return self.kernels @ np.asarray(raw_outs, dtype=float)

    def plot_output_phase(
        self, λ: u.Quantity, ψ: np.ndarray | None = None, plot: bool = True, n_cols: int | None = None, ref_input1=True
    ):
        """Phasor of each input on each output: one polar diagram per output (thesis, chapter 2).

        Args:
            λ: Wavelength.
            ψ: Input fields (0.5 on every input by default); each input is propagated alone.
            plot: ``True`` returns the figure, ``False`` the PNG image as bytes.
            n_cols: Number of columns of the grid (one row by default).
            ref_input1: Take the phase of input 1 on the first output as the reference (0°).
        """
        import matplotlib.pyplot as plt

        ψ = np.full(self.nb_inputs, 0.5 + 0j) if ψ is None else np.asarray(ψ, dtype=np.complex128)
        phasors = self.matrix(λ) * ψ[None, :]  # phasors[o, i]: field of input i on output o
        if ref_input1:
            phasors = phasors * np.exp(-1j * np.angle(phasors[0, 0]))
        columns: int = self.nb_raw_outputs if n_cols is None else n_cols
        rows = int(np.ceil(self.nb_raw_outputs / columns))
        fig, axs = plt.subplots(rows, columns, figsize=(4 * columns, 4 * rows), subplot_kw={"projection": "polar"})
        axs = np.atleast_1d(axs).ravel()
        largest = np.abs(phasors).max()
        colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        for o, ax in enumerate(axs):
            if o >= self.nb_raw_outputs:
                ax.axis("off")
                continue
            for i, value in enumerate(phasors[o]):
                colour = colours[i % len(colours)]
                ax.annotate(
                    "",
                    xy=(np.angle(value), np.abs(value)),
                    xytext=(0, 0),
                    arrowprops=dict(arrowstyle="->", color=colour),
                )
                ax.scatter(np.angle(value), np.abs(value), color=colour, s=20, label=f"Input {i + 1}")
            ax.set_title(f"{self._raw_output_labels[o]} output")
            ax.set_ylim(0, 1.1 * largest)
        axs[0].legend(loc="upper right", bbox_to_anchor=(1.1, 1.1), fontsize="small")
        if not plot:
            from io import BytesIO

            buffer = BytesIO()
            fig.savefig(buffer, format="png")
            plt.close(fig)
            return buffer.getvalue()
        return fig

    # Matrix model ----------------------------------------------------------------------------------------------------

    def equation(self) -> str:
        """The transfer matrix as a product of layers, from the outputs to the inputs.

        For the N4x4-T8: ``E_out = C_out · M · P(φ) · C_in · D · A · E_in``. Fixed combiners are ``M`` (numbered when
        there are several layers of them) unless they have a name, crosstalk matrices have their name, shifters are
        ``P(φ)`` (numbered when there are several layers), delays ``D``, splitters ``S`` and permutations ``Π``.
        """
        n_combiners = sum(1 for layer in self.layers if _layer_kind(layer) == "combiner" and not _names(layer))
        n_shifters = sum(1 for layer in self.layers if _layer_kind(layer) == "shifters")
        symbols, k_combiner, k_shifters = [], 0, 0
        for layer in self.layers:
            kind = _layer_kind(layer)
            named = _names(layer)
            if named:
                symbols.append(" ⊕ ".join(named) if len(named) > 1 else named[0])
            elif kind == "combiner":
                k_combiner += 1
                symbols.append(f"M{k_combiner}" if n_combiners > 1 else "M")
            elif kind == "shifters":
                k_shifters += 1
                symbols.append(f"P{k_shifters}(φ)" if n_shifters > 1 else "P(φ)")
            else:
                symbols.append({"delays": "D", "splitter": "S", "permutation": "Π"}[kind])
        return "E_out = " + " · ".join(reversed(symbols)) + " · E_in"

    def free_parameters(self) -> list[FreeMatrix]:
        """The crosstalk matrices that can be drawn or fitted, with their current value (the first guess)."""
        return [
            FreeMatrix(str(c.name), k, c.guides, c.base.copy())
            for k, layer in enumerate(self.layers)
            for c in layer
            if isinstance(c, Crosstalk) and c.free
        ]

    def crosstalk(self) -> dict[str, np.ndarray]:
        """Every crosstalk matrix of the chip by name (free or not)."""
        return {str(c.name): c.base.copy() for layer in self.layers for c in layer if isinstance(c, Crosstalk)}

    def with_crosstalk(self, ε: float, ε_diag: float | None = None, seed=None) -> PhotonicChip:
        """Copy of the chip whose free crosstalk matrices are drawn with :func:`draw_crosstalk`, in layer order."""
        rng = np.random.default_rng(seed)
        chip = self._detached_copy()
        for layer in chip.layers:
            for component in layer:
                if isinstance(component, Crosstalk) and component.free:
                    component.base = draw_crosstalk(len(component.guides), ε, ε_diag, rng)
        return chip

    def with_matrices(self, matrices: dict[str, np.ndarray]) -> PhotonicChip:
        """Copy of the chip with the crosstalk matrices named in ``matrices`` replaced."""
        chip = self._detached_copy()
        known = chip.crosstalk()
        for name in matrices:
            if name not in known:
                raise KeyError(f"{self.name!r} has no crosstalk matrix named {name!r} (it has {', '.join(known)})")
        for layer in chip.layers:
            for component in layer:
                if isinstance(component, Crosstalk) and component.name in matrices:
                    matrix = np.asarray(matrices[component.name], dtype=np.complex128)
                    if matrix.shape != component.base.shape:
                        raise ValueError(f"{component.name} must have shape {component.base.shape}, not {matrix.shape}")
                    component.base = matrix
        return chip

    def _detached_copy(self) -> PhotonicChip:
        """Deep copy of the chip without its interferometer."""
        parent, self._parent_interferometer = self._parent_interferometer, None
        try:
            return copy.deepcopy(self)
        finally:
            self._parent_interferometer = parent

    def _check_energy(self) -> None:
        """Warn when the chip amplifies light: a passive chip has singular values at most 1."""
        largest = np.linalg.svd(self.matrix(self.λ0), compute_uv=False).max()
        if largest > 1 + 1e-6:
            warnings.warn(
                f"the transfer matrix of {self.name!r} amplifies light (largest singular value {largest:.4f})",
                UserWarning,
                stacklevel=3,
            )


def _names(layer) -> list[str]:
    """Names of the named matrices (crosstalk, attenuation…) of a layer."""
    return [c.name for c in layer if isinstance(c, Combiner) and c.name is not None]


def _layer_kind(layer) -> str:
    """Kind of a layer, for :meth:`PhotonicChip.equation`."""
    if any(isinstance(c, Splitter) for c in layer):
        return "splitter"
    if any(isinstance(c, Permutation) for c in layer):
        return "permutation"
    if any(isinstance(c, PhaseShifters) for c in layer):
        return "shifters"
    if all(isinstance(c, Delays) for c in layer):
        return "delays"
    return "combiner"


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
    return [[Combiner(np.diag(attenuation), guides, name="A")], [Delays(opd, guides)]]


def _draw_if_asked(chip: PhotonicChip, ε: float | None, ε_diag: float | None, seed: Seed) -> PhotonicChip:
    """The chip with its free crosstalk drawn at level ``ε``, or unchanged when ``ε`` is ``None`` or zero."""
    if not ε and not ε_diag:
        return chip
    return chip.with_crosstalk(ε or 0.0, ε_diag, seed)


@keyword_aliases(**PRESET_ALIASES)
def superkn(
    φ: u.Quantity | None = None,
    *,
    λ0: u.Quantity = 1.55 * u.um,
    output_order=None,
    input_attenuation=None,
    input_opd: u.Quantity | None = None,
    ε: float | None = None,
    ε_diag: float | None = None,
    seed: Seed = 0,
    name: str = "SuperKN",
    chromatic: str = "phase-scaling",
    **removed,
) -> PhotonicChip:
    """Four-input kernel nuller with 14 phase shifters, 7 outputs and 3 kernels (thesis, chapter 2).

    Two layers of 2x2 nullers bring the starlight to the bright output; the three dark outputs are split and
    recombined in quadrature by cross recombiners into three pairs of conjugate outputs, whose differences are the
    kernels. ``chromatic`` is the chromatic model of the combiners (see :class:`Combiner`): ``"phase-scaling"``
    reproduces version 0.1, ``"unitary"`` conserves energy at every wavelength.

    Crosstalk: ``C0`` at the entrance (4 guides), then one after each of the three layers of shifters (``C1``, ``C2``
    on 4 guides, ``C3`` on the 7 guides), identities unless ``ε`` (and ``ε_diag``) is given, drawn from ``seed``.
    """
    _reject_removed(removed, "superkn")
    four, seven = (0, 1, 2, 3), tuple(range(7))
    layers = _input_conditioning(4, input_attenuation, input_opd) + [
        [Crosstalk(guides=four)],
        [PhaseShifters(four)],
        [Crosstalk(guides=four)],
        [Combiner(NULLER_2X2, (0, 1), chromatic), Combiner(NULLER_2X2, (2, 3), chromatic)],
        [PhaseShifters(four)],
        [Crosstalk(guides=four)],
        [Combiner(NULLER_2X2, (0, 2), chromatic), Combiner(NULLER_2X2, (1, 3), chromatic)],
        [Permutation((0, 2, 1, 3))],
        [Splitter(1), Splitter(2), Splitter(3)],
        [PhaseShifters((1, 2, 3, 4, 5, 6))],
        [Crosstalk(guides=seven)],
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
    chip = PhotonicChip(
        4,
        layers,
        λ0,
        φ,
        kernels=kernels,
        output_labels=labels,
        kernel_labels=["Kernel 1", "Kernel 2", "Kernel 3"],
        name=name,
        bright_shifters=[0, 1, 2, 3, 4, 6],
        kernel_shifters=[5, 7, 8, 9, 10, 11, 12, 13],
    )
    return _draw_if_asked(chip, ε, ε_diag, seed)


@keyword_aliases(**PRESET_ALIASES)
def n4x4_t8(
    φ: u.Quantity | None = None,
    *,
    λ0: u.Quantity = 1.55 * u.um,
    input_attenuation=None,
    input_opd: u.Quantity | None = None,
    crosstalk_in: np.ndarray | None = CROSSTALK_IN_T8,
    crosstalk_out: np.ndarray | None = CROSSTALK_OUT_T8,
    ε: float | None = None,
    ε_diag: float | None = None,
    seed: Seed = 0,
    name: str = "N4x4-T8",
    **removed,
) -> PhotonicChip:
    """4x4 MMI kernel nuller with 4 input phase shifters and the crosstalk measured on the PHOBos bench.

    ``E_out = C_out · M · P(φ) · C_in · D · A · E_in`` (thesis, chapter 2; 4x4 MMI paper). ``C_out`` follows the
    MMI, as in the paper; it is equivalent to a crosstalk right after the shifters (``C_out M = M (M⁻¹ C_out M)``).
    ``crosstalk_in=None`` or ``crosstalk_out=None`` gives the identity (first guess of a fit); with ``ε``, both
    matrices are drawn from ``seed`` instead of the measured ones. As in version 0.1, the shifter phases are evaluated
    at the design wavelength (no chromatic response). Outputs: bright, two dark outputs in phase quadrature and the
    double-Bracewell null; the kernel is the difference of the two quadrature outputs, ``K = I_D1 - I_D2``.
    """
    _reject_removed(removed, "n4x4_t8")
    guides = (0, 1, 2, 3)
    layers = _input_conditioning(4, input_attenuation, input_opd) + [
        [Crosstalk(crosstalk_in, guides, name="C_in")],
        [PhaseShifters(guides, chromatic=False)],
        [Combiner(MMI_4X4, guides)],
        [Crosstalk(crosstalk_out, guides, name="C_out")],
    ]
    labels = ["Bright", "Dark 1", "Dark 2", "Null"]
    chip = PhotonicChip(
        4, layers, λ0, φ, kernels=[[0, 1, -1, 0]], output_labels=labels, kernel_labels=["Kernel"], name=name
    )
    return _draw_if_asked(chip, ε, ε_diag, seed)


@keyword_aliases(**PRESET_ALIASES)
def n4x4_t8_ideal(
    φ=None,
    *,
    λ0: u.Quantity = 1.55 * u.um,
    input_attenuation=None,
    input_opd=None,
    name: str = "N4x4-T8 ideal",
    **removed,
) -> PhotonicChip:
    """The N4x4-T8 chip without crosstalk (identities)."""
    _reject_removed(removed, "n4x4_t8_ideal")
    return n4x4_t8(
        φ,
        λ0=λ0,
        input_attenuation=input_attenuation,
        input_opd=input_opd,
        crosstalk_in=None,
        crosstalk_out=None,
        name=name,
    )


@keyword_aliases(**PRESET_ALIASES)
def bracewell(
    φ=None,
    *,
    λ0: u.Quantity = 1.55 * u.um,
    ε: float | None = None,
    ε_diag: float | None = None,
    seed: Seed = 0,
    name: str = "Bracewell nuller",
    **removed,
) -> PhotonicChip:
    """Two-input Bracewell nuller (Bracewell 1978): one shifter per input, then a 2x2 nuller.

    Outputs: bright, dark; the kernel-free dark output transmits ``sin²(π B θ / λ)`` of an off-axis source.
    Crosstalk ``C0`` at the entrance and ``C1`` after the shifters (identities unless ``ε`` is given).
    """
    _reject_removed(removed, "bracewell")
    layers = [
        [Crosstalk(guides=(0, 1))],
        [PhaseShifters((0, 1))],
        [Crosstalk(guides=(0, 1))],
        [Combiner(NULLER_2X2, (0, 1))],
    ]
    chip = PhotonicChip(2, layers, λ0, φ, output_labels=["Bright", "Dark"], name=name)
    return _draw_if_asked(chip, ε, ε_diag, seed)


@keyword_aliases(**PRESET_ALIASES)
def double_bracewell(
    φ=None,
    *,
    λ0: u.Quantity = 1.55 * u.um,
    ε: float | None = None,
    ε_diag: float | None = None,
    seed: Seed = 0,
    name: str = "Double Bracewell",
    **removed,
) -> PhotonicChip:
    """Four-input double Bracewell nuller (Angel & Woolf 1997).

    Inputs 1 and 4, then 2 and 3, are combined in phase; the two sums are then combined in opposition. Outputs:
    bright, null ``|(E1 + E4) - (E2 + E3)|² / 4``, and the two dark outputs of the first stage. Crosstalk ``C0`` at
    the entrance and ``C1`` after the shifters (identities unless ``ε`` is given).
    """
    _reject_removed(removed, "double_bracewell")
    four = (0, 1, 2, 3)
    layers = [
        [Crosstalk(guides=four)],
        [PhaseShifters(four)],
        [Crosstalk(guides=four)],
        [Combiner(NULLER_2X2, (0, 3)), Combiner(NULLER_2X2, (1, 2))],
        [Combiner(NULLER_2X2, (0, 1))],
        [Permutation((0, 1, 3, 2))],
    ]
    labels = ["Bright", "Null", "Dark 1-4", "Dark 2-3"]
    chip = PhotonicChip(4, layers, λ0, φ, output_labels=labels, name=name)
    return _draw_if_asked(chip, ε, ε_diag, seed)


@keyword_aliases(**PRESET_ALIASES)
def mmi_kernel_nuller(
    φ=None,
    *,
    λ0: u.Quantity = 1.55 * u.um,
    ε: float | None = None,
    ε_diag: float | None = None,
    seed: Seed = 0,
    name: str = "4x4 MMI kernel nuller",
    **removed,
) -> PhotonicChip:
    """Four-input kernel nuller made of one 4x4 MMI with four input phase shifters (thesis, chapter 2).

    Outputs: bright, two conjugate outputs in quadrature, a double-Bracewell output; one kernel, the difference of
    the conjugate outputs. Crosstalk ``C0`` at the entrance and ``C1`` after the shifters (identities unless ``ε``
    is given).
    """
    _reject_removed(removed, "mmi_kernel_nuller")
    four = (0, 1, 2, 3)
    layers = [
        [Crosstalk(guides=four)],
        [PhaseShifters(four)],
        [Crosstalk(guides=four)],
        [Combiner(MMI_4X4, four)],
    ]
    labels = ["Bright", "Dark 1", "Dark 2", "Double Bracewell"]
    chip = PhotonicChip(
        4, layers, λ0, φ, kernels=[[0, 1, -1, 0]], output_labels=labels, kernel_labels=["Kernel"], name=name
    )
    return _draw_if_asked(chip, ε, ε_diag, seed)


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
