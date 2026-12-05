from typing import Any

import astropy.units as u
import matplotlib.pyplot as plt
import numba as nb
import numpy as np
import scipy.optimize

try:
    plt.rcParams["image.origin"] = "lower"
except Exception:
    pass
from io import BytesIO

from ...aliases import ascii_aliases
from ...modules import phase
from ..chip import Chip


@ascii_aliases(set_points="φ", manufacturing_errors="σ", design_wavelength="λ0")
class SuperKN(Chip):
    """Kernel nuller representation for 4 telescopes.

    Args:
        φ (u.Quantity): (14,) array of applied OPDs (length units).
        σ (u.Quantity): (14,) array of intrinsic OPD errors.
        λ0 (u.Quantity): Reference wavelength at which matrices are defined.
        output_order (np.ndarray[int] | None): Output ordering (6 elements)
            defining output pairs.
        input_attenuation (np.ndarray[float] | None): Attenuations on the
            4 optical inputs.
        input_opd (u.Quantity | None): Relative OPDs applied to the 4 inputs.
        name (str): Descriptive name.
    """

    __slots__ = (
        "_parent_interferometer",
        "_φ",
        "_σ",
        "_λ0",
        "_output_order",
        "_input_attenuation",
        "_input_opd",
        "_name",
        "_raw_output_labels",
        "_processed_output_labels",
        "nb_raw_outputs",
        "nb_processed_outputs",
    )

    def __init__(
        self,
        φ: u.Quantity,
        σ: u.Quantity,
        λ0: u.Quantity,
        output_order: np.ndarray[int] = None,
        input_attenuation: np.ndarray[float] = None,
        input_opd: np.ndarray[u.Quantity] = None,
        name: str = "Unnamed Kernel-Nuller",
    ):

        self._raw_output_labels = ["Bright", "Dark 1", "Dark 2", "Dark 3", "Dark 4", "Dark 5", "Dark 6"]
        self._processed_output_labels = ["Kernel 1", "Kernel 2", "Kernel 3"]

        self.nb_inputs = 4
        self.nb_raw_outputs = 7
        self.nb_processed_outputs = 3

        self._parent_interferometer = None
        self.φ = φ
        self.σ = σ
        self.λ0 = λ0
        self.output_order = output_order if output_order is not None else np.array([0, 1, 2, 3, 4, 5, 6])
        self.input_attenuation = input_attenuation if input_attenuation is not None else np.array([1.0, 1.0, 1.0, 1.0])
        self.input_opd = input_opd if input_opd is not None else np.zeros(4) * u.m
        self.name = name

        super().__init__()

    # ==========================================================================
    # Attributes
    # ==========================================================================

    # Phase shifters ----------------------------------------------------------

    @property
    def φ(self):
        """Applied OPD/phase per nuller element.

        Returns:
            u.Quantity: Shape (14,) in length units (e.g., meters).
        """
        return self._φ

    @φ.setter
    def φ(self, φ: np.ndarray[u.Quantity]):
        """Set applied OPDs.

        Args:
            φ (u.Quantity): Shape (14,) in a length unit.

        Raises:
            ValueError: If not a Quantity, not in length units, wrong shape,
                or contains negative values.
        """
        if type(φ) != u.Quantity:
            raise ValueError("φ must be a Quantity")
        try:
            φ.to(u.m)
        except u.UnitConversionError:
            raise ValueError("φ must be in a distance unit")
        if φ.shape != (14,):
            raise ValueError("φ must have a shape of (14,)")
        if np.any(φ < 0):
            raise ValueError("φ must be positive")
        self._φ = φ

    # Perturbations -----------------------------------------------------------

    @property
    def σ(self):
        """Intrinsic OPD errors of the nuller.

        Returns:
            u.Quantity: Shape (14,) in same unit as ``φ``.
        """
        return self._σ

    @σ.setter
    def σ(self, σ: np.ndarray[u.Quantity]):
        """Set intrinsic OPD errors.

        Args:
            σ (u.Quantity): Shape (14,) in a length unit.

        Raises:
            ValueError: If not a Quantity, not in length units, or wrong shape.
        """
        if type(σ) != u.Quantity:
            raise ValueError("σ must be a Quantity")
        try:
            σ.to(u.m)
        except u.UnitConversionError:
            raise ValueError("σ must be in a distance unit")
        if σ.shape != (14,):
            raise ValueError("σ must have a shape of (14,)")
        self._σ = σ

    # Design wavelength -------------------------------------------------------

    @property
    def λ0(self):
        """Reference wavelength of the model.

        Returns:
            u.Quantity: Reference wavelength (e.g., meters).
        """
        return self._λ0

    @λ0.setter
    def λ0(self, λ0: u.Quantity):
        """Set reference wavelength.

        Args:
            λ0 (u.Quantity): Wavelength in a convertible length unit.

        Raises:
            TypeError: If not an ``astropy.units.Quantity``.
            ValueError: If not convertible to a length unit.
        """
        if not isinstance(λ0, u.Quantity):
            raise TypeError("λ0 must be an astropy Quantity")
        try:
            λ0 = λ0.to(u.m)
        except u.UnitConversionError:
            raise ValueError("λ0 must be in a distance unit")
        self._λ0 = λ0

    # Output ordering ---------------------------------------------------------

    @property
    def output_order(self):
        """Output order of the nuller.

        Returns:
            np.ndarray[int]: Length-6 array describing the output order and
                pair structure.
        """
        return self._output_order

    @output_order.setter
    def output_order(self, output_order: np.ndarray[int]):
        """Set output order.

        Args:
            output_order (np.ndarray[int]): Permutation of [0..5] with valid
                pair structure.

        Raises:
            ValueError: If not an integer array, wrong shape, not a permutation
                of 0..5, or invalid pair configuration.
        """
        try:
            output_order = np.array(output_order, dtype=int)
        except:
            raise ValueError(f"output_order must be an array of integers, not {type(output_order)}")
        if output_order.shape != (self.nb_raw_outputs,):
            raise ValueError(f"output_order must have a shape of ({self.nb_raw_outputs},), not {output_order.shape}")
        if not np.all(np.sort(output_order) == np.arange(self.nb_raw_outputs)):
            raise ValueError(
                f"output_order must contain all the integers from 0 to {self.nb_raw_outputs - 1}, not {output_order}"
            )

        # Specitifc criteria for valid output pairs
        if (
            output_order[1] - output_order[2] not in [-1, 1]
            or output_order[3] - output_order[4] not in [-1, 1]
            or output_order[5] - output_order[6] not in [-1, 1]
        ):
            raise ValueError(f"output_order contain an invalid configuration of output pairs. Found {output_order}")

        self._output_order = output_order

    def rebind_outputs(self, λ):
        """Find how the outputs are wired and restore their design order.

        Each output is characterised by its intensities for a set of probe inputs: every pair of inputs lit
        together, in phase and in quadrature. The same probes are sent through the ideal design (no error, set
        points at zero, design order). Each output is matched to the design output with the closest signature
        (assignment by the Hungarian algorithm), which gives the wiring; ``output_order`` is then set so that the
        outputs come back in the design order: bright, then the three pairs of conjugate darks.

        Args:
            λ (u.Quantity): Observation wavelength.

        Returns:
            None: Updates ``self.output_order`` in place.
        """
        design = SuperKN(φ=np.zeros(14) * u.nm, σ=np.zeros(14) * u.nm, λ0=self.λ0)
        measured = _probe_signatures(self, λ)
        expected = _probe_signatures(design, λ)
        cost = np.linalg.norm(measured[:, None, :] - expected[None, :, :], axis=-1)
        positions, design_outputs = scipy.optimize.linear_sum_assignment(cost)
        order = np.empty(self.nb_raw_outputs, dtype=int)
        order[design_outputs] = self.output_order[positions]
        self.output_order = order

    # Input properties --------------------------------------------------------

    @property
    def input_attenuation(self):
        """Input attenuations.

        Returns:
            np.ndarray[float]: Length-4 multiplicative attenuation factors.
        """
        return self._input_attenuation

    @input_attenuation.setter
    def input_attenuation(self, input_attenuation: np.ndarray[float]):
        """Set input attenuations.

        Args:
            input_attenuation (np.ndarray[float]): Length-4 attenuation factors.

        Raises:
            ValueError: If not convertible to float array or wrong shape.
        """
        try:
            input_attenuation = np.array(input_attenuation, dtype=float)
        except:
            raise ValueError(f"input_attenuation must be an array of floats, not {type(input_attenuation)}")
        if input_attenuation.shape != (4,):
            raise ValueError(f"input_attenuation must have a shape of (4,), not {input_attenuation.shape}")
        self._input_attenuation = input_attenuation

    @property
    def input_opd(self):
        """Relative OPD applied on each input.

        Returns:
            u.Quantity: Shape (4,) in length units.
        """
        return self._input_opd

    @input_opd.setter
    def input_opd(self, input_opd: np.ndarray[u.Quantity]):
        """Set input OPDs.

        Args:
            input_opd (u.Quantity): Shape (4,) in a length unit.

        Raises:
            ValueError: If not a Quantity, not in length units, or wrong shape.
        """
        if type(input_opd) != u.Quantity:
            raise ValueError("input_opd must be a Quantity")
        try:
            input_opd.to(u.m)
        except u.UnitConversionError:
            raise ValueError("input_opd must be in a distance unit")
        if input_opd.shape != (4,):
            raise ValueError("input_opd must have a shape of (4,)")
        self._input_opd = input_opd

    # Name --------------------------------------------------------------------

    @property
    def name(self):
        """Descriptive instance name.

        Returns:
            str: Kernel nuller name.
        """
        return self._name

    @name.setter
    def name(self, name: str):
        """Set instance name.

        Args:
            name (str): Readable name.

        Raises:
            ValueError: If not a string.
        """
        if not isinstance(name, str):
            raise ValueError("name must be a string")
        self._name = name

    def __str__(self) -> str:
        res = f'Kernel-Nuller "{self.name}"\n'
        res += f"  φ: [{', '.join([f'{i:.2g}' for i in self.φ.value])}] {self.φ.unit}\n"
        res += f"  σ: [{', '.join([f'{i:.2g}' for i in self.σ.value])}] {self.σ.unit}\n"
        res += f"  Output order: [{', '.join([f'{i}' for i in self.output_order])}]\n"
        res += f"  Input attenuation: [{', '.join([f'{i:.2g}' for i in self.input_attenuation])}]\n"
        res += f"  Input OPD: [{', '.join([f'{i:.2g}' for i in self.input_opd.value])}] {self.input_opd.unit}"
        return res

    def __repr__(self) -> str:
        return self.__str__()

    # Parent interferometer ---------------------------------------------------

    @property
    def parent_interferometer(self):
        """Parent interferometer associated with this kernel nuller.

        Read-only property set during association with an Interferometer object.
        """
        return self._parent_interferometer

    @parent_interferometer.setter
    def parent_interferometer(self, parent_interferometer):
        """Setter is disabled; ``parent_interferometer`` is read-only.

        Raises:
            ValueError: Always raised; property is read-only.
        """
        raise ValueError("parent_interferometer is read-only")

    @property
    def bright_shifters_indices(self) -> list[int]:
        """Indices of shifters primarily controlling bright outputs."""
        return [0, 1, 2, 3, 4, 6]

    @property
    def kernel_shifters_indices(self) -> list[int]:
        """Indices of shifters primarily controlling kernel null depths."""
        return [5, 7, 8, 9, 10, 11, 12, 13]

    # ==========================================================================
    # Methods
    # ==========================================================================

    # Wave propagation --------------------------------------------------------

    @property
    def get_output_fields_jit(self):
        """Return the @njit function for computing SuperKN output fields."""
        return get_output_fields_jit

    @property
    def process_outputs_jit(self):
        """Return the @njit function for processing SuperKN outputs."""
        return process_outputs_jit

    def get_output_fields(
        self, ψ: np.ndarray[complex], λ: u.Quantity, φ: u.Quantity | None = None, σ: u.Quantity | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """
        Propagate input fields through the kernel nuller.
        Args:
            ψ (np.ndarray[complex]): Input complex fields for the 4 channels (shape (4,)).
            λ (u.Quantity): Wavelength for propagation.
            φ (Optional[u.Quantity]): Override for phase shifters OPDs.
            σ (Optional[u.Quantity]): Override for intrinsic OPD errors.

        Returns:
            Tuple[np.ndarray, np.ndarray, np.ndarray, float]: Output complex
            fields (shape (7,)).
        """
        if φ is None:
            φ_val = self.φ.to(λ.unit).value
        else:
            φ_val = φ.to(λ.unit).value

        if σ is None:
            σ_val = self.σ.to(λ.unit).value
        else:
            σ_val = σ.to(λ.unit).value

        λ0 = self.λ0.to(λ.unit).value
        ψ = ψ.copy()  # Safe copy
        ψ *= self.input_attenuation

        ψ *= np.exp(-1j * 2 * np.pi * self.input_opd.to(λ.unit).value / λ.value)
        return get_output_fields_jit(ψ=ψ, φ=φ_val, σ=σ_val, λ=λ.value, λ0=λ0, output_order=self.output_order)

    def expected_outputs(self, ψ: np.ndarray[complex]) -> tuple[float, np.ndarray[float], np.ndarray[float]]:
        """
        Compute expected outputs from input fields using analytical model.

        Args:
            ψ (np.ndarray[complex]): Input complex fields for the 4 channels (shape (4,)).

        Returns:
            tuple:
                - bright (float): Bright output intensity.
                - darks (np.ndarray[float]): Dark outputs intensities (shape (6,)).
                - kernels (np.ndarray[float]): Kernel outputs intensities (shape (3,)).
        """
        return expected_outputs_jit(ψ)

    def process_outputs(self, out: np.ndarray[float]) -> np.ndarray[float]:
        """
        Compute processed kernel outputs from raw output intensities.
        Args:
            out (np.ndarray[float]): Raw output intensities (shape (7,)).
        Returns:
            np.ndarray[float]: Processed kernel outputs (shape (4,)).
        """
        return process_outputs_jit(out)

    # Plotting ----------------------------------------------------------------

    def plot_output_phase(
        self,
        λ: u.Quantity,
        ψ: np.ndarray | None = None,
        plot: bool = True,
        n_cols: int | None = None,
        ref_input1: bool = True,
    ) -> Any | None:
        """Plot output phases and amplitudes of the nuller.

        Computes output responses for each isolated input and plots the phase
        and amplitude of null, dark, and bright outputs on polar diagrams.

        Args:
            λ (u.Quantity): Wavelength for the simulation.
            ψ (Optional[np.ndarray]): Input complex amplitudes (default [0.5,...]).
            plot (bool): If ``True``, display the figure; if ``False``, return the image bytes.
            n_cols (Optional[int]): Number of columns for the plot grid. If None, all plots are on a single row.
            ref_input1 (bool): If ``True``, use Input 1 (Bright output) as global phase reference (set to 0°).
        """
        if ψ is None:
            ψ = np.array([0.5 + 0j, 0.5 + 0j, 0.5 + 0j, 0.5 + 0j])
        ψ1 = np.array([ψ[0], 0, 0, 0])
        ψ2 = np.array([0, ψ[1], 0, 0])
        ψ3 = np.array([0, 0, ψ[2], 0])
        ψ4 = np.array([0, 0, 0, ψ[3]])

        out1 = self.get_output_fields(ψ1, λ)
        out2 = self.get_output_fields(ψ2, λ)
        out3 = self.get_output_fields(ψ3, λ)
        out4 = self.get_output_fields(ψ4, λ)

        # Global Phase Reference: Input 1 (Bright)
        if ref_input1 and len(out1) > 0:
            ref_phase = np.angle(out1[0])
            phasor = np.exp(-1j * ref_phase)
            out1 = out1 * phasor
            out2 = out2 * phasor
            out3 = out3 * phasor
            out4 = out4 * phasor

        n_out = len(out1)
        outs = np.array([out1, out2, out3, out4])

        # Grid layout configuration
        if n_cols is None:
            n_cols = n_out

        n_rows = int(np.ceil(n_out / n_cols))

        fig, axs = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows), subplot_kw={"projection": "polar"})

        # Flatten for easy iteration
        if n_out == 1:
            axs = [axs]
        else:
            axs = np.atleast_1d(axs).flatten()

        m = np.max(np.abs(outs))

        for i in range(len(axs)):
            ax = axs[i]
            if i < n_out:
                colors = ["gold", "forestgreen", "red", "blue"]  # Adjusted for visibility
                for j, out in enumerate(outs):
                    val = out[i]
                    # Vector arrow
                    ax.annotate(
                        "",
                        xy=(np.angle(val), np.abs(val)),
                        xytext=(0, 0),
                        textcoords="data",
                        arrowprops=dict(arrowstyle="->", color=colors[j], lw=2.0, alpha=0.8),
                    )
                    # Marker (tip) - mainly for legend
                    ax.scatter(np.angle(val), np.abs(val), color=colors[j], label=f"Input {j + 1}", s=20, alpha=1.0)

                ax.set_title(f"{self._raw_output_labels[i]} output")
                ax.set_ylim(0, m * 1.1)
            else:
                ax.axis("off")

        # Legend positioning depends on layout
        if n_rows > 1:
            axs[0].legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize="small")
        else:
            axs[0].legend(loc="upper right", bbox_to_anchor=(1.1, 1.1), fontsize="small")

        if not plot:
            buffer = BytesIO()
            fig.savefig(buffer, format="png")
            plt.close(fig)
            return buffer.getvalue()
        return fig


# ==============================================================================
# Numba-accelerated functions
# ==============================================================================


@nb.njit(cache=True)
def get_output_fields_jit(
    ψ: np.ndarray[complex],
    φ: np.ndarray[float],
    σ: np.ndarray[float],
    λ: float,
    λ0: float,
    output_order: np.ndarray[int],
) -> tuple[np.ndarray[float], np.ndarray[float], np.ndarray[float], float]:
    """Simulate a 4-telescope Kernel Nuller propagation (numeric approach).

    Note: Does not account for input attenuation and OPD.

    Args:
        ψ (np.ndarray[complex]): Array of 4 input complex amplitudes.
        φ (np.ndarray[float]): Array of 14 injected OPDs (wavelength units).
        σ (np.ndarray[float]): Array of 14 intrinsic OPD errors (wavelength units).
        λ (float): Wavelength of the light.
        λ0 (float): Reference wavelength (wavelength units).
        output_order (np.ndarray[int]): Order of the outputs.

    Returns:
        tuple: (nulls, darks, bright)
            - nulls: Array of 3 null outputs (complex fields)
            - darks: Array of 6 dark outputs (complex fields)
            - bright: Bright output (complex field)
    """
    λ_ratio = λ0 / λ

    # 2x2 Nuller
    N = 1 / np.sqrt(2) * np.array([[1, 1], [1, -1]], dtype=np.complex128)

    # Adjust for wavelength
    Na = np.abs(N)
    Nφ = np.angle(N)
    N = Na * np.exp(1j * Nφ * λ_ratio)

    # 2x2 Cross-Recombiner
    θ: float = np.pi / 2
    R = (
        1
        / np.sqrt(2)
        * np.array(
            [[np.exp(1j * θ / 2), np.exp(-1j * θ / 2)], [np.exp(-1j * θ / 2), np.exp(1j * θ / 2)]], dtype=np.complex128
        )
    )

    # Adjust for wavelength
    Ra = np.abs(R)
    Rφ = np.angle(R)
    R = Ra * np.exp(1j * Rφ * λ_ratio)

    # Add first layer of perturbations & shifts
    Φ = φ + σ  # merge perturbations and shifts
    ψ0 = phase.shift_jit(ψ, Φ[:4], λ)

    # First layer of nullers
    ψtmp1 = N @ ψ0[:2]
    ψtmp2 = N @ ψ0[2:]
    ψ1 = np.empty(4, dtype=np.complex128)
    ψ1[0] = ψtmp1[0]
    ψ1[1] = ψtmp1[1]
    ψ1[2] = ψtmp2[0]
    ψ1[3] = ψtmp2[1]

    # Second layer of perturbations & shifts
    ψ1 = phase.shift_jit(ψ1, Φ[4:8], λ)

    # Second layer of nullers
    ψtmp1 = N @ np.array([ψ1[0], ψ1[2]])
    ψtmp2 = N @ np.array([ψ1[1], ψ1[3]])
    ψ2 = np.empty(4, dtype=np.complex128)
    ψ2[0] = ψtmp1[0]
    ψ2[1] = ψtmp1[1]
    ψ2[2] = ψtmp2[0]
    ψ2[3] = ψtmp2[1]

    # Splitters and final bright output
    ψb = ψ2[0]
    ψ3 = ψ2[1:].repeat(2) / np.sqrt(2)

    # Final perturbations & shifts
    ψ3 = phase.shift_jit(ψ3, Φ[8:], λ)

    # Final recombination
    ψtmp1 = R @ np.array([ψ3[0], ψ3[2]])
    ψtmp2 = R @ np.array([ψ3[1], ψ3[4]])
    ψtmp3 = R @ np.array([ψ3[3], ψ3[5]])

    ψout = np.empty(7, dtype=np.complex128)
    ψout[0] = ψb
    ψout[1] = ψtmp1[0]
    ψout[2] = ψtmp1[1]
    ψout[3] = ψtmp2[0]
    ψout[4] = ψtmp2[1]
    ψout[5] = ψtmp3[0]
    ψout[6] = ψtmp3[1]
    return ψout[output_order]


@nb.njit(cache=True)
def process_outputs_jit(out: np.ndarray[complex]) -> np.ndarray[float]:
    """Compute kernel outputs from dark outputs intensities.

    Args:
        darks (np.ndarray[complex]): Array of 6 dark outputs (complex fields).
    """
    k1 = out[1] - out[2]
    k2 = out[3] - out[4]
    k3 = out[5] - out[6]
    return np.array([k1, k2, k3], dtype=np.float64)


@nb.njit(cache=True)
def expected_outputs_jit(ψ: np.ndarray[complex]) -> tuple[float, np.ndarray[float], np.ndarray[float]]:
    """
    Compute expected outputs from input fields using analytical model (JIT compiled).

    Args:
        ψ (np.ndarray[complex]): Input complex fields for the 4 channels.

    Returns:
        tuple: (bright, darks, kernels)
    """
    # Bright output (constructive interference)
    # Factor 1/2 for amplitude (1/4 for intensity) relative to input sum
    S_b = 0.5 * (ψ[0] + ψ[1] + ψ[2] + ψ[3])
    bright = np.abs(S_b) ** 2

    # Dark outputs
    # Factor 1/4 for amplitude (1/16 for intensity)

    # Kernel 1
    # S1s: 0, pi/2, 3pi/2, pi
    S1_1 = 0.25 * (ψ[0] + 1j * ψ[1] - 1j * ψ[2] - ψ[3])
    # S2s: 0, 3pi/2, pi/2, pi
    S1_2 = 0.25 * (ψ[0] - 1j * ψ[1] + 1j * ψ[2] - ψ[3])

    # Kernel 2
    # S1s: 0, pi/2, pi, 3pi/2
    S2_1 = 0.25 * (ψ[0] + 1j * ψ[1] - ψ[2] - 1j * ψ[3])
    # S2s: 0, 3pi/2, pi, pi/2
    S2_2 = 0.25 * (ψ[0] - 1j * ψ[1] - ψ[2] + 1j * ψ[3])

    # Kernel 3
    # S1s: 0, pi, pi/2, 3pi/2
    S3_1 = 0.25 * (ψ[0] - ψ[1] + 1j * ψ[2] - 1j * ψ[3])
    # S2s: 0, pi, 3pi/2, pi/2
    S3_2 = 0.25 * (ψ[0] - ψ[1] - 1j * ψ[2] + 1j * ψ[3])

    darks = (
        np.array(
            [
                np.abs(S1_1) ** 2,
                np.abs(S1_2) ** 2,
                np.abs(S2_1) ** 2,
                np.abs(S2_2) ** 2,
                np.abs(S3_1) ** 2,
                np.abs(S3_2) ** 2,
            ]
        )
        * 2.0
    )

    kernels = np.array([darks[0] - darks[1], darks[2] - darks[3], darks[4] - darks[5]])

    return bright, darks, kernels


def _probe_signatures(chip, λ: u.Quantity) -> np.ndarray:
    """Intensities of each output (rows) for probe inputs (columns): every pair of inputs, in phase and in quadrature."""
    probes = []
    for i in range(4):
        for j in range(i + 1, 4):
            for relative_phase in (0, np.pi / 2):
                ψ = np.zeros(4, dtype=complex)
                ψ[i] = 1 / np.sqrt(2)
                ψ[j] = np.exp(1j * relative_phase) / np.sqrt(2)
                probes.append(np.abs(chip.get_output_fields(ψ=ψ, λ=λ)) ** 2)
    return np.array(probes).T
