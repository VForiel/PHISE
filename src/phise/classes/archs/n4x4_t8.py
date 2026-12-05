"""N4x4-T8 chip of version 0.1: a 4x4 MMI kernel nuller with input phase shifters and measured crosstalk."""

import logging
import warnings
from io import BytesIO
from typing import Any

import astropy.units as u
import matplotlib.pyplot as plt
import numba as nb
import numpy as np

from ...aliases import ascii_aliases
from ...modules import mmi
from ...photonics import CROSSTALK_IN_T8, CROSSTALK_OUT_T8
from ..chip import Chip

logger = logging.getLogger(__name__)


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
    Cin: np.ndarray[complex] = None,
    Cout: np.ndarray[complex] = None,
) -> np.ndarray[complex]:
    """Output fields of the chip, ``E_out = C_out · M · P · C_in · E_in`` (thesis, chapter 2).

    ``P`` holds the four input phase shifters, evaluated at the design wavelength ``λ0`` (no chromatic response, as
    in version 0.1), and ``M`` is the ideal 4x4 MMI. Input attenuation and OPD are applied by the caller.

    Args:
        ψ: Complex amplitudes of the 4 inputs.
        φ: Set points of the 4 shifters (OPD, same unit as ``λ0``).
        σ: Manufacturing errors of the 4 shifters (OPD, same unit as ``λ0``).
        λ: Wavelength (unused: the chip is achromatic).
        λ0: Design wavelength.
        output_order: Not used (the outputs of the MMI are fixed).
        Cin, Cout: Input and output crosstalk matrices; the ones measured on the PHOBos bench by default.

    Returns:
        Complex fields of the 4 outputs: bright, dark 1, dark 2, null (double Bracewell).
    """
    M = mmi.IDEAL_MMI_4X4
    P = np.diag(np.exp(1j * (φ + σ) / λ0 * 2 * np.pi))
    if Cin is None:
        Cin = CROSSTALK_IN_T8
    if Cout is None:
        Cout = CROSSTALK_OUT_T8
    return Cout @ M @ P @ Cin @ ψ


@nb.njit(cache=True)
def process_outputs_jit(out: np.ndarray[float]) -> np.ndarray[float]:
    """Kernel from the output intensities (bright, dark 1, dark 2, null): ``K = I_D1 - I_D2``.

    The two dark outputs are conjugate recombinations in phase quadrature: they receive the same second-order
    stellar leakage, which cancels in their difference (Martinache & Ireland 2018).
    """
    return np.array([out[1] - out[2]], dtype=np.float64)


# ==============================================================================
# N4x4_T8 class
# ==============================================================================


@ascii_aliases(set_points="φ", manufacturing_errors="σ", design_wavelength="λ0")
class N4x4_T8(Chip):
    """N4x4-T8 chip: a 4x4 MMI kernel nuller with four input phase shifters and measured crosstalk.

    ``E_out = C_out · M · P(φ + σ) · C_in · E_in``. Outputs: bright, two dark outputs in phase quadrature and the
    double-Bracewell null; one kernel, ``K = I_D1 - I_D2``.

    Args:
        φ (u.Quantity): Set points of the 4 shifters (OPD, length unit).
        σ (u.Quantity): Manufacturing errors of the 4 shifters (OPD, length unit).
        λ0 (u.Quantity): Design wavelength, at which the shifter phases are evaluated.
        output_order (np.ndarray[int] | None): Cyclic permutation of ``[0, 1, 2, 3]``. Checked but not used: the
            outputs of the MMI are fixed (kept for the interface shared with SuperKN).
        input_attenuation (np.ndarray[float] | None): Amplitude factors of the 4 inputs.
        input_opd (u.Quantity | None): OPDs added to the 4 inputs.
        name (str): Readable name.
        Cin, Cout (np.ndarray | None): Input and output crosstalk matrices (4, 4); ``None`` for the ones measured on
            the PHOBos bench (``photonics.CROSSTALK_IN_T8`` and ``CROSSTALK_OUT_T8``).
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
        "_Cin",
        "_Cout",
        "_raw_output_labels",
        "_processed_output_labels",
        "nb_raw_outputs",
        "nb_processed_outputs",
    )

    def __init__(
        self,
        φ: np.ndarray[u.Quantity],
        σ: np.ndarray[u.Quantity],
        λ0: u.Quantity,
        output_order: np.ndarray[int] = None,
        input_attenuation: np.ndarray[float] = None,
        input_opd: np.ndarray[u.Quantity] = None,
        name: str = "Unnamed Kernel-Nuller",
        Cin: np.ndarray[complex] = None,
        Cout: np.ndarray[complex] = None,
    ):

        self._raw_output_labels = ["Bright", "Dark 1", "Dark 2", "Null"]
        self._processed_output_labels = ["Kernel"]

        self.nb_inputs = 4
        self.nb_raw_outputs = 4
        self.nb_processed_outputs = 1

        self._parent_interferometer = None
        self.φ = φ
        self.σ = σ
        self.λ0 = λ0
        self.output_order = output_order if output_order is not None else np.array([0, 1, 2, 3])
        self.input_attenuation = input_attenuation if input_attenuation is not None else np.array([1.0, 1.0, 1.0, 1.0])
        self.input_opd = input_opd if input_opd is not None else np.zeros(4) * u.m
        self.Cin = Cin
        self.Cout = Cout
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
            u.Quantity: Shape (4,) in length units (e.g., meters).
        """
        return self._φ

    @φ.setter
    def φ(self, φ: np.ndarray[u.Quantity]):
        """Set applied OPDs.

        Args:
            φ (u.Quantity): Shape (4,) in a length unit.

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
        if φ.shape != (4,):
            raise ValueError("φ must have a shape of (4,)")
        if np.any(φ < 0):
            raise ValueError("φ must be positive")
        self._φ = φ

    # Perturbations -----------------------------------------------------------

    @property
    def σ(self):
        """Intrinsic OPD errors of the nuller.

        Returns:
            u.Quantity: Shape (4,) in same unit as ``φ``.
        """
        return self._σ

    @σ.setter
    def σ(self, σ: np.ndarray[u.Quantity]):
        """Set intrinsic OPD errors.

        Args:
            σ (u.Quantity): Shape (4,) in a length unit.

        Raises:
            ValueError: If not a Quantity, not in length units, or wrong shape.
        """
        if type(σ) != u.Quantity:
            raise ValueError("σ must be a Quantity")
        try:
            σ.to(u.m)
        except u.UnitConversionError:
            raise ValueError("σ must be in a distance unit")
        if σ.shape != (4,):
            raise ValueError("σ must have a shape of (4,)")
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
            np.ndarray[int]: Length-4 array describing the output order and
                pair structure.
        """
        return self._output_order

    @output_order.setter
    def output_order(self, output_order: np.ndarray[int]):
        """Set output order.

        Args:
            output_order (np.ndarray[int]): Permutation of [0..3] with valid
                pair structure.

        Raises:
            ValueError: If not an integer array, wrong shape, not a permutation
                of 0..3, or invalid pair configuration.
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

        # Specific criteria for valid output pairs
        if not (
            (output_order == np.array([0, 1, 2, 3], dtype=int)).all()
            or (output_order == np.array([1, 2, 3, 0], dtype=int)).all()
            or (output_order == np.array([2, 3, 0, 1], dtype=int)).all()
            or (output_order == np.array([3, 0, 1, 2], dtype=int)).all()
        ):
            raise ValueError(
                f"output_order must be a valid permutation (a cyclic permutation of [0, 1, 2, 3]), not {output_order}"
            )

        self._output_order = output_order

    def rebind_outputs(self, λ):
        """Not implemented for this chip (its outputs are fixed): warns and does nothing."""
        warnings.warn("rebind_outputs is not implemented for this chip", stacklevel=2)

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
    def Cin(self):
        """Input crosstalk matrix, or ``None`` for the one measured on the PHOBos bench."""
        return self._Cin

    @Cin.setter
    def Cin(self, matrix):
        if matrix is not None:
            matrix = np.asarray(matrix, dtype=np.complex128)
            if matrix.shape != (4, 4):
                raise ValueError("Cin must have shape (4, 4)")
        self._Cin = matrix

    @property
    def Cout(self):
        """Output crosstalk matrix, or ``None`` for the one measured on the PHOBos bench."""
        return self._Cout

    @Cout.setter
    def Cout(self, matrix):
        if matrix is not None:
            matrix = np.asarray(matrix, dtype=np.complex128)
            if matrix.shape != (4, 4):
                raise ValueError("Cout must have shape (4, 4)")
        self._Cout = matrix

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

    # Shifters role -----------------------------------------------------------

    @property
    def bright_shifters_indices(self) -> list[int]:
        """Indices of shifters primarily controlling bright outputs."""
        return [0, 1, 2, 3]

    @property
    def kernel_shifters_indices(self) -> list[int]:
        """Indices of shifters primarily controlling kernel null depths."""
        return []

    # ==========================================================================
    # Methods
    # ==========================================================================

    # Wave propagation --------------------------------------------------------

    @property
    def get_output_fields_jit(self):
        """Return the @njit function for computing N4x4_T8 output fields."""
        return get_output_fields_jit

    @property
    def process_outputs_jit(self):
        """Return the @njit function for processing N4x4_T8 outputs."""
        return process_outputs_jit

    def get_output_fields(
        self, ψ: np.ndarray[complex], λ: u.Quantity, φ: u.Quantity | None = None, σ: u.Quantity | None = None
    ) -> np.ndarray:
        """Complex fields of the 4 outputs (bright, dark 1, dark 2, null) for the input fields ``ψ``, shape (4,).

        Args:
            ψ: Complex amplitudes of the 4 inputs.
            λ: Wavelength.
            φ, σ: Set points and manufacturing errors to use instead of those of the chip.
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
        ψ = ψ.copy()
        ψ *= self.input_attenuation

        ψ *= np.exp(-1j * 2 * np.pi * self.input_opd.to(λ.unit).value / λ.value)

        return get_output_fields_jit(
            ψ=ψ.astype(np.complex128),
            φ=φ_val,
            σ=σ_val,
            λ=λ.value,
            λ0=λ0,
            output_order=self.output_order,
            Cin=self.Cin,
            Cout=self.Cout,
        )

    def expected_outputs(self, ψ: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """Outputs of the ideal 4x4 MMI for the input fields ``ψ`` (no crosstalk, no phase error).

        Returns:
            tuple: bright intensity, intensities of the 3 other outputs, kernel (shape (1,)).
        """
        return mmi.ideal_mmi_4x4_outputs(ψ)

    def process_outputs(self, out: np.ndarray[float]) -> np.ndarray[float]:
        """Kernel ``I_D1 - I_D2`` from the output intensities (bright, dark 1, dark 2, null), shape (1,)."""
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

    # Null calibration --------------------------------------------------------

    def calibrate(
        self,
        method="Hooke&Jeeves",
        verbose: bool = False,
        plot=False,
        input_fields: np.ndarray = None,
        hooke_jeeves_metric=None,
        β: float = 0.5,
    ):
        """Calibrate the shifters on simulated observations of the parent context (see ``_calibrate_hooke_jeeves``)."""
        if method.lower() == "hooke&jeeves":
            return self._calibrate_hooke_jeeves(
                verbose=verbose, plot=plot, input_fields=input_fields, metric=hooke_jeeves_metric, β=β
            )
        else:
            raise ValueError(f"Unknown calibration method: {method}. Supported methods: Hooke&Jeeves")

    def _calibrate_hooke_jeeves(
        self,
        β=0.5,
        ε: u.Quantity = None,
        verbose: bool = False,
        plot: bool = False,
        input_fields: np.ndarray = None,
        metric=None,
    ) -> dict:
        """Set the shifters that minimise ``metric`` of the observed outputs, one shifter at a time.

        Each shifter is tried at ±Δφ around its value and moved to the best of the three positions; after each pass
        over the four shifters the step is multiplied by ``β``, from λ/4 down to ``ε``. These are the exploratory
        moves of the Hooke & Jeeves pattern search, without its pattern moves. The default metric is the sum of the
        three dark outputs, values below 1 counted as 1. ``input_fields`` is not used.

        The context is changed: its hour-angle span is reduced to one exposure and the shifters keep the values
        found.

        Returns:
            dict: ``metric`` and ``depths`` (dark outputs over the bright one) at each step, ``shifters`` (phases in
            radians) and ``figure`` (``None`` unless ``plot``).
        """

        ctx = self.parent_interferometer.parent_ctx

        # Handle defaults
        if metric is None:

            def metric(outs):
                return np.sum(np.maximum(outs[1:4], 1))  # no zero on the logarithmic plot

        if ε is None:
            ε = 1e-6 * ctx.interferometer.λ.unit

        # Reduce observation window to one camera acquisition (static assumption)
        ctx.Δh = ctx.interferometer.camera.e.to(u.hour).value * u.hourangle

        # History of the optimization
        metric_history = []
        depths_history = []
        shifters_history = []

        ctx.interferometer.chip.φ = np.zeros(4) * ctx.interferometer.λ

        Δφ = ctx.interferometer.λ / 4
        while Δφ > ε:
            if verbose:
                logger.info(f"--- New iteration --- Δφ={Δφ:.2e}")
            for i in range(4):
                log = ""

                # Observations with the shifter moved by +Δφ, -Δφ and back to its value
                ctx.interferometer.chip.φ[i] += Δφ
                ctx.interferometer.chip.φ = ctx.interferometer.chip.φ % ctx.interferometer.λ
                outs_pos = ctx.observe()

                ctx.interferometer.chip.φ[i] -= 2 * Δφ
                ctx.interferometer.chip.φ = ctx.interferometer.chip.φ % ctx.interferometer.λ
                outs_neg = ctx.observe()

                ctx.interferometer.chip.φ[i] += Δφ
                ctx.interferometer.chip.φ = ctx.interferometer.chip.φ % ctx.interferometer.λ
                outs_old = ctx.observe()

                m_pos = metric(outs_pos)
                m_neg = metric(outs_neg)
                m_old = metric(outs_old)

                # Save the history
                metric_history.append(m_old)
                depths_history.append(np.abs(outs_old[1:]) / outs_old[0])
                shifters_history.append(
                    np.copy(ctx.interferometer.chip.φ.value / ctx.interferometer.λ.value * 2 * np.pi)
                )

                # Minimize the metric
                log += f"Shift {i} Metric: {m_neg:.2e} | {m_old:.2e} | {m_pos:.2e} -> "

                if m_pos < m_old and m_pos < m_neg:
                    log += " + "
                    ctx.interferometer.chip.φ[i] += Δφ
                elif m_neg < m_old and m_neg < m_pos:
                    log += " - "
                    ctx.interferometer.chip.φ[i] -= Δφ
                else:
                    log += " = "

                if verbose:
                    logger.info(log)
            Δφ *= β

        metric_history = np.array(metric_history)
        depths_history = np.array(depths_history)
        shifters_history = np.array(shifters_history)

        fig = None
        if plot:
            fig, axs = plt.subplots(3, 1, constrained_layout=True)  # , figsize=(8, 12))

            axs[0].plot(metric_history)
            axs[0].set_xlabel("Iterations")
            axs[0].set_ylabel("Metric")
            axs[0].set_yscale("log")
            axs[0].set_title("Performance of the Kernel-Nuller")

            for i in range(depths_history.shape[1]):
                axs[1].plot(depths_history[:, i], label=f"N{i + 1}")
            axs[1].plot(np.mean(depths_history, axis=1), label="Mean", color="black", linestyle="--")
            axs[1].set_xlabel("Iterations")
            axs[1].set_ylabel("Null depth")
            axs[1].set_yscale("log")
            axs[1].set_title("Convergence of the Null depth")
            axs[1].legend(loc="upper right")

            for i in range(shifters_history.shape[1]):
                axs[2].plot(shifters_history[:, i], label=f"Shifter {i + 1}")
            axs[2].set_xlabel("Iterations")
            axs[2].set_ylabel("Phase shift")
            axs[2].set_yscale("linear")
            axs[2].set_title("Convergence of the phase shifters")

        return {
            "metric": np.array(metric_history),
            "depths": np.array(depths_history),
            "shifters": np.array(shifters_history),
            "figure": fig,
        }
