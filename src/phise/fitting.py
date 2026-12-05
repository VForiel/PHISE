"""Fit of the matrix model of a photonic chip on bench measurements.

The chip declares its matrix model (:meth:`phise.photonics.PhotonicChip.equation`): fixed matrices (MMI…), crosstalk
matrices to fit (:class:`phise.photonics.Crosstalk`, whose current value is the first guess) and phase shifters,
whose set points are known (they are part of the data). For each measurement ``m``, the model of the output
intensities is

    I_m = |F(φ_m) · E_m|²,

with ``F`` the transfer matrix of the chip and ``E_m`` the input fields: ``E_on[j]`` when input ``j`` is active,
``E_off[j]`` (residual injection) when it is not (:class:`Illumination`). The fit is the method of the 4x4 MMI paper
(Foriel et al., CMPCE model; companion repository ``N4x4_T8-characterization``), for any chip:

1. least squares (``scipy.optimize.least_squares``, trust region reflective, robust soft-ℓ1 loss) in successive
   stages, by default the input fields alone (the MPE model of the paper when the first guess is the identity),
   then everything;
2. after the fit, the transformations that leave every intensity unchanged are fixed by convention (gauge): spectral
   norms of the crosstalk at most 1 (passive chip), real positive diagonals, real ``E_on[0]``.

The static cophasing error of the bench is part of the phases of ``E_on``; the defects of the chip are in
the fitted crosstalk matrices.
"""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import astropy.units as u
import numpy as np
from scipy.optimize import least_squares

from . import photonics
from .photonics import Crosstalk, PhaseShifters, PhotonicChip, Splitter

__all__ = [
    "Illumination",
    "MatrixFit",
    "Measurements",
    "fit_matrix_model",
    "load_phase_scans",
    "model_intensities",
]


# Measurements --------------------------------------------------------------------------------------------------------


@dataclass
class Measurements:
    """Output intensities measured for known active inputs and shifter set points, one row per measurement.

    Attributes:
        λ: Wavelength of the measurements.
        active: Active inputs (shutters open), shape ``(n, n_inputs)``, booleans.
        φ: Set points of the phase shifters, shape ``(n, n_shifters)`` (optical paths).
        intensities: Measured intensities, shape ``(n, n_outputs)`` (ADU or any flux unit).
        weights: Weights of the residuals, ``1 / measurement error`` (shape of ``intensities``); 1 by default.
        curve: For phase scans, index of the scanned curve of each measurement (one curve = one combination of active
            inputs and one scanned shifter); ``-1`` otherwise.
        phase: For phase scans, phase applied by the scanned shifter (rad).
    """

    λ: u.Quantity
    active: np.ndarray
    φ: u.Quantity
    intensities: np.ndarray
    weights: np.ndarray | None = None
    curve: np.ndarray | None = None
    phase: np.ndarray | None = None

    def __post_init__(self):
        self.active = np.asarray(self.active, dtype=bool)
        self.intensities = np.asarray(self.intensities, dtype=float)
        n = len(self.intensities)
        if self.active.shape[0] != n or self.φ.shape[0] != n:
            raise ValueError("active, φ and intensities must have one row per measurement")
        if self.weights is not None and np.shape(self.weights) != self.intensities.shape:
            raise ValueError("weights must have the shape of intensities")

    def __len__(self) -> int:
        return len(self.intensities)

    @property
    def n_active(self) -> np.ndarray:
        """Number of active inputs of each measurement."""
        return self.active.sum(axis=1)

    def subset(self, rows) -> Measurements:
        """The measurements of the given rows (indices or boolean mask)."""

        def take(values):
            return None if values is None else values[rows]

        return Measurements(
            self.λ,
            self.active[rows],
            u.Quantity(self.φ[rows]),
            self.intensities[rows],
            take(self.weights),
            take(self.curve),
            take(self.phase),
        )

    def select(self, n_active) -> Measurements:
        """Keep the measurements whose number of active inputs is in ``n_active`` (e.g. ``(1, 2)``)."""
        return self.subset(np.isin(self.n_active, list(n_active)))

    def smooth_sines(self) -> Measurements:
        """Replace every scanned curve by the sinusoid ``a + b cos φ + c sin φ`` fitted on it (linear least squares).

        When one shifter is scanned alone, each output field is a constant part plus a part turning as ``e^{iφ}``,
        so its intensity is exactly a sinusoid of period 2π: the fit removes the noise that no model can explain (4x4
        MMI paper). Only for phase scans (:meth:`from_phase_scans`).
        """
        if self.curve is None or self.phase is None or np.any(self.curve < 0):
            raise ValueError("smooth_sines needs phase scans of one shifter at a time (Measurements.from_phase_scans)")
        smoothed = self.intensities.copy()
        for k in np.unique(self.curve):
            rows = self.curve == k
            basis = np.column_stack([np.ones(rows.sum()), np.cos(self.phase[rows]), np.sin(self.phase[rows])])
            coefficients, *_ = np.linalg.lstsq(basis, self.intensities[rows], rcond=None)
            smoothed[rows] = basis @ coefficients
        return replace(self, intensities=smoothed)

    @classmethod
    def from_phase_scans(
        cls, intensities, phases, active_inputs, λ: u.Quantity, n_shifters: int | None = None, shifters=None
    ) -> Measurements:
        """Measurements of phase scans: for each combination of active inputs, each shifter scanned alone.

        Args:
            intensities: Shape ``(n_combinations, n_scanned, n_outputs, n_samples)``.
            phases: Phases applied by the scanned shifter (rad), shape ``(n_samples,)``; converted into optical paths
                ``φ = phase · λ / 2π`` (for shifters evaluated at ``λ0``, build the chip with ``λ0 = λ``).
            active_inputs: Active inputs of each combination, e.g. ``[(), (0,), (0, 1)…]``.
            λ: Wavelength.
            n_shifters: Number of shifters of the chip (``n_scanned`` by default); the others stay at 0.
            shifters: Index of each scanned shifter in the chip (``0…n_scanned-1`` by default).
        """
        intensities = np.asarray(intensities, dtype=float)
        n_comb, n_scanned, n_outputs, n_samples = intensities.shape
        phases = np.asarray(phases, dtype=float)
        n_shifters = n_scanned if n_shifters is None else n_shifters
        shifters = list(range(n_scanned)) if shifters is None else list(shifters)
        n_inputs = 1 + max((max(c) for c in active_inputs if len(c)), default=0)
        n_inputs = max(n_inputs, n_scanned)

        active, φ, rows, curve, phase = [], [], [], [], []
        for c, inputs in enumerate(active_inputs):
            mask = np.zeros(n_inputs, dtype=bool)
            mask[list(inputs)] = True
            for s in range(n_scanned):
                for k in range(n_samples):
                    set_points = np.zeros(n_shifters)
                    set_points[shifters[s]] = phases[k] / (2 * np.pi) * λ.to_value(u.m)
                    active.append(mask)
                    φ.append(set_points)
                    rows.append(intensities[c, s, :, k])
                    curve.append(c * n_scanned + s)
                    phase.append(phases[k])
        return cls(λ, np.array(active), np.array(φ) * u.m, np.array(rows), None, np.array(curve), np.array(phase))


def load_phase_scans(path, λ: u.Quantity, n_shifters: int | None = None) -> Measurements:
    """Read the phase scans of the PHOBos bench (``systematic_scan.npz``).

    The file holds one array per combination of active inputs, keyed by the tuple written as a string (``"()"``,
    ``"(0,)"``, ``"(0, 1)"``…), of shape (scanned shifter, output, phase sample); the phases go from 0 to 2π.
    """
    data = np.load(Path(path))
    active_inputs = sorted((ast.literal_eval(key) for key in data.files), key=lambda c: (len(c), c))
    intensities = np.array([data[str(inputs)] for inputs in active_inputs], dtype=float)
    phases = np.linspace(0, 2 * np.pi, intensities.shape[-1])
    return Measurements.from_phase_scans(intensities, phases, active_inputs, λ, n_shifters)


# Illumination --------------------------------------------------------------------------------------------------------


@dataclass
class Illumination:
    """Input fields of the bench: ``E_on[j]`` when input ``j`` is active, ``E_off[j]`` when it is not (√ADU)."""

    E_on: np.ndarray
    E_off: np.ndarray

    def fields(self, active: np.ndarray) -> np.ndarray:
        """Input fields of each measurement, shape ``(n, n_inputs)``."""
        return np.where(active, self.E_on[None, :], self.E_off[None, :])

    @classmethod
    def from_mean_flux(cls, measurements: Measurements) -> Illumination:
        """First guess: ``|E_on[j]|²`` is the mean total flux of the measurements where input ``j`` is lit alone
        (the mean flux per active input when there are none); ``E_off = 0``."""
        total = measurements.intensities.sum(axis=1)
        n_active = measurements.n_active
        lit = n_active > 0
        mean_per_input = np.mean(total[lit] / n_active[lit]) if lit.any() else 1.0
        E_on = np.full(measurements.active.shape[1], np.sqrt(mean_per_input), dtype=complex)
        for j in range(len(E_on)):
            alone = (n_active == 1) & measurements.active[:, j]
            if alone.any():
                E_on[j] = np.sqrt(max(np.mean(total[alone]), 0.0))
        return cls(E_on, np.zeros_like(E_on))


# Model ---------------------------------------------------------------------------------------------------------------


def _static_layer(layer, n: int, λ: float, λ0: float, matrices: dict[str, np.ndarray]) -> np.ndarray:
    """Matrix of a layer with its shifters at 0 and the crosstalk named in ``matrices`` replaced."""
    if any(isinstance(c, Splitter | photonics.Permutation) for c in layer):
        return photonics._layer_matrix(layer, n, λ, λ0, np.zeros(0), 0)[0]
    matrix = np.eye(n, dtype=np.complex128)
    for component in layer:
        if isinstance(component, PhaseShifters):
            continue
        if isinstance(component, Crosstalk) and component.name in matrices:
            block = matrices[component.name]
        else:
            block = component.matrix(λ, λ0)
        guides = list(component.guides)
        matrix[np.ix_(guides, guides)] = block
    return matrix


def model_intensities(
    chip: PhotonicChip,
    measurements: Measurements,
    illumination: Illumination,
    matrices: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Output intensities of the chip for every measurement, shape ``(n, n_outputs)``.

    The fields of all the measurements go through the layers together: fixed layers are matrix products, layers of
    shifters multiply each measurement by its own phase factors. ``matrices`` replaces crosstalk matrices by name.
    """
    matrices = {} if matrices is None else matrices
    λ, λ0 = photonics._metres(measurements.λ), photonics._metres(chip.λ0)
    φ = np.asarray(photonics._metres(measurements.φ), dtype=float)
    fields = illumination.fields(measurements.active).astype(np.complex128)  # (n, n_guides)
    used = 0
    for layer in chip.layers:
        for component in layer:
            if isinstance(component, PhaseShifters):
                k = len(component.guides)
                wavelength = λ if component.chromatic else λ0
                fields[:, list(component.guides)] *= np.exp(2j * np.pi * φ[:, used : used + k] / wavelength)
                used += k
        if not all(isinstance(c, PhaseShifters) for c in layer):
            fields = fields @ _static_layer(layer, fields.shape[1], λ, λ0, matrices).T
    return np.abs(fields) ** 2


# Parameter vector ----------------------------------------------------------------------------------------------------
# least_squares works on a real vector: real and imaginary parts of E_on (without Im E_on[0] when the global phase is
# fixed), of E_off (when the residual injection is fitted) and of each free crosstalk, in the order of the layers.


@dataclass
class _Layout:
    """Which parameters are in the vector."""

    n_inputs: int
    names: list[str]
    shapes: list[tuple[int, int]]
    illumination: bool = True
    crosstalk: bool = True
    residual_injection: bool = True
    fix_global_phase: bool = True


def _to_vector(illumination: Illumination, matrices: dict[str, np.ndarray], layout: _Layout) -> np.ndarray:
    parts = []
    if layout.illumination:
        imag = np.imag(illumination.E_on)[1:] if layout.fix_global_phase else np.imag(illumination.E_on)
        parts += [np.real(illumination.E_on), imag]
        if layout.residual_injection:
            parts += [np.real(illumination.E_off), np.imag(illumination.E_off)]
    if layout.crosstalk:
        for name in layout.names:
            parts += [np.real(matrices[name]).ravel(), np.imag(matrices[name]).ravel()]
    return np.concatenate(parts) if parts else np.zeros(0)


def _from_vector(
    x: np.ndarray, illumination: Illumination, matrices: dict[str, np.ndarray], layout: _Layout
) -> tuple[Illumination, dict[str, np.ndarray]]:
    """Illumination and matrices of the vector ``x``; the parameters not in the vector keep the given values."""

    def take(n):
        nonlocal x
        values, x = x[:n], x[n:]
        return values

    n = layout.n_inputs
    if layout.illumination:
        real = take(n)
        imag = np.concatenate([[np.imag(illumination.E_on[0])], take(n - 1)]) if layout.fix_global_phase else take(n)
        E_on = real + 1j * imag
        E_off = take(n) + 1j * take(n) if layout.residual_injection else illumination.E_off
        illumination = Illumination(E_on, E_off)
    if layout.crosstalk:
        matrices = dict(matrices)
        for name, shape in zip(layout.names, layout.shapes, strict=True):
            size = shape[0] * shape[1]
            matrices[name] = (take(size) + 1j * take(size)).reshape(shape)
    return illumination, matrices


# Gauge ---------------------------------------------------------------------------------------------------------------
# Transformations of the parameters that leave every intensity unchanged; they cannot be measured, so they are fixed
# by convention after the fit (4x4 MMI paper). Each function returns an equivalent model.


def bound_spectral_norms(
    illumination: Illumination, matrices: dict[str, np.ndarray]
) -> tuple[Illumination, dict[str, np.ndarray]]:
    """Bring the spectral norm of every crosstalk down to at most 1 (a passive chip cannot amplify light).

    The model is linear: dividing a matrix by ``s`` and multiplying the input fields by ``s`` changes nothing, so the
    fitted fields become the smallest fields compatible with a passive chip.
    """
    scale = 1.0
    bounded = {}
    for name, C in matrices.items():
        s = max(1.0, float(np.linalg.norm(C, 2)))
        bounded[name] = C / s
        scale *= s
    return Illumination(illumination.E_on * scale, illumination.E_off * scale), bounded


def _only_diagonal_before(chip: PhotonicChip, layer_index: int) -> bool:
    """Whether only diagonal layers (attenuation, delays, shifters) lie between the inputs and this layer."""
    for layer in chip.layers[:layer_index]:
        for c in layer:
            if isinstance(c, Splitter | photonics.Permutation):
                return False
            if isinstance(c, photonics.Combiner) and not np.allclose(c.base, np.diag(np.diag(c.base)), atol=0):
                return False
    return True


def _only_permutations_after(chip: PhotonicChip, layer_index: int) -> bool:
    """Whether only permutations lie between this layer and the outputs."""
    return all(isinstance(c, photonics.Permutation) for layer in chip.layers[layer_index + 1 :] for c in layer)


def reference_gauge(
    chip: PhotonicChip, illumination: Illumination, matrices: dict[str, np.ndarray]
) -> tuple[Illumination, dict[str, np.ndarray]]:
    """Equivalent model with real positive diagonals and a real positive ``E_on[0]``.

    - The phase of column ``k`` of the first crosstalk met by the light, when only diagonal layers lie between it and
      the inputs, is exchanged with the phase of input field ``k`` (``C · E`` is unchanged);
    - each row of the last crosstalk, when only permutations follow it, is multiplied by a phase (it does not change
      the output intensities);
    - a global phase is removed from the input fields.

    For the N4x4-T8 this is the ``reference_gauge`` of the 4x4 MMI paper.
    """
    free = chip.free_parameters()
    matrices = dict(matrices)
    E_on, E_off = illumination.E_on.copy(), illumination.E_off.copy()
    if free:
        first, last = free[0], free[-1]
        if _only_diagonal_before(chip, first.layer) and first.guides == tuple(range(chip.nb_inputs)):
            column_phases = np.exp(1j * np.angle(np.diag(matrices[first.name])))
            matrices[first.name] = matrices[first.name] / column_phases[None, :]
            E_on, E_off = E_on * column_phases, E_off * column_phases
        if _only_permutations_after(chip, last.layer):
            row_phases = np.exp(1j * np.angle(np.diag(matrices[last.name])))
            matrices[last.name] = matrices[last.name] / row_phases[:, None]
    global_phase = np.exp(1j * np.angle(E_on[0]))
    return Illumination(E_on / global_phase, E_off / global_phase), matrices


# Fit -----------------------------------------------------------------------------------------------------------------


@dataclass
class MatrixFit:
    """Result of :func:`fit_matrix_model`.

    Attributes:
        chip: Copy of the chip with the fitted crosstalk (usable in a ``Context``).
        first_guess: The chip given to the fit.
        illumination: Fitted input fields.
        matrices: Fitted crosstalk matrices by name.
        rms: RMS of the residuals per number of active inputs and ``"all"``, on all the measurements given to the fit.
        residuals: Model minus measurements, shape ``(n, n_outputs)``.
        n_parameters, n_independent: Number of real parameters and rank of the Jacobian at the solution (the
            difference is the number of gauge freedoms).
        cost, nfev, success, message: Diagnostics of ``least_squares`` (last stage).
        settings: Options of the fit.
    """

    chip: PhotonicChip
    first_guess: PhotonicChip
    illumination: Illumination
    matrices: dict[str, np.ndarray]
    rms: dict
    residuals: np.ndarray
    n_parameters: int
    n_independent: int
    cost: float
    nfev: int
    success: bool
    message: str
    settings: dict = field(default_factory=dict)

    def predict(self, measurements: Measurements) -> np.ndarray:
        """Intensities of the fitted model for other measurements (cross-validation, another series)."""
        return model_intensities(self.chip, measurements, self.illumination)

    def cophasing_error(self, λ: u.Quantity) -> u.Quantity:
        """Static cophasing error of the bench, from the phases of ``E_on`` (input 1 as reference), in nm.

        Use it as ``Interferometer.ξ`` of a digital twin. It is defined up to the gauge: the phases of the columns of
        the first crosstalk are part of the input fields (:func:`reference_gauge`).
        """
        phases = np.angle(self.illumination.E_on / self.illumination.E_on[0])
        return (phases / (2 * np.pi) * λ.to_value(u.nm)) * u.nm

    def save(self, folder) -> None:
        """Write one JSON file per crosstalk (``photonics.save_matrix``) and ``fit.json`` (fields, RMS, options)."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for name, matrix in self.matrices.items():
            photonics.save_matrix(folder / f"{name}.json", matrix, f"crosstalk {name} fitted on {self.chip.name}")

        def complex_list(z):
            return {"real": np.real(z).tolist(), "imag": np.imag(z).tolist()}

        summary = {
            "chip": self.chip.name,
            "matrices": list(self.matrices),
            "E_on": complex_list(self.illumination.E_on),
            "E_off": complex_list(self.illumination.E_off),
            "rms": {str(k): v for k, v in self.rms.items()},
            "n_parameters": self.n_parameters,
            "n_independent": self.n_independent,
            "settings": self.settings,
        }
        (folder / "fit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    @staticmethod
    def load(folder, chip: PhotonicChip) -> tuple[PhotonicChip, Illumination]:
        """Read a fit written by :meth:`save`: the chip with the fitted matrices and the input fields."""
        folder = Path(folder)
        summary = json.loads((folder / "fit.json").read_text(encoding="utf-8"))
        matrices = {name: photonics.load_matrix(folder / f"{name}.json")[0] for name in summary["matrices"]}

        def complex_array(d):
            return np.asarray(d["real"]) + 1j * np.asarray(d["imag"])

        illumination = Illumination(complex_array(summary["E_on"]), complex_array(summary["E_off"]))
        return chip.with_matrices(matrices), illumination


STAGES = {
    "illumination": {"illumination": True, "crosstalk": False},
    "crosstalk": {"illumination": False, "crosstalk": True},
    "all": {"illumination": True, "crosstalk": True},
}
"""Free parameters of each stage of the fit."""


def _rms_by_n_active(residuals: np.ndarray, n_active: np.ndarray) -> dict:
    rms: dict = {int(n): float(np.sqrt(np.mean(residuals[n_active == n] ** 2))) for n in np.unique(n_active)}
    rms["all"] = float(np.sqrt(np.mean(residuals**2)))
    return rms


def independent_parameters(
    chip: PhotonicChip,
    measurements: Measurements,
    illumination: Illumination,
    matrices: dict[str, np.ndarray],
    fit_residual_injection: bool = True,
    step: float = 1e-6,
    tolerance: float = 1e-7,
) -> tuple[int, int]:
    """Number of parameter combinations that the measurements constrain (rank of the Jacobian), and of parameters.

    The Jacobian is computed by central differences on every real parameter (global phase included); the gauge
    freedoms are the directions along which no intensity changes.
    """
    names = [p.name for p in chip.free_parameters()]
    layout = _Layout(
        chip.nb_inputs,
        names,
        [matrices[n].shape for n in names],
        residual_injection=fit_residual_injection,
        fix_global_phase=False,
    )
    x = _to_vector(illumination, matrices, layout)

    def intensities(x):
        lit, ms = _from_vector(x, illumination, matrices, layout)
        return model_intensities(chip, measurements, lit, ms).ravel()

    jacobian = np.empty((len(measurements) * chip.nb_raw_outputs, x.size))
    for i in range(x.size):
        dx = np.zeros_like(x)
        dx[i] = step
        jacobian[:, i] = (intensities(x + dx) - intensities(x - dx)) / (2 * step)
    singular_values = np.linalg.svd(jacobian, compute_uv=False)
    return int(np.sum(singular_values > tolerance * singular_values[0])), x.size


def fit_matrix_model(
    chip: PhotonicChip,
    measurements: Measurements,
    *,
    stages=("illumination", "all"),
    smooth_sines: bool = False,
    n_active=None,
    fit_residual_injection: bool = True,
    fix_global_phase: bool = True,
    loss: str = "soft_l1",
    f_scale: float = 1.0,
    max_nfev: int = 2000,
    bound_spectral_norm: bool = True,
    gauge: str | None = "reference",
    illumination: Illumination | None = None,
    rank: bool = True,
) -> MatrixFit:
    """Fit the free crosstalk matrices of a chip and the input fields on measurements.

    Args:
        chip: Chip with its matrix model; the free crosstalk matrices are fitted, starting from their current value.
            The chip is not changed.
        measurements: Measured intensities.
        stages: Successive stages, each one freeing ``"illumination"``, ``"crosstalk"`` or ``"all"``; each starts from
            the result of the previous one. The default reproduces the MPE first guess of the 4x4 MMI paper.
        smooth_sines: Fit the sinusoids fitted on each scanned curve instead of the raw samples (paper).
        n_active: Numbers of active inputs of the measurements used for the fit (all by default).
        fit_residual_injection: Fit ``E_off``; ``False`` keeps it at 0.
        fix_global_phase: Fix ``Im E_on[0] = 0``, a flat direction of the cost.
        loss, f_scale, max_nfev: Options of ``scipy.optimize.least_squares`` (``f_scale`` in intensity units).
        bound_spectral_norm: Scale the crosstalk down to ``‖C‖₂ ≤ 1`` after the fit (:func:`bound_spectral_norms`).
        gauge: ``"reference"`` (:func:`reference_gauge`) or ``None``.
        illumination: First guess of the input fields; estimated from the mean flux by default
            (:meth:`Illumination.from_mean_flux`).
        rank: Compute the rank of the Jacobian at the solution (``n_independent``; -1 when skipped).

    Returns:
        MatrixFit. The RMS residuals are computed on all the measurements given, whatever the selection and the
        smoothing used for the fit.
    """
    data = measurements if n_active is None else measurements.select(n_active)
    if smooth_sines:
        data = data.smooth_sines()
    weights = np.ones_like(data.intensities) if data.weights is None else np.asarray(data.weights)

    free = chip.free_parameters()
    names, shapes = [p.name for p in free], [p.matrix.shape for p in free]
    matrices = {p.name: p.matrix.copy() for p in free}
    lit = Illumination.from_mean_flux(data) if illumination is None else illumination
    if not fit_residual_injection:
        lit = Illumination(lit.E_on, np.zeros_like(lit.E_off))
    if fix_global_phase:
        lit = Illumination(
            lit.E_on * np.exp(-1j * np.angle(lit.E_on[0])), lit.E_off * np.exp(-1j * np.angle(lit.E_on[0]))
        )

    result = None
    for stage in stages:
        if stage not in STAGES:
            raise ValueError(f"unknown stage {stage!r}: use one of {', '.join(STAGES)}")
        layout = _Layout(
            chip.nb_inputs, names, shapes, **STAGES[stage], residual_injection=fit_residual_injection,
            fix_global_phase=fix_global_phase,
        )  # fmt: skip
        if not layout.illumination and not names:
            continue

        def residuals(x, layout=layout, lit=lit, matrices=matrices):
            trial_lit, trial_matrices = _from_vector(x, lit, matrices, layout)
            return ((model_intensities(chip, data, trial_lit, trial_matrices) - data.intensities) * weights).ravel()

        result = least_squares(
            residuals, _to_vector(lit, matrices, layout), method="trf", loss=loss, f_scale=f_scale, max_nfev=max_nfev
        )
        lit, matrices = _from_vector(result.x, lit, matrices, layout)

    fitted_intensities = model_intensities(chip, measurements, lit, matrices)
    if bound_spectral_norm:
        lit, matrices = bound_spectral_norms(lit, matrices)
    if gauge == "reference":
        lit, matrices = reference_gauge(chip, lit, matrices)
    elif gauge is not None:
        raise ValueError(f"unknown gauge {gauge!r}: use 'reference' or None")
    after = model_intensities(chip, measurements, lit, matrices)
    if not np.allclose(after, fitted_intensities, rtol=1e-8, atol=1e-10 * np.abs(fitted_intensities).max()):
        raise RuntimeError("the gauge changed the intensities: the chip does not satisfy the assumptions of the gauge")

    residuals_all = after - measurements.intensities
    n_independent, n_parameters = (-1, 0)
    if rank:
        n_independent, n_parameters = independent_parameters(chip, data, lit, matrices, fit_residual_injection)
    else:
        n_parameters = 2 * chip.nb_inputs * (2 if fit_residual_injection else 1) + sum(2 * s[0] * s[1] for s in shapes)
    return MatrixFit(
        chip=chip.with_matrices(matrices),
        first_guess=chip,
        illumination=lit,
        matrices=matrices,
        rms=_rms_by_n_active(residuals_all, measurements.n_active),
        residuals=residuals_all,
        n_parameters=n_parameters,
        n_independent=n_independent,
        cost=float(result.cost) if result is not None else 0.0,
        nfev=int(result.nfev) if result is not None else 0,
        success=bool(result.success) if result is not None else True,
        message=str(result.message) if result is not None else "nothing to fit",
        settings={
            "stages": list(stages),
            "smooth_sines": smooth_sines,
            "n_active": None if n_active is None else list(n_active),
            "fit_residual_injection": fit_residual_injection,
            "fix_global_phase": fix_global_phase,
            "loss": loss,
            "f_scale": f_scale,
            "max_nfev": max_nfev,
            "bound_spectral_norm": bound_spectral_norm,
            "gauge": gauge,
        },
    )
