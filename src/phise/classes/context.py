"""Observation context: interferometer, target, observing conditions and the simulation of observations."""

import math
from copy import deepcopy
from copy import deepcopy as copy

import astropy.constants as const
import astropy.units as u
import matplotlib.pyplot as plt
import numba as nb
import numpy as np

try:
    import matplotlib.pyplot as plt

    from phise.modules import utils
except ImportError:
    pass
    try:
        plt.rcParams["image.origin"] = "lower"
    except Exception:
        pass
except Exception:
    plt = None
from io import BytesIO

from ..aliases import ascii_aliases, rename_aliases
from ..modules import phase
from ..modules.calibration import calibrate_gen as _calibrate_gen
from ..modules.calibration import calibrate_obs as _calibrate_obs
from ..modules.transmission_map import (
    get_transmission_map_gradient_norm as _get_transmission_map_gradient_norm,
)
from ..modules.transmission_map import (
    get_transmission_maps as _get_transmission_maps,
)
from ..modules.transmission_map import (
    get_unique_source_input_fields_jit,
)
from ..modules.transmission_map import (
    plot_analytical_transmission_maps as _plot_analytical_transmission_maps,
)
from ..modules.transmission_map import (
    plot_transmission_maps as _plot_transmission_maps,
)
from ..units import quantity
from .camera import _pixel_fractions

# Internal libs
from .interferometer import Interferometer
from .target import Target


@ascii_aliases(hour_angle_span="Δh", piston_rms="Γ")
class Context:
    """
    Observation context holding instrument, target and acquisition settings.

    Args:
        interferometer (Interferometer): Instrument and geometry.
        target (Target): Target definition (coordinates, flux, companions).
        h (u.Quantity): Local hour angle (central time) of the observation.
        Δh (u.Quantity): Time/Hour-angle span of the observation.
        Γ (u.Quantity): RMS cophasing error (length quantity).
        monochromatic (bool): If ``True``, use monochromatic approximation.
        name (str): Human-readable context name.
        seed (int | None): Seed of the random numbers (piston and detector noise). ``None`` draws fresh entropy.
    """

    __slots__ = (
        "_interferometer",
        "_target",
        "_h",
        "_Δh",
        "_Γ",
        "_name",
        "_monochromatic",
        "_seed",
        "_piston_rng",
        "_detector_rng",
    )

    def __init__(
        self,
        interferometer: Interferometer,
        target: Target,
        h: u.Quantity,
        Δh: u.Quantity,
        Γ: u.Quantity,
        monochromatic=False,
        name: str = "Unnamed Context",
        seed: int | np.random.SeedSequence | None = None,
    ):

        self.interferometer = interferometer
        self.target = target
        self.h = h
        self.Δh = Δh
        self.Γ = Γ
        self.monochromatic = monochromatic
        self.name = name
        self.seed = seed

    # To string ---------------------------------------------------------------

    def __str__(self) -> str:
        res = f'Context "{self.name}"\n'
        res += "  " + "\n  ".join(str(self.interferometer).split("\n")) + "\n"
        res += "  " + "\n  ".join(str(self.target).split("\n")) + "\n"
        res += f"  h: {self.h:.2g}\n"
        res += f"  Δh: {self.Δh:.2g}\n"
        res += f"  Γ: {self.Γ:.2g}"
        return res

    def __repr__(self) -> str:
        return self.__str__()

    # Interferometer property -------------------------------------------------

    @property
    def interferometer(self) -> Interferometer:
        """
        Interferometer used in this context.
        """
        return self._interferometer

    @interferometer.setter
    def interferometer(self, interferometer: Interferometer):
        if not isinstance(interferometer, Interferometer):
            raise TypeError("interferometer must be an Interferometer object")
        self._interferometer = copy(interferometer)
        self._interferometer._parent_ctx = self

    # Target property ---------------------------------------------------------

    @property
    def target(self) -> Target:
        """
        Target observed in this context.
        """
        return self._target

    @target.setter
    def target(self, target: Target):
        if not isinstance(target, Target):
            raise TypeError("target must be a Target object")
        self._target = copy(target)
        self._target._parent_ctx = self

    # Chip shortcut -----------------------------------------------------------

    @property
    def chip(self):
        return self.interferometer.chip

    @chip.setter
    def chip(self, chip):
        self.interferometer.chip = chip

    # Camera shortcut ---------------------------------------------------------

    @property
    def camera(self):
        return self.interferometer.camera

    @camera.setter
    def camera(self, camera):
        self.interferometer.camera = camera

    # Observation parameters --------------------------------------------------

    @property
    def h(self) -> u.Quantity:
        """Hour angle at the middle of the observation."""
        return self._h

    @h.setter
    def h(self, h: u.Quantity):
        self._h = quantity(h, u.hourangle, "h")

    @property
    def Δh(self) -> u.Quantity:
        """Hour-angle span of the observation (at least one exposure time)."""
        return self._Δh

    @Δh.setter
    def Δh(self, Δh: u.Quantity):
        Δh = quantity(Δh, u.hourangle, "Δh")
        e = self.interferometer.camera.e
        if Δh.to_value(u.hourangle) < e.to_value(u.hour):
            raise ValueError(f"Δh must be at least the exposure time ({e}), got {Δh}")
        self._Δh = Δh

    @property
    def Γ(self) -> u.Quantity:
        """RMS of the piston residual of each telescope (optical path, e.g. ``100 * u.nm``)."""
        return self._Γ

    @Γ.setter
    def Γ(self, Γ: u.Quantity):
        self._Γ = quantity(Γ, u.m, "Γ", nonnegative=True)

    # p property --------------------------------------------------------------

    @property
    def p(self) -> u.Quantity:
        """(Read-only) Projected telescope positions on the plane perpendicular to the line of sight.

        Computed from the current hour angle, latitude, declination and telescope positions. Shape
        ``(n_telescopes, 2)``: east and north components.
        """
        h = self.h.to(u.rad).value
        l = self.interferometer.l.to(u.rad).value
        δ = self.target.δ.to(u.rad).value
        r = np.array([t.r.to(u.m).value for t in self.interferometer.telescopes])
        return project_position_jit(r, h, l, δ) * u.m

    @p.setter
    def p(self, _):
        raise ValueError("p is read-only: it follows the hour angle, the target and the telescope positions.")

    # monochromatic property --------------------------------------------------

    @property
    def monochromatic(self) -> bool:
        """
        Whether to use the monochromatic approximation.
        """
        return self._monochromatic

    @monochromatic.setter
    def monochromatic(self, monochromatic: bool):
        if not isinstance(monochromatic, bool):
            raise TypeError("monochromatic must be a boolean")
        self._monochromatic = monochromatic

    # Name property -----------------------------------------------------------

    @property
    def name(self) -> str:
        """
        Human-readable context name.
        """
        return self._name

    @name.setter
    def name(self, name: str):
        if not isinstance(name, str):
            raise TypeError("name must be a string")
        self._name = name

    # Photon flux -------------------------------------------------------------

    @property
    def pf(self) -> u.Quantity:
        """(Read-only) Photon rate collected by each telescope, shape ``(n_telescopes,)``.

        For a flat spectral flux ``f`` over the band ``Δλ`` at wavelength ``λ``, a telescope of area ``a`` with a
        throughput ``η`` collects ``N = η f a Δλ λ / (h c)`` photons per second.
        """
        f = self.target.f.to(u.W / u.m**2 / u.nm)
        λ = self.interferometer.λ.to(u.m)
        Δλ = self.interferometer.Δλ.to(u.nm)
        a = np.array([t.a.to(u.m**2).value for t in self.interferometer.telescopes]) * u.m**2
        power = self.interferometer.η * f * a * Δλ
        return (power * λ / (const.h * const.c)).to(1 / u.s)

    @pf.setter
    def pf(self, pf: u.Quantity):
        raise ValueError("pf is read-only: it follows the target flux, the band and the telescope areas.")

    def _update_p(self):
        """Kept for scripts written for version 0.1: ``p`` is now computed on demand."""

    def _update_pf(self):
        """Kept for scripts written for version 0.1: ``pf`` is now computed on demand."""

    # Random numbers ----------------------------------------------------------

    @property
    def seed(self):
        """Seed of the random numbers of this context.

        Setting it restarts independent streams: one for the atmospheric piston, one for the detector noise, and
        one that reseeds the camera of the interferometer (its master dark is acquired again). Changing the camera
        therefore does not change the piston of the following frames.
        """
        return self._seed

    @seed.setter
    def seed(self, seed):
        self._seed = seed
        self._piston_rng, self._detector_rng, camera_rng = np.random.default_rng(seed).spawn(3)
        self.camera.reseed(camera_rng)

    def __deepcopy__(self, memo):
        """Copy every component; the copy gets its own random streams, derived from those of the original.

        Sharing the state of the generators would make copies draw exactly the same noise (for instance the H0
        and H1 contexts of a detection study); deriving them keeps runs reproducible.
        """
        other = type(self).__new__(type(self))
        memo[id(self)] = other
        for slot in type(self).__slots__:
            object.__setattr__(other, slot, deepcopy(getattr(self, slot), memo))
        other._piston_rng = self._piston_rng.spawn(1)[0]
        other._detector_rng = self._detector_rng.spawn(1)[0]
        return other

    # Saving ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """JSON-compatible description of this context (see :mod:`phise.io`)."""
        from ..io import context_to_dict

        return context_to_dict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Context":
        """Context described by the output of :meth:`to_dict`."""
        from ..io import context_from_dict

        return context_from_dict(data)

    def save(self, path) -> None:
        """Write this context to a JSON file."""
        from ..io import save_context

        save_context(self, path)

    @classmethod
    def load(cls, path) -> "Context":
        """Read a context written by :meth:`save`."""
        from ..io import load_context

        return load_context(path)

    # Copies ------------------------------------------------------------------

    def copy(self) -> "Context":
        """Independent copy of this context and of all its components."""
        return copy(self)

    def replace(self, **changes) -> "Context":
        """Copy of this context with some of its parameters changed.

        Example: ``ctx.replace(h=1 * u.hourangle, Γ=10 * u.nm)``. Accepted names: ``interferometer``, ``target``,
        ``h``, ``Δh``, ``Γ``, ``monochromatic``, ``name``, ``seed``, and the ASCII aliases.
        """
        changes = rename_aliases(changes, self.ASCII_ALIASES)
        allowed = ("interferometer", "target", "h", "Δh", "Γ", "monochromatic", "name", "seed")
        unknown = sorted(set(changes) - set(allowed))
        if unknown:
            raise TypeError(f"unknown context parameter(s): {', '.join(unknown)}; accepted: {', '.join(allowed)}")
        other = self.copy()
        for name, value in changes.items():
            setattr(other, name, value)
        return other

    def get_reference_exposure_time(
        self,
        target_adu_fraction: float = 1,
        include_dark_current: bool = True,
    ) -> u.Quantity:
        """Compute a reference exposure time for stellar acquisition.

        This helper estimates an exposure time that places a detector pixel
        at a chosen fraction of full-well capacity, assuming **perfect
        coupling** of all stellar photons into a single output (ideal fiber
        coupling scenario). This avoids dependence on chip imperfections or
        interferometer coherence.

        The stellar electron rate on the **central pixel** is computed as:
            electron_rate = (total_photon_flux) × (central_pixel_fraction)
                            × (quantum_efficiency) [+ dark_current]

        where total_photon_flux = sum(pf) is the combined flux from all telescopes,
        and central_pixel_fraction is the integral of the 2D Gaussian spot over
        the brightest pixel, with ``sigma = camera.spot_size`` in pixel units
        (1 for a single photometric pixel).

        Args:
            target_adu_fraction (float): Target fraction of pixel full-well
                capacity, in ``(0, 1]``.
            include_dark_current (bool): If ``True``, include the mean dark
                current contribution per pixel in the electron budget.

        Returns:
            u.Quantity: Reference exposure time in seconds.

        Raises:
            ValueError: If ``target_adu_fraction`` is outside ``(0, 1]`` or
                if the resulting electron rate is not strictly positive.
            TypeError: If ``target_adu_fraction`` is not numeric.

        Notes:
            This calculation assumes 100% coupling efficiency (all stellar
            photons reach one output). In practice, chip efficiency and
            interferometric visibility will be lower.

            If exposure time exceeds dark saturation threshold (≈ fwc/dc),
            a warning is issued.
        """

        if not isinstance(target_adu_fraction, (float, int)):
            raise TypeError("target_adu_fraction must be a float")

        target_adu_fraction = float(target_adu_fraction)
        if target_adu_fraction <= 0.0:
            raise ValueError("target_adu_fraction must be >= 0")
        # Target ADU can be > 1 to allow going above camera saturation

        # Total photon flux from all telescopes (ideal coupling: all photons
        # reach one output).
        total_photon_flux = float(np.sum(self.pf).to(1 / u.s).value)

        # Fraction of the output falling on the brightest pixel: the central one for an odd grid, the whole
        # output for a single photometric pixel (same pixel model as the camera).
        central_pixel_fraction = float(np.max(_pixel_fractions(self.camera.resolution, self.camera.spot_size)))

        # Electron rate on central pixel = photons/s in central pixel × QE
        # [+ dark current].
        electron_rate = total_photon_flux * central_pixel_fraction * self.camera.qe

        if include_dark_current:
            electron_rate += self.camera.dc

        if electron_rate <= 0:
            raise ValueError("Computed electron rate must be strictly positive")

        # Exposure time to reach target fraction of full-well capacity.
        target_electrons = target_adu_fraction * self.camera.fwc
        exposure_seconds = float(target_electrons / electron_rate)

        # Warn if exposure approaches dark saturation threshold.
        dark_sat_threshold = float(self.camera.fwc / self.camera.dc) if self.camera.dc > 0 else math.inf
        if exposure_seconds > dark_sat_threshold:
            import warnings

            warnings.warn(
                f"Exposure time {exposure_seconds:.4e}s exceeds dark saturation "
                f"threshold ({dark_sat_threshold:.4e}s). Image will be dominated by "
                f"dark current.",
                UserWarning,
            )

        return exposure_seconds * u.s

    # Plot projected positions over the time ----------------------------------

    def plot_projected_positions(
        self,
        N: int = 11,
        return_image=False,
        save_as: str = None,
        ax=None,
    ):
        """Plot the projected telescope positions over the observation.

        Args:
            N (int): Number of hour angles to plot.
            return_image (bool): If ``True``, return a PNG image buffer instead of the figure.
            save_as (str): Path to save the plot.
            ax (matplotlib.axes.Axes, optional): Axes to draw on; a new figure by default.

        Returns:
            matplotlib.figure.Figure | bytes: The figure, or PNG bytes when ``return_image=True``.
        """
        fig, ax = plt.subplots() if ax is None else (ax.figure, ax)

        h_range = np.linspace(self.h - self.Δh / 2, self.h + self.Δh / 2, N, endpoint=True)

        # Plot UT trajectory
        for i, h in enumerate(h_range):
            ctx = copy(self)
            ctx.h = h
            for j, (x, y) in enumerate(ctx.p):
                ax.scatter(
                    x,
                    y,
                    label=f"Telescope {j + 1}" if i == len(h_range) - 1 else None,
                    color=f"C{j}",
                    s=1 + 14 * i / len(h_range),
                )

        for x, y in self.p:
            ax.scatter(x, y, color="black", marker="+")

        ax.set_aspect("equal")
        ax.set_xlabel(f"x [{self.p.unit}]")
        ax.set_ylabel(f"y [{self.p.unit}]")
        ax.set_title(f"Projected telescope positions over the time ({ctx.Δh.to(u.hourangle).value * u.h} long)")
        ax.legend()

        if save_as:
            utils.save_plot(save_as, "projected_positions.png", fig=fig)
        if return_image:
            buffer = BytesIO()
            fig.savefig(buffer, format="png")
            plt.close(fig)
            return buffer.getvalue()
        return fig

    # Transmission maps -------------------------------------------------------

    def get_transmission_maps(self, N: int):
        """See :func:`phise.modules.transmission_map.get_transmission_maps`."""
        return _get_transmission_maps(self, N=N)

    def get_transmission_map_gradient_norm(self, N: int):
        """See :func:`phise.modules.transmission_map.get_transmission_map_gradient_norm`."""
        return _get_transmission_map_gradient_norm(self, N=N)

    def plot_transmission_maps(self, N: int = 100, return_plot: bool = False, grad=False, save_as=None):
        """See :func:`phise.modules.transmission_map.plot_transmission_maps`."""
        return _plot_transmission_maps(self, N=N, return_plot=return_plot, grad=grad, save_as=save_as)

    def plot_analytical_transmission_maps(self, N: int, return_plot: bool = False, save_as=None):
        """See :func:`phise.modules.transmission_map.plot_analytical_transmission_maps`."""
        return _plot_analytical_transmission_maps(self, N=N, return_plot=return_plot, save_as=save_as)

    # Distributions -----------------------------------------------------------

    def plot_distributions(self, samples: int = 1000, ctx_h0=None) -> None:

        if ctx_h0 is not None and (
            ctx_h0.chip._raw_output_labels != self.chip._raw_output_labels
            or ctx_h0.chip._processed_output_labels != self.chip._processed_output_labels
        ):
            raise ValueError("ctx_h0 must have the same chip configuration as this context")

        # Keeping only the mid observation
        ctx_h1 = copy(self)
        ctx_h1.Δh = ctx_h1.camera.e.to(u.hour).value * u.hourangle
        if ctx_h0 is not None:
            ctx_h0 = copy(ctx_h0)
            ctx_h0.Δh = ctx_h0.camera.e.to(u.hour).value * u.hourangle

        nb_raw = self.interferometer.chip.nb_raw_outputs
        nb_proc = self.interferometer.chip.nb_processed_outputs

        data_h1 = np.empty((samples, nb_raw + nb_proc))
        if ctx_h0 is not None:
            data_h0 = np.empty((samples, nb_raw + nb_proc))

        outs = ctx_h1.observation_serie(n=samples)[:, 0, :]
        data_h1[:, :nb_raw] = outs
        for i in range(samples):
            data_h1[i, nb_raw:] = ctx_h1.chip.process_outputs(outs[i])
        if ctx_h0 is not None:
            outs = ctx_h0.observation_serie(n=samples)[:, 0, :]
            data_h0[:, :nb_raw] = outs
            for i in range(samples):
                data_h0[i, nb_raw:] = ctx_h0.chip.process_outputs(outs[i])

        fig, axs = plt.subplots(1, nb_raw + nb_proc, figsize=((nb_raw + nb_proc) * 5, 5))
        for o in range(nb_raw + nb_proc):
            ax = axs[o]
            if ctx_h0 is not None:
                ax.hist(
                    data_h0[:, o],
                    bins=30,
                    alpha=0.5,
                    label=f"{ctx_h0.name} - {ctx_h0.chip._raw_output_labels[o] if o < nb_raw else ctx_h0.chip._processed_output_labels[o - nb_raw]}",
                )
            ax.hist(
                data_h1[:, o],
                bins=30,
                alpha=0.5,
                label=f"{ctx_h1.name} - {ctx_h1.chip._raw_output_labels[o] if o < nb_raw else ctx_h1.chip._processed_output_labels[o - nb_raw]}",
            )
            ax.set_title(
                f"Distribution of {ctx_h1.chip._raw_output_labels[o] if o < nb_raw else ctx_h1.chip._processed_output_labels[o - nb_raw]}"
            )
            ax.set_xlabel("Flux")
            ax.set_ylabel("Count")
            ax.legend()

    # Input fields ------------------------------------------------------------

    def get_input_fields(self) -> np.ndarray[complex]:
        """Get complex amplitudes of the signals acquired by the telescopes.

        Returns:
            np.ndarray[complex]: Array of shape (n_companions + 1, n_telescopes).
        """

        input_fields = []
        λ = self.interferometer.λ.to(u.m).value
        p = self.p.to(u.m).value  # Projected telescope positions
        pf = self.pf.to(1 / u.s).value  # Photon flux from the star for each telescope

        # Star input fields
        input_fields.append(get_unique_source_input_fields_jit(a=pf, ρ=0, θ=0, λ=λ, p=p))

        # Companion input fields
        for c in self.target.companions:
            pf_c = pf * c.c  # Photon flux from the companion for each telescope
            input_fields.append(
                get_unique_source_input_fields_jit(a=pf_c, ρ=c.ρ.to(u.rad).value, θ=c.θ.to(u.rad).value, λ=λ, p=p)
            )

        return np.array(input_fields, dtype=np.complex128)

    # H range -----------------------------------------------------------------

    def get_h_range(self) -> np.ndarray[float]:
        """Get the hour-angle range of the observation.

        Returns:
            np.ndarray[float]: Hour angle values.
        """

        nb_obs_per_night = int(self.Δh.to(u.hourangle).value // self.interferometer.camera.e.to(u.hour).value)

        if nb_obs_per_night < 1:
            nb_obs_per_night = 1

        h_range = np.linspace(self.h - self.Δh / 2, self.h + self.Δh / 2, nb_obs_per_night)
        return h_range

    # Observation -------------------------------------------------------------

    def _draw_pistons(self, upstream_pistons: u.Quantity | None, rng: np.random.Generator) -> np.ndarray:
        """Piston of each telescope in nm: the given values, or a random draw of RMS ``Γ``."""
        if upstream_pistons is not None:
            return upstream_pistons.to(u.nm).value
        return rng.normal(0, self.Γ.to(u.nm).value, size=len(self.interferometer.telescopes))

    def _output_rates(self, pistons: np.ndarray) -> np.ndarray:
        """Noiseless photon rate of each chip output (photons/s) at the central wavelength.

        The star and every companion are propagated separately through the chip; being mutually incoherent, their
        output intensities add up.
        """
        λ = self.interferometer.λ
        rates = np.zeros(self.interferometer.chip.nb_raw_outputs)
        for ψ in self.get_input_fields():
            ψ = phase.shift_jit(ψ, pistons, λ.to(u.nm).value)
            rates += np.abs(self.interferometer.chip.get_output_fields(ψ=ψ, λ=λ)) ** 2
        return rates

    def _band_output_rates(self, pistons: np.ndarray, spectral_samples: int) -> np.ndarray:
        """Noiseless photon rate of each output integrated over the band (photons/s).

        The band is sampled at ``spectral_samples`` wavelengths. At each of them the photon rates of a 1 nm wide band
        are computed; integrating these spectral densities over the band (trapezoidal rule, in nm) gives the photon
        rates of the whole band. The pistons are the same at every wavelength (achromatic optical path).
        """
        λ_range = np.linspace(
            self.interferometer.λ - self.interferometer.Δλ / 2,
            self.interferometer.λ + self.interferometer.Δλ / 2,
            spectral_samples,
        )
        densities = np.empty((spectral_samples, self.interferometer.chip.nb_raw_outputs))
        for i, λ in enumerate(λ_range):
            ctx_mono = copy(self)
            ctx_mono.interferometer.λ = λ
            ctx_mono.interferometer.Δλ = 1 * u.nm
            densities[i] = ctx_mono._output_rates(pistons)
        return np.trapezoid(densities, λ_range.to(u.nm).value, axis=0)

    def _detect(self, rates: np.ndarray, mode: str, rng: np.random.Generator):
        """Detect each output with the camera: one exposure per output (``rates`` in photons/s)."""
        camera = self.interferometer.camera
        # The camera only uses the total intensity of the field it receives.
        fields = [np.array([np.sqrt(rate) + 0j]) for rate in rates]
        if mode == "flux":
            return np.array([camera.get_flux(field, rng) for field in fields])
        if mode not in ("image", "demo"):
            raise ValueError(f"Unknown mode '{mode}'. Expected 'flux', 'image', or 'demo'.")
        images = np.array([camera.get_image(field, rng) for field in fields])
        return images if mode == "image" else self._demo_figure(images)

    def _demo_figure(self, images: np.ndarray):
        """Figure with the detector image of each output."""
        nb_outs = len(images)
        labels = self.interferometer.chip._raw_output_labels
        ncols = min(nb_outs, 5)
        nrows = (nb_outs + ncols - 1) // ncols
        fig, axs = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows))
        axs = np.array(axs).reshape(-1)
        for o in range(nb_outs):
            im = axs[o].imshow(images[o], origin="lower", cmap="hot")
            axs[o].set_title(labels[o] if o < len(labels) else f"Output {o}")
            axs[o].axis("off")
            fig.colorbar(im, ax=axs[o], fraction=0.046, pad=0.04)
        for o in range(nb_outs, len(axs)):
            axs[o].axis("off")
        fig.tight_layout()
        return fig

    def observe_monochromatic(
        self, upstream_pistons: u.Quantity = None, mode: str = "flux", rng: np.random.Generator | None = None
    ):
        """Observe the target with the monochromatic approximation.

        All the photons of the band are propagated at the central wavelength.

        Args:
            upstream_pistons (Optional[u.Quantity]): If provided, use this static
                OPD error instead of random atmospheric piston. Shape: (n_telescopes,)
            mode (str): Output mode. Supported values are ``'flux'`` (total
                photon counts per output), ``'image'`` (camera images per
                output with shape ``(nb_outputs, resolution, resolution)``),
                and ``'demo'`` (matplotlib Figure showing output images).
            rng (Optional[numpy.random.Generator]): Generator for this observation; the streams of the context by
                default.

        Returns:
            np.ndarray[float] | np.ndarray[int] | matplotlib.figure.Figure:
                Depends on ``mode``.
        """
        piston_rng, detector_rng = self._streams(rng)
        rates = self._output_rates(self._draw_pistons(upstream_pistons, piston_rng))
        return self._detect(rates, mode, detector_rng)

    def observe(
        self,
        spectral_samples=5,
        upstream_pistons: u.Quantity = None,
        mode: str = "flux",
        rng: np.random.Generator | None = None,
    ):
        """Observe the target in this context.

        In polychromatic mode, the noiseless photon rates of each output are integrated over the band, then the
        camera detects each output once.

        Args:
            spectral_samples (int): Number of spectral samples (polychromatic mode only, default: 5).
            upstream_pistons (Optional[u.Quantity]): If provided, use this static
                OPD error instead of random atmospheric piston. Shape: (n_telescopes,)
            mode (str): Output mode. Supported values are ``'flux'`` (total
                photon counts per output), ``'image'`` (camera images per
                output integrated over bandwidth, shape
                ``(nb_outputs, resolution, resolution)``), and ``'demo'``
                (matplotlib Figure showing output images).
            rng (Optional[numpy.random.Generator]): Generator for this observation; the streams of the context by
                default.

        Returns:
            np.ndarray[float] | np.ndarray[int] | matplotlib.figure.Figure:
                Depends on ``mode``.
        """
        if self.monochromatic:
            return self.observe_monochromatic(upstream_pistons=upstream_pistons, mode=mode, rng=rng)
        piston_rng, detector_rng = self._streams(rng)
        rates = self._band_output_rates(self._draw_pistons(upstream_pistons, piston_rng), spectral_samples)
        return self._detect(rates, mode, detector_rng)

    def _streams(self, rng: np.random.Generator | None) -> tuple[np.random.Generator, np.random.Generator]:
        """Generators of the piston and of the detector: the given one for both, or the streams of the context."""
        if rng is not None:
            return rng, rng
        return self._piston_rng, self._detector_rng

    def observation_serie(
        self,
        n: int = 1,
    ) -> np.ndarray[int]:
        """Generate a series of observations in this context.

        Args:
            n (int): Number of nights (observations per given hour angle).

        Returns:
            np.ndarray[int]: Array of shape (n, nb_hour_angles, nb_outputs)
        """

        # Get hour angle range
        h_range = self.get_h_range()

        # Initialize output array
        nb_outs = self.interferometer.chip.nb_raw_outputs
        outs = np.empty((n, len(h_range), nb_outs))

        # Observe for each hour angle
        for h_i, h in enumerate(h_range):
            ctx = copy(self)
            ctx.h = h

            # Observe n nights at this hour angle
            for n_i in range(n):
                outs[n_i, h_i, :] = ctx.observe()

        return outs

    # Genetic calibration -----------------------------------------------------

    def calibrate_gen(
        self,
        β: float,
        verbose: bool = False,
        plot: bool = False,
        figsize: tuple = (10, 10),
        save_as=None,
    ) -> dict:
        """Optimize phase shifter offsets to maximize nulling performance.

        .. deprecated:: 1.0
            Use :func:`phise.modules.calibration.calibrate_gen` directly instead.

        Args:
            β (float): Decay factor for the step size (0.5 <= β < 1).
            verbose (bool): If ``True``, print optimization progress.
            plot (bool): If ``True``, plot the optimization process.
            figsize (tuple): Figure size for plots.
            save_as (str): Path to save the plot if plot is True.

        Returns:
            dict: Dictionary with optimization history (depth, shifters).
        """
        return _calibrate_gen(self, β, verbose=verbose, plot=plot, figsize=figsize, save_as=save_as)

    # Obstruction calibration -------------------------------------------------

    def calibrate_obs(
        self,
        n: int = 1_000,
        plot: bool = False,
        figsize: tuple[int] = (30, 20),
        save_as=None,
    ):
        """Optimize calibration via least squares sampling.

        .. deprecated:: 1.0
            Use :func:`phise.modules.calibration.calibrate_obs` directly instead.

        Args:
            n (int): Number of sampling points for least squares.
            plot (bool): If ``True``, plot the optimization process.
            figsize (tuple[int]): Figure size for plots.
            save_as (str): Path to save the plot if plot is True.

        Returns:
            None | Context: New context with optimized kernel nuller (if implemented to return).
        """
        return _calibrate_obs(self, n=n, plot=plot, figsize=figsize, save_as=save_as)


# ==============================================================================
# Number functions
# ==============================================================================

# Projected position ----------------------------------------------------------


@nb.njit()
def project_position_jit(
    r: np.ndarray[float],
    h: float,
    l: float,
    δ: float,
) -> np.ndarray[float]:
    """
    Project the telescope position in a plane perpendicular to the line of sight.

    Parameters
    ----------
    - r: Array of telescope positions (in meters)
    - h: Hour angle (in radian)
    - l: Latitude (in radian)
    - δ: Declination (in radian)

    Returns
    -------
    - Array of projected telescope positions (same shape and unit as p)
    """

    M = np.array(
        [
            [-np.sin(l) * np.sin(h), np.cos(h)],
            [np.sin(l) * np.cos(h) * np.sin(δ) + np.cos(l) * np.cos(δ), np.sin(h) * np.sin(δ)],
        ]
    )

    p = np.empty_like(r)
    for i, (x, y) in enumerate(r):
        p[i] = M @ np.array([y, x])

    return p


# Transmission maps -----------------------------------------------------------
# Moved to phise.modules.transmission_map — kept here only as re-exports for
# any legacy code that imported them directly from this module.
from ..modules.transmission_map import (  # noqa: F401  (re-export)
    get_analytical_transmission_map_jit,
    get_transmission_map_jit,
)
