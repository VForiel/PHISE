"""Random processes of the piston of each telescope.

A process gives the optical path added to each telescope for a sequence of frames: ``sample(n_frames,
n_telescopes, rng)`` returns an array in metres of shape ``(n_frames, n_telescopes)``. Telescopes are independent.

- :class:`WhitePiston`: independent Gaussian draws, the model of version 0.1 (default, of RMS ``Γ``);
- :class:`AR1Piston`: first-order autoregressive process, exponential autocorrelation;
- :class:`PSDPiston`: Gaussian process with a given power spectral density (spectral synthesis);
- :class:`SeriesPiston`: measured or externally simulated series, used as given.

The static cophasing error of the system (``Interferometer.ξ``) is added to every frame; it can be drawn
with :func:`draw_cophasing_error`.
"""

from __future__ import annotations

from collections.abc import Callable

import astropy.units as u
import numpy as np

from .units import quantity, to_value


def draw_cophasing_error(rms: u.Quantity, n_telescopes: int, seed=None) -> u.Quantity:
    """Static cophasing error of ``n_telescopes`` telescopes: centred Gaussian draws of RMS ``rms``, in nm.

    Args:
        rms: RMS optical path (e.g. ``10 * u.nm``).
        n_telescopes: Number of telescopes.
        seed: Seed or generator.
    """
    σ = to_value(quantity(rms, u.m, "rms", nonnegative=True), u.nm)
    return np.random.default_rng(seed).normal(0, σ, n_telescopes) * u.nm


class WhitePiston:
    """Independent Gaussian piston of RMS ``rms`` on every telescope and every frame."""

    correlated = False

    def __init__(self, rms: u.Quantity):
        self.rms = quantity(rms, u.m, "rms", nonnegative=True)

    def sample(self, n_frames: int, n_telescopes: int, rng: np.random.Generator) -> np.ndarray:
        return rng.normal(0, to_value(self.rms, u.m), (n_frames, n_telescopes))


class AR1Piston:
    """First-order autoregressive piston: ``x[k+1] = a x[k] + sqrt(1 - a²) σ ε[k]`` with ``a = exp(-Δt / τ)``.

    The process is stationary with variance ``σ²`` and autocorrelation ``exp(-|t| / τ)``; the first frame is drawn
    from the stationary distribution.

    Args:
        rms: Standard deviation ``σ`` (optical path).
        correlation_time: Correlation time ``τ``.
        frame_period: Time ``Δt`` between two frames.
    """

    correlated = True

    def __init__(self, rms: u.Quantity, correlation_time: u.Quantity, frame_period: u.Quantity):
        self.rms = quantity(rms, u.m, "rms", nonnegative=True)
        self.correlation_time = quantity(correlation_time, u.s, "correlation_time", positive=True)
        self.frame_period = quantity(frame_period, u.s, "frame_period", positive=True)

    def sample(self, n_frames: int, n_telescopes: int, rng: np.random.Generator) -> np.ndarray:
        σ = to_value(self.rms, u.m)
        a = np.exp(-(self.frame_period / self.correlation_time).decompose().value)
        x = np.empty((n_frames, n_telescopes))
        x[0] = rng.normal(0, σ, n_telescopes)
        innovations = rng.normal(0, σ * np.sqrt(1 - a**2), (n_frames, n_telescopes))
        for k in range(1, n_frames):
            x[k] = a * x[k - 1] + innovations[k]
        return x


class PSDPiston:
    """Gaussian piston with a one-sided power spectral density ``psd(f)`` (m²/Hz, ``f`` in Hz).

    Spectral synthesis: each Fourier component of the series gets a random phase and the amplitude given by the
    spectrum; frequencies run from ``1 / (n Δt)`` to the Nyquist frequency ``1 / (2 Δt)`` (no constant term). Use
    it for turbulence residuals after a fringe tracker, e.g. a von Kármán spectrum filtered above the tracker
    bandwidth.
    """

    correlated = True

    def __init__(self, psd: Callable[[np.ndarray], np.ndarray], frame_period: u.Quantity):
        self.psd = psd
        self.frame_period = quantity(frame_period, u.s, "frame_period", positive=True)

    def sample(self, n_frames: int, n_telescopes: int, rng: np.random.Generator) -> np.ndarray:
        dt = to_value(self.frame_period, u.s)
        f = np.fft.rfftfreq(n_frames, dt)
        df = 1 / (n_frames * dt)
        # irfft gives x_j = (1/n) [2 Σ_k Re(X_k exp(2iπjk/n)) + X_Nyquist (-1)^j]. With real and imaginary parts of
        # X_k of variance A_k², component k adds 4 A_k² / n² to the variance of the series; A_k = n sqrt(S_k df) / 2
        # makes it S_k df, so that the variance of the series is Σ S df (half a bin at the Nyquist frequency).
        amplitude = np.zeros_like(f)
        amplitude[1:] = n_frames * np.sqrt(self.psd(f[1:]) * df) / 2
        spectrum = amplitude[:, None] * (
            rng.normal(size=(len(f), n_telescopes)) + 1j * rng.normal(size=(len(f), n_telescopes))
        )
        if n_frames % 2 == 0:  # the Nyquist component is real
            spectrum[-1] = spectrum[-1].real * np.sqrt(2)
        return np.fft.irfft(spectrum, n=n_frames, axis=0)


class SeriesPiston:
    """Piston series given by the user, shape ``(n_frames, n_telescopes)``, used frame by frame."""

    correlated = True

    def __init__(self, series: u.Quantity):
        self.series = quantity(series, u.m, "series")

    def sample(self, n_frames: int, n_telescopes: int, rng: np.random.Generator) -> np.ndarray:
        values = to_value(self.series, u.m)
        if values.shape[0] < n_frames or values.shape[1] != n_telescopes:
            raise ValueError(
                f"the series has shape {values.shape}, {n_frames} frames of {n_telescopes} telescopes needed"
            )
        return values[:n_frames]
