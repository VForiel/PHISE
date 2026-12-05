"""Detection of companions from the outputs of a nuller: test statistics, ROC curves, power, confidence intervals.

A test statistic compares a sample of outputs (for instance a kernel over a night) with a reference sample taken
without companion; large values point to a companion. Given the values of a statistic under H0 (star alone) and
under H1 (star and companion), :func:`roc_curve` gives the detection probability as a function of the false-alarm
probability, :func:`auc` its area and :func:`power` the detection probability at a given false-alarm rate.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy import optimize, stats

from .engine import processing_matrix
from .units import to_value

# Test statistics ----------------------------------------------------------------------------------------------------


def mean_shift(sample: np.ndarray, reference: np.ndarray) -> float:
    """|mean(sample) - mean(reference)|."""
    return float(abs(np.mean(sample) - np.mean(reference)))


def median_shift(sample: np.ndarray, reference: np.ndarray) -> float:
    """|median(sample) - median(reference)|: robust to the heavy tails of kernels under piston."""
    return float(abs(np.median(sample) - np.median(reference)))


def mean_absolute_value(sample: np.ndarray, reference: np.ndarray) -> float:
    """mean(|sample|) - mean(|reference|): sensitive to a widening of the distribution."""
    return float(np.mean(np.abs(sample)) - np.mean(np.abs(reference)))


def kolmogorov_smirnov(sample: np.ndarray, reference: np.ndarray) -> float:
    """Two-sample Kolmogorov-Smirnov distance."""
    result: Any = stats.ks_2samp(sample, reference)
    return float(result.statistic)


def cramer_von_mises(sample: np.ndarray, reference: np.ndarray) -> float:
    """Two-sample Cramér-von Mises criterion."""
    return float(stats.cramervonmises_2samp(sample, reference).statistic)


def anderson_darling(sample: np.ndarray, reference: np.ndarray) -> float:
    """k-sample Anderson-Darling statistic."""
    with warnings.catch_warnings():  # only the statistic is used, not its p-value
        warnings.simplefilter("ignore")
        result: Any = stats.anderson_ksamp([sample, reference], variant="midrank")
    return float(result.statistic)


def wasserstein(sample: np.ndarray, reference: np.ndarray) -> float:
    """First Wasserstein distance between the two samples."""
    return float(stats.wasserstein_distance(sample, reference))


def cauchy_likelihood_ratio(sample: np.ndarray, reference: np.ndarray | None = None) -> float:
    """Generalised likelihood ratio ``2 log Λ`` of a Cauchy model whose location is free (H1) or zero (H0).

    Kernels under H0 are centred on zero with heavy tails, well described by a Cauchy law (thesis, chapter 3). The
    scale is fitted under both hypotheses. Under H0, ``2 log Λ`` follows a χ² law with one degree of freedom
    (Wilks 1938). ``reference`` is accepted for a uniform interface and not used.
    """
    sample = np.asarray(sample, dtype=float)

    def log_likelihood(location: float, log_scale: float) -> float:
        return float(np.sum(stats.cauchy.logpdf(sample, loc=location, scale=np.exp(log_scale))))

    spread = np.log(stats.iqr(sample) / 2 + 1e-300)
    free = optimize.minimize(
        lambda p: -log_likelihood(p[0], p[1]), x0=[np.median(sample), spread], method="Nelder-Mead"
    )
    centred = optimize.minimize_scalar(lambda s: -log_likelihood(0.0, s), bracket=(spread - 1, spread + 1))
    return float(max(2 * (centred.fun - free.fun), 0.0))


STATISTICS: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
    "mean": mean_shift,
    "median": median_shift,
    "mean absolute value": mean_absolute_value,
    "Kolmogorov-Smirnov": kolmogorov_smirnov,
    "Cramér-von Mises": cramer_von_mises,
    "Anderson-Darling": anderson_darling,
    "Wasserstein": wasserstein,
    "Cauchy likelihood ratio": cauchy_likelihood_ratio,
}
"""Test statistics with the interface ``statistic(sample, reference) -> float``."""


# ROC curves ---------------------------------------------------------------------------------------------------------


def roc_curve(h0: np.ndarray, h1: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Empirical ROC curve of a statistic: false-alarm and detection probabilities for every threshold.

    Args:
        h0: Values of the statistic without companion.
        h1: Values of the statistic with companion.

    Returns:
        pfa, pdet, thresholds: probabilities of ``value > threshold`` under H0 and H1, from the highest threshold
        (0, 0) to the lowest (1, 1).
    """
    h0, h1 = np.sort(np.asarray(h0, dtype=float)), np.sort(np.asarray(h1, dtype=float))
    thresholds = np.concatenate([[np.inf], np.unique(np.concatenate([h0, h1]))[::-1], [-np.inf]])
    pfa = 1 - np.searchsorted(h0, thresholds, side="right") / len(h0)
    pdet = 1 - np.searchsorted(h1, thresholds, side="right") / len(h1)
    return pfa, pdet, thresholds


def auc(pfa: np.ndarray, pdet: np.ndarray) -> float:
    """Area under a ROC curve (trapezoidal rule): 0.5 for a useless statistic, 1 for a perfect one."""
    return float(np.sum(np.diff(pfa) * (pdet[1:] + pdet[:-1]) / 2))


def auc_of(h0: np.ndarray, h1: np.ndarray) -> float:
    """Area under the ROC curve of the values ``h0`` and ``h1`` of a statistic."""
    return auc(*roc_curve(h0, h1)[:2])


def power(h0: np.ndarray, h1: np.ndarray, false_alarm_rate: float = 0.01) -> float:
    """Detection probability with the threshold that gives the false-alarm rate ``false_alarm_rate`` under H0."""
    threshold = np.quantile(h0, 1 - false_alarm_rate)
    return float(np.mean(np.asarray(h1) > threshold))


def bootstrap_interval(
    metric: Callable[[np.ndarray, np.ndarray], float],
    h0: np.ndarray,
    h1: np.ndarray,
    n: int = 1000,
    confidence: float = 0.95,
    rng: np.random.Generator | int | None = None,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval of ``metric(h0, h1)`` (``auc_of``, ``power``…)."""
    rng = np.random.default_rng(rng)
    h0, h1 = np.asarray(h0), np.asarray(h1)
    values = [metric(rng.choice(h0, len(h0)), rng.choice(h1, len(h1))) for _ in range(n)]
    tail = (1 - confidence) / 2
    low, high = np.quantile(values, [tail, 1 - tail])
    return float(low), float(high)


# Detection limits ---------------------------------------------------------------------------------------------------


def contrast_limit(
    ctx,
    separations,
    position_angle=None,
    statistic: Callable[[np.ndarray, np.ndarray], float] = median_shift,
    kernel: int | None = None,
    n_frames: int = 1000,
    n_trials: int = 500,
    false_alarm_rate: float = 0.01,
    detection_probability: float = 0.5,
    contrasts: tuple[float, float] = (1e-10, 1.0),
    rng: np.random.Generator | int | None = None,
):
    """Smallest contrast detected with probability ``detection_probability`` at ``false_alarm_rate``, per separation.

    For each trial, ``statistic`` compares ``n_frames`` kernel values with a reference series taken without
    companion. Kernel series with a companion of contrast ``c`` are the series without companion plus ``c`` times
    the kernel signal of a companion of contrast 1, computed frame by frame with its own pistons; the photon noise
    of the companion is neglected, which holds at high contrast. The contrast is found by bisection in ``log c``.

    Args:
        ctx: Context; its companions are ignored.
        separations: Angular separations of the companion.
        position_angle: Position angle of the companion (0 by default).
        statistic: Test statistic, ``statistic(sample, reference) -> float`` (see ``STATISTICS``).
        kernel: Index of the processed output used; the one with the largest signal at the first separation by
            default.
        n_frames, n_trials: Frames per series and number of series per hypothesis.
        false_alarm_rate, detection_probability: Detection criterion.
        contrasts: Search interval of the contrast.
        rng: Seed or generator.

    Returns:
        Result: ``separations`` (mas) and ``contrast`` (limit for each separation, NaN if above the interval).
    """
    import astropy.units as u

    from .classes.companion import Companion
    from .results import Result

    rng = np.random.default_rng(rng)
    separations = u.Quantity(np.atleast_1d(u.Quantity(separations).to_value(u.mas)), u.mas)
    position_angle = 0 * u.deg if position_angle is None else position_angle
    h0 = ctx.copy()
    h0.target.companions = []
    h0.seed = int(rng.integers(2**32))
    total = n_frames * n_trials
    noise = h0.simulate(n_frames=total + n_frames)["kernels"][0]  # last n_frames: reference series
    to_detected = h0.camera.e.to_value(u.s) * (1.0 if h0.camera.ideal else h0.camera.qe / h0.camera.gain)
    kernels = processing_matrix(h0.chip)
    n_telescopes = len(h0.interferometer.telescopes)

    def companion_signal(ρ) -> np.ndarray:
        """Kernel signal of a companion of contrast 1 at separation ρ for every frame, shape (total, n_kernels)."""
        with_companion = h0.copy()
        with_companion.target.companions = [Companion(c=1.0, ρ=ρ, θ=position_angle)]
        δ = h0.piston.sample(total, n_telescopes, rng)
        signal = with_companion._noiseless_rates(δ, h0.h, 5) - h0._noiseless_rates(δ, h0.h, 5)
        return signal * to_detected @ kernels.T

    signals = [companion_signal(ρ) for ρ in separations]
    if kernel is None:
        kernel = int(np.argmax(np.mean(np.abs(signals[0]), axis=0)))
    series = noise[:total, kernel].reshape(n_trials, n_frames)
    reference = noise[total:, kernel]
    h0_values = np.array([statistic(trial, reference) for trial in series])

    def detected(c: float, signal: np.ndarray) -> bool:
        shifted = series + c * signal[:, kernel].reshape(n_trials, n_frames)
        h1_values = np.array([statistic(trial, reference) for trial in shifted])
        return power(h0_values, h1_values, false_alarm_rate) >= detection_probability

    limits = []
    for signal in signals:
        low, high = np.log10(contrasts[0]), np.log10(contrasts[1])
        if not detected(10**high, signal):
            limits.append(np.nan)
            continue
        for _ in range(30):
            middle = (low + high) / 2
            low, high = (low, middle) if detected(10**middle, signal) else (middle, high)
        limits.append(10**high)
    return Result(
        data={"separations": to_value(separations, u.mas), "contrast": np.array(limits)},
        axes={"separations": ("separation",), "contrast": ("separation",)},
        units={"separations": "mas", "contrast": ""},
        metadata={
            "kernel": kernel,
            "statistic": getattr(statistic, "__name__", str(statistic)),
            "false_alarm_rate": false_alarm_rate,
            "detection_probability": detection_probability,
            "n_frames": n_frames,
            "n_trials": n_trials,
        },
    )
