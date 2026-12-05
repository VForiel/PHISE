"""Calibration of the phase shifters of any chip by coordinate descent (thesis, chapter 2).

Each shifter in turn is moved by ``+Δφ`` and ``-Δφ``; the move is kept when it lowers the metric. After each pass
over the shifters, the step is multiplied by ``β`` (0.5 ≤ β < 1), from ``λ/4`` down to ``tolerance``. The default metric is the
sum of the dark outputs, which is unbiased, has the lowest variance and needs no division by the bright output
(thesis, chapter 2). The chip is evaluated without noise and without piston, so the calibration converges to the
best set points of the chip itself.
"""

from __future__ import annotations

import logging

import astropy.units as u
import numpy as np

from ...results import Result

logger = logging.getLogger(__name__)


def dark_sum(outputs: np.ndarray) -> float:
    """Sum of the dark outputs: every output but the first (bright) one."""
    return float(np.sum(outputs[1:]))


def coordinate_descent(
    ctx,
    β: float = 0.5,
    tolerance: u.Quantity = 1e-3 * u.nm,
    metric=dark_sum,
    shifters: list[int] | None = None,
) -> Result:
    """Calibrate the chip of ``ctx`` in place and return the history of the calibration.

    Args:
        ctx: Context whose chip is calibrated (its set points ``ctx.chip.φ`` are changed).
        β: Reduction factor of the step (0.5 ≤ β < 1).
        tolerance: Smallest step (optical path).
        metric: Function of the noiseless output intensities to minimise; :func:`dark_sum` by default.
        shifters: Indices of the shifters to move; all of them by default.

    Returns:
        Result: ``metric`` (value after each pass over the shifters) and ``φ`` (set points after each pass, nm).
    """
    if not 0.5 <= β < 1:
        raise ValueError(f"β must be in [0.5, 1), got {β}")
    chip = ctx.chip
    λ = ctx.interferometer.λ.to_value(u.nm)
    φ = chip.φ.to_value(u.nm).copy()
    moved = list(range(len(φ))) if shifters is None else list(shifters)

    def evaluate(set_points: np.ndarray) -> float:
        chip.φ = np.mod(set_points, λ) * u.nm  # set points are phases: modulo one wavelength
        return metric(ctx.noiseless_rates())

    best = evaluate(φ)
    history_metric, history_φ = [best], [φ.copy()]
    step = λ / 4
    while step > tolerance.to_value(u.nm):
        for k in moved:
            for move in (step, -step):
                trial = φ.copy()
                trial[k] += move
                value = evaluate(trial)
                if value < best:
                    φ, best = trial, value
                    break
        history_metric.append(best)
        history_φ.append(φ.copy())
        logger.info("step %.3g nm: metric %.4g", step, best)
        step *= β
    chip.φ = np.mod(φ, λ) * u.nm
    return Result(
        data={"metric": np.array(history_metric), "φ": np.mod(np.array(history_φ), λ)},
        axes={"metric": ("pass",), "φ": ("pass", "shifter")},
        units={"metric": "photon / s", "φ": "nm"},
        metadata={"method": "coordinate descent", "β": β},
    )
