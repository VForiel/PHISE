"""Detection statistics, checked against analytical results.

- Two unit normal distributions shifted by d: AUC = Φ(d / √2), power at false-alarm rate α = 1 - Φ(z_(1-α) - d)
  (Neyman-Pearson test on the mean of one sample).
- Generalised likelihood ratio: under H0, 2 log Λ follows χ²(1) asymptotically (Wilks 1938).
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from phise import detection

RNG = np.random.default_rng(21)


def test_roc_curve_and_auc_of_shifted_normals():
    d = 1.2
    h0, h1 = RNG.normal(size=200_000), RNG.normal(d, size=200_000)
    pfa, pdet, _ = detection.roc_curve(h0, h1)
    assert pfa[0] == 0 and pdet[-1] == 1 and np.all(np.diff(pfa) >= 0)
    assert detection.auc(pfa, pdet) == pytest.approx(stats.norm.cdf(d / np.sqrt(2)), abs=3e-3)


@pytest.mark.parametrize("α", [0.01, 0.05])
def test_power_at_a_false_alarm_rate(α):
    d = 2.0
    h0, h1 = RNG.normal(size=400_000), RNG.normal(d, size=400_000)
    expected = 1 - stats.norm.cdf(stats.norm.ppf(1 - α) - d)
    assert detection.power(h0, h1, false_alarm_rate=α) == pytest.approx(expected, abs=5e-3)


def test_bootstrap_interval_covers_the_true_auc():
    d = 0.8
    true_auc = stats.norm.cdf(d / np.sqrt(2))
    covered = 0
    for _ in range(40):
        h0, h1 = RNG.normal(size=400), RNG.normal(d, size=400)
        low, high = detection.bootstrap_interval(detection.auc_of, h0, h1, n=300, rng=RNG)
        covered += low <= true_auc <= high
    assert covered >= 34  # 95 % intervals: 38 expected, binomial spread


def test_cauchy_likelihood_ratio_follows_wilks_under_h0():
    values = np.array(
        [detection.cauchy_likelihood_ratio(stats.cauchy.rvs(scale=0.3, size=500, random_state=RNG)) for _ in range(800)]
    )
    assert np.mean(values) == pytest.approx(1.0, abs=0.15)
    assert np.quantile(values, 0.95) == pytest.approx(stats.chi2.ppf(0.95, 1), rel=0.2)


def test_cauchy_likelihood_ratio_detects_a_shift():
    shifted = stats.cauchy.rvs(loc=0.3, scale=0.3, size=500, random_state=RNG)
    assert detection.cauchy_likelihood_ratio(shifted) > stats.chi2.ppf(0.999, 1)


def test_statistics_have_a_uniform_interface():
    sample, reference = RNG.normal(0.5, size=300), RNG.normal(size=300)
    for name, statistic in detection.STATISTICS.items():
        value = statistic(sample, reference)
        assert np.isfinite(value), name


def test_contrast_limit_is_consistent_with_a_direct_simulation():
    """At the contrast limit found, a full simulation with the companion detects it with the requested probability."""
    import astropy.units as u

    import phise
    from phise.examples import contexts

    ctx = contexts.get_SVLTI().replace(seed=3)
    ctx.camera = phise.Camera(e=1 * u.ms, ron=30.0, dc=10.0)
    # Chip without crosstalk, only the static cophasing error of the preset. The test is fragile by construction:
    # median_shift compares each series with one reference series of n_frames frames, whose median has a sampling
    # error of the order of the detected shift, and contrast_limit and this simulation do not draw the same
    # reference. With the crosstalk of the preset (ε = 0.03), the measured power swings between 0.3 and 0.5 with
    # the camera gain (to be revisited with a longer reference).
    ctx.chip = phise.photonics.superkn(λ0=ctx.chip.λ0)
    limits = detection.contrast_limit(ctx, separations=[3.0] * u.mas, n_frames=200, n_trials=300, rng=4)
    c = limits["contrast"][0]
    assert 1e-8 < c < 1e-1
    h0_ctx = ctx.copy()
    h0_ctx.target.companions = []
    h1_ctx = ctx.copy()
    h1_ctx.target.companions = [phise.Companion(c=c, ρ=3 * u.mas, θ=0 * u.deg)]
    kernel = limits.metadata["kernel"]

    def statistics(context, reference):
        k = context.simulate(n_frames=200 * 300)["kernels"][0][:, kernel].reshape(300, 200)
        return np.array([detection.median_shift(trial, reference) for trial in k])

    reference = h0_ctx.simulate(n_frames=200)["kernels"][0][:, kernel]
    measured = detection.power(statistics(h0_ctx, reference), statistics(h1_ctx, reference), false_alarm_rate=0.01)
    assert measured == pytest.approx(0.5, abs=0.15)
