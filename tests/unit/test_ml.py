"""Machine learning in PHISE, with JAX: calibration and detection."""

from __future__ import annotations

import astropy.units as u
import numpy as np
import pytest

from phise import detection, ml, photonics

Λ = 1.55 * u.um


def test_network_learns_a_smooth_function():
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, (2000, 2))
    y = np.sin(2 * x[:, :1]) * x[:, 1:]
    params = ml.init_network([2, 32, 32, 1], rng)
    params, losses = ml.train(params, x, y, epochs=300, rng=rng)
    assert losses[-1] < 0.05 * losses[0]


def test_saved_networks_are_loaded_identically(tmp_path):
    params = ml.init_network([3, 8, 2], np.random.default_rng(1))
    ml.save(tmp_path / "net.npz", params, metadata={"note": "test"})
    loaded, metadata = ml.load(tmp_path / "net.npz")
    x = np.random.default_rng(2).normal(size=(5, 3))
    np.testing.assert_array_equal(ml.predict(loaded, x), ml.predict(params, x))
    assert metadata["note"] == "test"


@pytest.mark.slow
def test_learned_calibration_restores_the_null():
    """Trained on random cophasing errors, the network predicts the relative phases to compensate."""
    rng = np.random.default_rng(3)
    chip = photonics.mmi_kernel_nuller(λ0=Λ)
    features, targets = ml.calibration_dataset(chip, Λ, n=4000, error_rms=40 * u.nm, rng=rng)
    params = ml.init_network([features.shape[1], 64, 64, targets.shape[1]], rng)
    params, _ = ml.train(params, features, targets / 40.0, epochs=400, rng=rng)

    depths_before, depths_after = [], []
    for _ in range(100):
        test_chip = photonics.mmi_kernel_nuller(λ0=Λ)
        ξ = rng.normal(0, 40, 4) * u.nm
        depths_before.append(ml.null_depth(test_chip, Λ, ξ))
        test_chip.φ = ml.predict_calibration(params, test_chip, Λ, scale=40 * u.nm, ξ=ξ)
        depths_after.append(ml.null_depth(test_chip, Λ, ξ))
    assert np.median(depths_after) < 0.1 * np.median(depths_before)


@pytest.mark.slow
def test_learned_detector_matches_the_median_statistic():
    rng = np.random.default_rng(5)

    def series(shift, n):
        return rng.standard_cauchy((n, 200)) * 0.3 + shift

    train_h0, train_h1 = series(0.0, 2000), series(0.15, 2000)
    params = ml.train_detector(train_h0, train_h1, rng=rng)
    test_h0, test_h1 = series(0.0, 1000), series(0.15, 1000)
    learned = detection.auc_of(ml.detector_score(params, test_h0), ml.detector_score(params, test_h1))
    reference = series(0.0, 1)[0]
    median = detection.auc_of(
        [detection.median_shift(s, reference) for s in test_h0], [detection.median_shift(s, reference) for s in test_h1]
    )
    assert learned > 0.8 and learned > median - 0.05
