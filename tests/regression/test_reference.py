"""Compare the current code with the frozen reference of version 0.1.1.

Deterministic cases must match to a relative tolerance of 1e-12. Stochastic cases are compared in distribution:
for each output, the means and standard deviations must agree within their statistical uncertainty and a
two-sample Kolmogorov-Smirnov test must not reject equality.

A failure means that a result changed. Either it is a defect, or it is a correction: then it is listed in
``CHANGELOG.md`` and the case is regenerated (``validation/freeze_reference.py --case``).
"""

from __future__ import annotations

import warnings
from pathlib import Path

import cases
import numpy as np
import pytest
from scipy import stats

REFERENCE = Path(__file__).resolve().parents[1] / "reference" / "v0.1.1"

RTOL = 1e-12
N_SIGMA = 5.0
KS_ALPHA = 1e-4


def _load(name: str) -> dict[str, np.ndarray]:
    with np.load(REFERENCE / f"{name}.npz") as data:
        return {key: data[key] for key in data.files}


def _run(func) -> dict[str, np.ndarray]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {key: np.asarray(value) for key, value in func().items()}


@pytest.mark.parametrize("name", sorted(cases.DETERMINISTIC))
def test_deterministic_case(name):
    expected = _load(name)
    result = _run(cases.DETERMINISTIC[name])
    assert result.keys() == expected.keys()
    for key, reference in expected.items():
        assert result[key].shape == reference.shape, key
        scale = np.max(np.abs(reference)) if reference.size else 0.0
        np.testing.assert_allclose(result[key], reference, rtol=RTOL, atol=RTOL * scale, err_msg=key)


def _columns(array: np.ndarray) -> list[np.ndarray]:
    array = array.reshape(array.shape[0], -1)
    return [array[:, i] for i in range(array.shape[1])]


def _on_grid(values: np.ndarray) -> bool:
    """True if all values share the same fractional part (integers shifted by a constant)."""
    fractions = np.mod(values, 1.0)
    return bool(np.ptp(fractions) < 1e-6)


def assert_same_distribution(sample: np.ndarray, reference: np.ndarray, label: str = "") -> None:
    """Check that two samples of the same quantity come from the same distribution."""
    n, m = len(sample), len(reference)
    s1, s2 = np.std(sample, ddof=1), np.std(reference, ddof=1)
    if s1 == 0 and s2 == 0:
        np.testing.assert_allclose(sample, reference, rtol=RTOL, err_msg=label)
        return
    mean_error = np.sqrt(s1**2 / n + s2**2 / m)
    assert abs(np.mean(sample) - np.mean(reference)) < N_SIGMA * mean_error, f"{label}: means differ"
    # Standard error of a standard deviation, Gaussian approximation
    std_error = np.sqrt(s1**2 / (2 * (n - 1)) + s2**2 / (2 * (m - 1)))
    assert abs(s1 - s2) < N_SIGMA * std_error, f"{label}: standard deviations differ"
    # Detector values are integer ADU minus a master dark averaged over random frames: each run sits on a grid
    # shifted by a different sub-ADU offset, which the KS test would detect. Compare whole ADU in that case.
    if _on_grid(sample) and _on_grid(reference):
        sample, reference = np.floor(sample), np.floor(reference)
    assert stats.ks_2samp(sample, reference).pvalue > KS_ALPHA, f"{label}: distributions differ"


@pytest.mark.parametrize("name", sorted(cases.STOCHASTIC))
def test_stochastic_case(name):
    expected = _load(name)
    result = _run(cases.STOCHASTIC[name])
    assert result.keys() == expected.keys()
    for key, reference in expected.items():
        assert result[key].shape[1:] == reference.shape[1:], key
        for i, (column, reference_column) in enumerate(zip(_columns(result[key]), _columns(reference))):
            assert_same_distribution(column, reference_column, f"{key}[{i}]")
