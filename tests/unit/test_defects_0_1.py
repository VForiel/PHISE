"""Defects of version 0.1.1 that made valid calls fail."""

from __future__ import annotations

import astropy.units as u
import matplotlib
import numpy as np
import pytest

import phise
from phise.classes import telescope

matplotlib.use("Agg")


def test_camera_without_dark_current():
    camera = phise.Camera(e=1 * u.s, dc=0.0, ron=1.0)
    assert camera.dc == 0.0
    assert np.isfinite(camera.get_flux(np.array([10.0 + 0j])))


def test_reference_exposure_time_without_dark_current():
    ctx = phise.examples.contexts.get_VLTI()
    ctx.camera = phise.Camera(e=1 * u.s, dc=0.0, fwc=1e5)
    assert ctx.get_reference_exposure_time() > 0 * u.s


def test_telescope_of_an_interferometer_without_context_can_be_changed():
    itf = phise.Interferometer(
        l=0 * u.deg,
        λ=1.55 * u.um,
        Δλ=0.1 * u.um,
        fov=10 * u.mas,
        η=1.0,
        telescopes=telescope.get_VLTI_UTs(),
        chip=phise.SuperKN(φ=np.zeros(14) * u.nm, σ=np.zeros(14) * u.nm, λ0=1.55 * u.um),
        camera=phise.Camera(ideal=True),
    )
    itf.telescopes[0].a = 1 * u.m**2
    itf.telescopes[0].r = [1.0, 2.0] * u.m
    assert itf.telescopes[0].a == 1 * u.m**2


def test_distributions_can_be_plotted_without_h0():
    ctx = phise.examples.contexts.get_VLTI()
    ctx.plot_distributions(samples=20)


def test_ideal_analytical_outputs_of_the_4x4_mmi():
    """Ideal 4x4 MMI matrix (thesis, chapter 2): bright, two conjugate quadrature darks and a double-Bracewell."""
    M = 0.5 * np.array([[1, 1, 1, 1], [1, -1j, 1j, -1], [1, 1j, -1j, -1], [1, -1, -1, 1]])
    ψ = np.array([0.3 + 0.1j, -0.2 + 0.5j, 0.7, 0.1 - 0.4j])
    expected = np.abs(M @ ψ) ** 2
    for cls in (phise.N4x4_T8, phise.N4x4_T8_Ideal):
        chip = cls(φ=np.zeros(4) * u.nm, σ=np.zeros(4) * u.nm, λ0=1.55 * u.um)
        bright, darks, kernels = chip.expected_outputs(ψ)
        assert bright == pytest.approx(expected[0])
        np.testing.assert_allclose(darks, expected[1:])
        np.testing.assert_allclose(kernels, [expected[1] - expected[2]])


def test_detection_capability_runs():
    from phise.modules import detection_capability

    ctx = phise.examples.contexts.get_VLTI()
    detection_capability.plot_detection_capability(ctx, resolution=2, samples=3)


def test_roc_curves_can_be_saved(tmp_path):
    from phise.modules import roc, test_statistics

    rng = np.random.default_rng(0)
    t0, t1 = rng.normal(size=(20, 30)), rng.normal(0.5, size=(20, 30))
    roc.plot_roc_curves(t0, t1, tests={"Median": test_statistics.median}, save_as=tmp_path)
    assert (tmp_path / "roc_curves.png").exists()
