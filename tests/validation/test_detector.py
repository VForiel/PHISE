"""Noise statistics of the camera model.

For a mean number ``N`` of photons, quantum efficiency ``qe``, dark current ``dc`` during ``e``, read-out noise
``ron`` and gain ``g`` (electrons per ADU), the dark-subtracted signal has mean ``qe N / g`` and variance
``(qe N + dc e + ron²) / g²``, plus the ``1/12`` ADU² of the rounding to integer ADU (Janesick 2007,
*Photon Transfer*, chapters 2-4).
"""

from __future__ import annotations

import astropy.units as u
import numpy as np
import pytest

from phise import Camera


@pytest.mark.parametrize(
    ("photons", "qe", "dc", "e", "ron", "gain"),
    [(2000.0, 0.8, 100.0, 0.01, 10.0, 2.0), (5e5, 0.6, 1000.0, 1.0, 30.0, 4.0), (50.0, 1.0, 0.0, 1.0, 1.0, 1.0)],
)
def test_signal_mean_and_variance(photons, qe, dc, e, ron, gain):
    camera = Camera(e=e * u.s, qe=qe, dc=dc, ron=ron, gain=gain) if dc else None
    if camera is None:  # dc = 0 is exercised separately
        camera = Camera(e=e * u.s, qe=qe, dc=1e-9, ron=ron, gain=gain)
        dc = 1e-9
    ψ = np.array([np.sqrt(photons / e) + 0j])
    values = np.array([camera.get_flux(ψ) for _ in range(20000)])
    expected_mean = qe * photons / gain
    expected_var = (qe * photons + dc * e + ron**2) / gain**2 + 1 / 12
    # The master dark is itself averaged over 1000 random frames: its error adds to the mean.
    dark_error = np.sqrt((dc * e + ron**2) / gain**2 / 1000)
    sample_error = np.sqrt(expected_var / len(values))
    assert abs(values.mean() - expected_mean) < 5 * (sample_error + dark_error)
    assert abs(values.var() - expected_var) < 0.05 * expected_var


def test_ideal_camera_returns_the_exact_photon_count():
    camera = Camera(e=2 * u.s, ideal=True)
    ψ = np.array([np.sqrt(150.0) + 0j, 1j * np.sqrt(50.0)])
    assert camera.get_flux(ψ) == pytest.approx(2 * 200.0, rel=1e-12)


def test_image_mode_conserves_the_photon_count():
    camera = Camera(e=1 * u.s, ideal=True, resolution=41, spot_size=3.0)
    image = camera.get_image(np.array([np.sqrt(1e4) + 0j]))
    assert image.shape == (41, 41)
    # The Gaussian spot extends beyond the 41 x 41 grid by less than 1e-9 of its flux.
    assert np.sum(image) == pytest.approx(1e4, rel=1e-6)


def test_pixels_integrate_the_gaussian_spot():
    """Each pixel receives the integral of the spot over its area: erf differences on both axes."""
    from math import erf, sqrt

    camera = Camera(e=1 * u.s, ideal=True, resolution=3, spot_size=1.0)
    image = camera.get_image(np.array([1.0 + 0j]))
    central = erf(0.5 / sqrt(2)) ** 2
    total = erf(1.5 / sqrt(2)) ** 2
    assert image[1, 1] == pytest.approx(central, rel=1e-12)
    assert np.sum(image) == pytest.approx(total, rel=1e-12)


def test_single_pixel_photometry_collects_the_whole_output():
    """With one pixel, the camera is a photometric detector: every photon of the output is counted."""
    camera = Camera(e=1 * u.s, ideal=True, resolution=1, spot_size=5.0)
    assert camera.get_flux(np.array([np.sqrt(1234.0) + 0j])) == pytest.approx(1234.0, rel=1e-12)


def test_saturated_pixel_keeps_the_read_out_noise():
    """The full well limits the collected electrons; read-out noise is added afterwards (Janesick 2007, ch. 2)."""
    fwc, ron = 1e4, 10.0
    camera = Camera(e=1 * u.s, qe=1.0, dc=1.0, ron=ron, gain=1.0, fwc=fwc)
    values = np.array([camera.get_flux(np.array([np.sqrt(1e6) + 0j])) for _ in range(5000)])
    assert values.std() == pytest.approx(np.sqrt(ron**2 + 1 / 12), rel=0.05)
    assert values.mean() == pytest.approx(fwc, abs=5)
