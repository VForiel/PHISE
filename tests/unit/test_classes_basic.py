import astropy.units as u
import numpy as np
import pytest

from phise.classes.camera import Camera
from phise.classes.chip import Chip
from phise.classes.companion import Companion
from phise.classes.interferometer import Interferometer
from phise.classes.telescope import Telescope, get_VLTI_UTs


def test_companion_valid_and_invalid():
    """Test Companion constructor validation.

    Verifies that:
    - valid inputs create a Companion with correct types/units
    - invalid types or negative contrast raise appropriate errors
    """
    c = Companion(c=1e-4, ρ=5 * u.mas, θ=0.2 * u.rad, name="pc")
    assert isinstance(c.c, float)
    assert c.name == "pc"

    with pytest.raises(TypeError):
        Companion(c="nope", ρ=5 * u.mas, θ=0.2 * u.rad)

    with pytest.raises(ValueError):
        Companion(c=-0.1, ρ=5 * u.mas, θ=0.2 * u.rad)


@pytest.mark.xfail(reason="written for an unreleased camera API (uhdr, sigma_x); HDR is not implemented", strict=True)
def test_camera_properties_and_get_flux():
    """Test Camera property setters and get_flux behavior.

    Ensures exposure time and ideal flag behave as expected, that
    invalid assignments raise TypeError, and that get_flux returns the
    historical 1-pixel result when the detector resolution stays at 1.
    """
    cam = Camera(e=2 * u.s, ideal=True, name="C1", resolution=1)
    assert cam.e == 2 * u.s
    assert cam.ideal is True
    assert cam.resolution == 1
    assert cam.uhdr is False

    # invalid types
    with pytest.raises(TypeError):
        cam.ideal = "yes"

    with pytest.raises(TypeError):
        cam.name = 123

    with pytest.raises(TypeError):
        cam.resolution = 1.5

    with pytest.raises(ValueError):
        cam.resolution = 0

    with pytest.raises(TypeError):
        cam.uhdr = "yes"

    # ideal acquisition deterministic
    np.random.seed(0)
    ψ = np.array([1.0 + 0j, 1.0 + 0j])
    det = cam.get_flux(ψ)
    assert isinstance(det, int)
    assert det == 4


@pytest.mark.xfail(reason="written for an unreleased camera API (uhdr, sigma_x); HDR is not implemented", strict=True)
def test_camera_spatial_mode_clips_without_uhdr():
    """Test that the spatial camera mode still returns a scalar count.

    The result is intentionally clipped by the detector saturation level,
    so it must stay below the true unsaturated flux.
    """

    cam = Camera(
        e=1 * u.s,
        ideal=True,
        dc=150.0,
        fwc=16383.0,
        resolution=11,
        sigma_x=1.0,
        sigma_y=2.0,
        x0=0.0,
        y0=0.0,
        theta=np.deg2rad(30.0),
        uhdr=False,
    )
    psi = np.array([1200.0 + 0j])
    detected = cam.get_flux(psi)
    expected_flux = float(np.sum(np.abs(psi) ** 2) * cam.e.to_value(u.s) * cam.qe)

    assert isinstance(detected, int)
    assert 0 <= detected < expected_flux


@pytest.mark.xfail(reason="written for an unreleased camera API (uhdr, sigma_x); HDR is not implemented", strict=True)
def test_camera_uhdr_recovers_saturated_flux():
    """Test that UHDR mode recovers the total flux after saturation.

    The detector image is clipped, but the fitted Gaussian should estimate
    the underlying flux instead of returning the saturated pixel sum.
    """

    cam = Camera(
        e=1 * u.s,
        ideal=True,
        dc=150.0,
        fwc=16383.0,
        resolution=11,
        sigma_x=1.0,
        sigma_y=2.0,
        x0=0.0,
        y0=0.0,
        theta=np.deg2rad(30.0),
        uhdr=True,
    )
    psi = np.array([1200.0 + 0j])
    detected = cam.get_flux(psi)
    expected_flux = float(np.sum(np.abs(psi) ** 2) * cam.e.to_value(u.s) * cam.qe)

    assert isinstance(detected, int)
    assert detected > cam.fwc
    assert abs(detected - expected_flux) / expected_flux < 1e-2


def test_telescope_area_and_position_validations():
    """Validate Telescope area and position setters.

    Confirms correct units and shapes are enforced and that helper
    generator returns expected number of telescopes.
    """
    a = np.pi * (2 * u.m) ** 2
    r = np.array([0.0, 1.0]) * u.m
    tel = Telescope(a=a, r=r, name="Ttest")
    assert tel.a.unit == u.m**2
    assert tel.r.unit == u.m

    with pytest.raises(ValueError):
        tel.r = np.array([1.0]) * u.m

    with pytest.raises(TypeError):
        tel.a = 5.0

    # helper function
    v = get_VLTI_UTs()
    assert len(v) == 4


def test_interferometer_basic_setters_and_errors():
    """Test Interferometer construction and basic setter validation.

    Builds a minimal Interferometer and checks that unit conversions
    and input validation for properties raise appropriate errors.
    """
    # minimal valid objects
    tel = Telescope(a=np.pi * (1 * u.m) ** 2, r=np.array([0.0, 0.0]) * u.m)
    chip = Chip()
    cam = Camera(e=1 * u.s, ideal=True)

    # good construction
    intr = Interferometer(
        l=-24 * u.deg, λ=1.55 * u.um, Δλ=1 * u.nm, fov=10 * u.mas, η=0.5, telescopes=[tel], chip=chip, camera=cam
    )
    assert intr.l.unit == u.deg

    # wrong types
    with pytest.raises(TypeError):
        intr.l = 10.0

    with pytest.raises(ValueError):
        intr.Δλ = -1 * u.nm
