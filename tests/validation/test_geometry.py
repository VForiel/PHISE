"""Projection of the array on the sky plane, checked against astropy.coordinates.

The source direction in the local (east, north, up) frame is obtained by transforming hour angle and declination
to altitude and azimuth with astropy. The sky-plane axes are then built from first principles: ``e_u`` points east
on the sky (perpendicular to the source direction and to the celestial pole) and ``e_v`` points north. The projected
position of a telescope is its ground position projected on these axes.
"""

from __future__ import annotations

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import AltAz, EarthLocation, HADec
from astropy.time import Time
from helpers import VLTI_UT_EAST_NORTH, context

TIME = Time("2026-01-01T00:00:00")


def sky_axes(h: u.Quantity, δ: u.Quantity, l: u.Quantity) -> tuple[np.ndarray, np.ndarray]:
    """Unit vectors pointing east and north on the sky, in the local (east, north, up) frame."""
    location = EarthLocation(lat=l, lon=0 * u.deg, height=0 * u.m)
    source = HADec(ha=h, dec=δ, location=location, obstime=TIME, pressure=0 * u.hPa)
    altaz = source.transform_to(AltAz(location=location, obstime=TIME, pressure=0 * u.hPa))
    alt, az = altaz.alt.to_value(u.rad), altaz.az.to_value(u.rad)
    s = np.array([np.cos(alt) * np.sin(az), np.cos(alt) * np.cos(az), np.sin(alt)])
    pole = np.array([0.0, np.cos(l.to_value(u.rad)), np.sin(l.to_value(u.rad))])
    e_u = np.cross(pole, s)
    e_u /= np.linalg.norm(e_u)
    e_v = np.cross(s, e_u)
    return e_u, e_v


@pytest.mark.parametrize("h", [-3.0, -0.5, 0.0, 1.2, 4.0])
@pytest.mark.parametrize("δ", [-64.71, -20.0, 15.0])
@pytest.mark.parametrize("l", [-24.6275, 30.0])
def test_projected_positions_match_astropy(h, δ, l):
    h, δ, l = h * u.hourangle, δ * u.deg, l * u.deg
    ctx = context(h=h, δ=δ, l=l)
    e_u, e_v = sky_axes(h, δ, l)
    ground = np.column_stack([VLTI_UT_EAST_NORTH, np.zeros(4)])
    expected = np.column_stack([ground @ e_u, ground @ e_v])
    # astropy includes polar motion and aberration-free but precise rotations: 1e-6 relative is ample.
    np.testing.assert_allclose(ctx.p.to_value(u.m), expected, atol=1e-6 * 120)


def test_projected_baseline_lengths_never_exceed_ground_lengths():
    ctx = context(h=2 * u.hourangle, δ=-30 * u.deg)
    ground = VLTI_UT_EAST_NORTH[:, None, :] - VLTI_UT_EAST_NORTH[None, :, :]
    projected = ctx.p.to_value(u.m)[:, None, :] - ctx.p.to_value(u.m)[None, :, :]
    assert np.all(np.linalg.norm(projected, axis=-1) <= np.linalg.norm(ground, axis=-1) + 1e-9)


def test_source_at_zenith_sees_the_ground_layout():
    # At the zenith (h = 0, δ = l) the sky plane is the ground plane: u = east, v = north.
    l = -24.6275 * u.deg
    ctx = context(h=0 * u.hourangle, δ=l, l=l)
    np.testing.assert_allclose(ctx.p.to_value(u.m), VLTI_UT_EAST_NORTH, atol=1e-9)


@pytest.mark.parametrize("h", [-2.0, 0.5, 3.0])
@pytest.mark.parametrize("δ", [-64.71, 10.0])
def test_three_dimensional_positions_match_astropy(h, δ):
    """Stations at different altitudes: the up component projects on the sky plane too."""
    from helpers import telescopes

    h, δ, l = h * u.hourangle, δ * u.deg, -24.6275 * u.deg
    ground = np.column_stack([VLTI_UT_EAST_NORTH, [0.0, 1.5, -2.0, 4.0]])
    ctx = context(tels=telescopes(ground), h=h, δ=δ, l=l)
    e_u, e_v = sky_axes(h, δ, l)
    expected = np.column_stack([ground @ e_u, ground @ e_v])
    np.testing.assert_allclose(ctx.p.to_value(u.m), expected, atol=1e-6 * 120)


def test_space_arrays_rotate_rigidly_around_the_line_of_sight():
    """A space array (no latitude) lies in the sky plane and turns by 360 degrees over 24 h of hour angle."""
    from helpers import telescopes

    layout = np.array([[0.0, 0.0], [100.0, 0.0], [0.0, 600.0], [100.0, 600.0]])
    for h in (0.0, 3.0, 7.5):
        ctx = context(tels=telescopes(layout), l=None, h=h * u.hourangle)
        angle = np.radians(15 * h)
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        np.testing.assert_allclose(ctx.p.to_value(u.m), layout @ rotation.T, atol=1e-9)
