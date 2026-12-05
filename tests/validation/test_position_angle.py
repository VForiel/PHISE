"""Position angle of the companions: astronomical convention, measured from north through east.

A companion at separation ρ and position angle PA is offset on the sky by ρ sin(PA) towards the east and ρ cos(PA)
towards the north. The input field of a telescope at projected position (p_u east, p_v north) gets the geometric
phase 2π (p_u ρ sin PA + p_v ρ cos PA) / λ relative to the star.
"""

from __future__ import annotations

import astropy.units as u
import numpy as np
import pytest
from helpers import context

from phise import Companion
from phise.modules import coordinates

ρ = 4 * u.mas


@pytest.mark.parametrize("pa", [0.0, 37.0, 90.0, 200.0, 315.0])
def test_companion_phase_follows_the_position_angle(pa):
    ctx = context(companions=[Companion(c=1.0, ρ=ρ, θ=pa * u.deg)], h=0.8 * u.hourangle)
    star, companion = ctx.get_input_fields()
    p = ctx.p.to_value(u.m)
    offset = ρ.to_value(u.rad) * np.array([np.sin(np.radians(pa)), np.cos(np.radians(pa))])
    expected = 2 * np.pi * (p @ offset) / ctx.interferometer.λ.to_value(u.m)
    measured = np.angle(companion / star)
    np.testing.assert_allclose(np.exp(1j * measured), np.exp(1j * expected), atol=1e-9)


def test_north_companion_has_no_phase_on_east_west_baselines():
    l = -24.6275 * u.deg
    east_west = np.array([[0.0, 0.0], [50.0, 0.0], [100.0, 0.0], [130.0, 0.0]])
    from helpers import telescopes

    ctx = context(
        tels=telescopes(east_west), h=0 * u.hourangle, δ=l, l=l, companions=[Companion(c=1.0, ρ=ρ, θ=0 * u.deg)]
    )
    star, companion = ctx.get_input_fields()
    np.testing.assert_allclose(np.angle(companion / star), 0.0, atol=1e-12)


def test_sky_maps_give_the_position_angle_of_each_pixel():
    """Pixel axes: x towards the east, y towards the north; the angle map is the position angle."""
    x, y, θ, ρ_map = coordinates.get_maps(N=5, fov=10 * u.mas)
    np.testing.assert_allclose(θ.to_value(u.rad), np.arctan2(x, y) % (2 * np.pi), atol=1e-15)
    east, north = coordinates.ρθ_to_xy(ρ=2 * u.mas, θ=90 * u.deg, fov=10 * u.mas)
    assert east == pytest.approx(0.4) and north == pytest.approx(0.0, abs=1e-15)
