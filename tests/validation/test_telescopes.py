"""Collecting areas of the telescope presets.

Diameters: VLT Unit Telescopes 8.2 m (ESO); LIFE collectors 2 m in the baseline design (Quanz et al. 2022,
A&A 664, A21). The area of a circular aperture of diameter D is π D² / 4 (central obstruction neglected).
"""

from __future__ import annotations

import astropy.units as u
import numpy as np
import pytest

from phise.classes import telescope


@pytest.mark.parametrize(
    ("preset", "diameter"),
    [(telescope.get_VLTI_UTs, 8.2 * u.m), (telescope.get_LIFE_telescopes, 2.0 * u.m)],
)
def test_preset_collecting_areas(preset, diameter):
    expected = np.pi * diameter**2 / 4
    for t in preset():
        assert t.a.to_value(u.m**2) == pytest.approx(expected.to_value(u.m**2), rel=1e-12)
