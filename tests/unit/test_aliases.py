"""ASCII aliases of the Greek parameter names."""

from __future__ import annotations

import inspect

import astropy.units as u
import numpy as np
import pytest

import phise
from phise.examples import contexts

CLASSES = [
    phise.Context,
    phise.Interferometer,
    phise.Target,
    phise.Companion,
    phise.Telescope,
    phise.Camera,
    phise.SuperKN,
    phise.N4x4_T8,
    phise.N4x4_T8_Ideal,
    phise.N4x4_D8,
]


def test_aliases_at_construction_and_as_attributes():
    companion = phise.Companion(contrast=1e-3, separation=4 * u.mas, position_angle=30 * u.deg)
    assert companion.c == 1e-3 and companion.ρ == 4 * u.mas and companion.θ == 30 * u.deg
    companion.position_angle = 45 * u.deg
    assert companion.θ == 45 * u.deg
    ctx = contexts.get_VLTI()
    assert ctx.interferometer.wavelength is ctx.interferometer.λ
    ctx.piston_rms = 5 * u.nm
    assert ctx.Γ == 5 * u.nm
    assert ctx.replace(piston_rms=2 * u.nm).Γ == 2 * u.nm


def test_both_names_at_once_are_rejected():
    with pytest.raises(TypeError, match="not both"):
        phise.Companion(c=1e-3, contrast=1e-3, ρ=4 * u.mas, θ=0 * u.deg)


@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
def test_every_greek_parameter_has_an_alias(cls):
    greek = {name for name in inspect.signature(cls.__init__).parameters if not name.isascii()}
    aliased = set(getattr(cls, "ASCII_ALIASES", {}).values())
    assert greek <= aliased, f"{cls.__name__}: no ASCII alias for {sorted(greek - aliased)}"


def test_chip_aliases():
    chip = phise.SuperKN(
        set_points=np.zeros(14) * u.nm, manufacturing_errors=np.ones(14) * u.nm, design_wavelength=1.55 * u.um
    )
    assert np.all(chip.σ == 1 * u.nm) and chip.design_wavelength == chip.λ0


def test_the_documentation_lists_every_alias():
    from pathlib import Path

    page = (Path(__file__).resolve().parents[2] / "docs" / "aliases.md").read_text(encoding="utf-8")
    for cls in (
        phise.Context,
        phise.Interferometer,
        phise.Target,
        phise.Companion,
        phise.Telescope,
        phise.Camera,
        phise.SuperKN,
    ):
        for alias, greek in cls.ASCII_ALIASES.items():
            assert f"| `{cls.__name__}` | `{greek}` | `{alias}` |" in page
