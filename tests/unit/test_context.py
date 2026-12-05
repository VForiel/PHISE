"""Context: derived quantities follow the parameters, copies are independent."""

from __future__ import annotations

import astropy.units as u
import numpy as np
import pytest

from phise.examples import contexts


def test_projected_positions_follow_every_parameter():
    ctx = contexts.get_VLTI()
    before = ctx.p.copy()
    ctx.h = 1 * u.hourangle
    assert not np.allclose(ctx.p, before)
    before = ctx.p.copy()
    ctx.target.δ = -30 * u.deg
    assert not np.allclose(ctx.p, before)
    before = ctx.p.copy()
    ctx.interferometer.telescopes[1].r = [10.0, 20.0] * u.m
    assert not np.allclose(ctx.p, before)


def test_photon_rates_follow_every_parameter():
    ctx = contexts.get_VLTI()
    pf = ctx.pf.copy()
    ctx.target.f = 2 * ctx.target.f
    np.testing.assert_allclose(ctx.pf, 2 * pf)
    ctx.interferometer.η = 2 * ctx.interferometer.η
    np.testing.assert_allclose(ctx.pf, 4 * pf)
    ctx.interferometer.telescopes[0].a = 2 * ctx.interferometer.telescopes[0].a
    assert ctx.pf[0].value == pytest.approx(8 * pf[0].value)


def test_replacing_a_component_updates_the_derived_quantities():
    ctx = contexts.get_VLTI()
    itf = ctx.interferometer
    itf.λ = 2 * itf.λ
    ctx.interferometer = itf
    np.testing.assert_allclose(ctx.pf, 2 * contexts.get_VLTI().pf)


def test_copy_is_independent():
    ctx = contexts.get_VLTI()
    twin = ctx.copy()
    twin.h = 2 * u.hourangle
    twin.chip.φ = np.ones(14) * u.nm
    assert ctx.h == 0 * u.hourangle
    assert np.all(ctx.chip.φ == 0 * u.nm)


def test_replace_returns_a_modified_copy():
    ctx = contexts.get_VLTI()
    other = ctx.replace(h=1.5 * u.hourangle, Γ=10 * u.nm, name="Other")
    assert u.isclose(other.h, 1.5 * u.hourangle) and u.isclose(other.Γ, 10 * u.nm) and other.name == "Other"
    assert ctx.h == 0 * u.hourangle and ctx.Γ == 100 * u.nm
    np.testing.assert_allclose(other.p, ctx.replace(h=1.5 * u.hourangle).p)


def test_replace_rejects_unknown_parameters():
    with pytest.raises(TypeError, match="unknown"):
        contexts.get_VLTI().replace(wavelength_typo=1 * u.um)
