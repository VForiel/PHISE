"""Saving and loading contexts and results."""

from __future__ import annotations

import json

import numpy as np
import pytest

import phise
from phise.examples import contexts
from phise.results import Result


@pytest.mark.parametrize("name", ["VLTI", "SVLTI", "LIFE", "PHOB"])
def test_context_round_trip(tmp_path, name):
    ctx = getattr(contexts, f"get_{name}")()
    path = tmp_path / "context.json"
    ctx.save(path)
    loaded = phise.Context.load(path)
    assert loaded.name == ctx.name and loaded.h == ctx.h and loaded.Γ == ctx.Γ
    assert loaded.interferometer.λ == ctx.interferometer.λ and loaded.camera.e == ctx.camera.e
    np.testing.assert_array_equal(loaded.p.value, ctx.p.value)
    np.testing.assert_array_equal(loaded.pf.value, ctx.pf.value)
    np.testing.assert_array_equal(loaded.interferometer.ξ.value, ctx.interferometer.ξ.value)
    for name, matrix in ctx.chip.crosstalk().items():
        np.testing.assert_array_equal(loaded.chip.crosstalk()[name], matrix)
    ψ = np.array([0.5, 0.4j, -0.3, 0.2 + 0.1j])
    np.testing.assert_array_equal(
        loaded.chip.get_output_fields(ψ=ψ, λ=ctx.interferometer.λ),
        ctx.chip.get_output_fields(ψ=ψ, λ=ctx.interferometer.λ),
    )
    assert [c.θ for c in loaded.target.companions] == [c.θ for c in ctx.target.companions]


def test_saved_context_is_readable_json_with_units(tmp_path):
    path = tmp_path / "context.json"
    contexts.get_VLTI().save(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["format"] == "phise-context" and data["version"] == 2
    assert data["interferometer"]["λ"] == {"value": 1.55, "unit": "um"}


def test_result_round_trip(tmp_path):
    result = Result(
        data={"outputs": np.arange(12.0).reshape(4, 3)},
        axes={"outputs": ("frame", "output")},
        units={"outputs": "adu"},
        metadata={"seed": 3, "note": "test"},
    )
    path = tmp_path / "result.npz"
    result.save(path)
    loaded = Result.load(path)
    np.testing.assert_array_equal(loaded["outputs"], result["outputs"])
    assert loaded.axes == result.axes and loaded.units == result.units
    assert loaded.metadata["seed"] == 3 and loaded.metadata["phise"] == phise.__version__


def test_context_with_a_generic_chip_and_a_spectrum_round_trip(tmp_path):
    import astropy.units as u

    from phise import photonics, spectra

    ctx = contexts.get_VLTI()
    ctx.chip = photonics.superkn(φ=np.linspace(0, 20, 14) * u.nm, ε=0.02, chromatic="unitary")
    ctx.target.f = spectra.blackbody(6000 * u.K, 1 * u.R_sun, 10 * u.pc)
    path = tmp_path / "context.json"
    ctx.save(path)
    loaded = phise.Context.load(path)
    np.testing.assert_array_equal(loaded.chip.matrix(1.6 * u.um), ctx.chip.matrix(1.6 * u.um))
    np.testing.assert_allclose(loaded.pf.value, ctx.pf.value, rtol=1e-14)
