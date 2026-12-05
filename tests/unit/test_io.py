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
    np.testing.assert_array_equal(loaded.chip.σ.value, ctx.chip.σ.value)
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
    assert data["format"] == "phise-context" and data["version"] == 1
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
