"""Library code logs instead of printing, and plotting functions return their figure without showing it."""

from __future__ import annotations

import logging

import astropy.units as u
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure

from phise.examples import contexts
from phise.modules import coordinates, roc, test_statistics

matplotlib.use("Agg")


@pytest.fixture(autouse=True)
def forbid_show(monkeypatch):
    def show(*args, **kwargs):
        raise AssertionError("library code must not call plt.show()")

    monkeypatch.setattr(plt, "show", show)
    yield
    plt.close("all")


def test_plotting_functions_return_figures(capsys):
    ctx = contexts.get_VLTI()
    figures = [
        ctx.plot_projected_positions(N=3),
        ctx.plot_transmission_maps(N=8),
        ctx.plot_analytical_transmission_maps(N=8),
        ctx.chip.plot_output_phase(ctx.interferometer.λ),
        ctx.chip.laugiergram(),
        coordinates.plot_uv_map(N=9, fov=10 * u.mas),
        roc.plot_roc_curves(
            np.random.default_rng(0).normal(size=(10, 20)), np.ones((10, 20)), tests={"Median": test_statistics.median}
        ),
    ]
    assert all(isinstance(f, Figure) for f in figures)
    assert capsys.readouterr().out == ""


def test_long_computations_log_instead_of_printing(capsys, caplog):
    ctx = contexts.get_VLTI().replace(Γ=1 * u.nm)
    with caplog.at_level(logging.INFO, logger="phise"):
        test_statistics.get_vectors(ctx, nmc=2, size=3)
        ctx.calibrate_gen(β=0.1, verbose=True)
    assert capsys.readouterr().out == ""
    assert any(record.name.startswith("phise") for record in caplog.records)
