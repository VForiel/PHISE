"""The fit of phise.fitting reproduces the characterisation of the N4x4-T8 of the 4x4 MMI paper.

Data: phase scans of the series 18h52 of the PHOBos bench (``data/n4x4_t8_scan_18h52.npz``, copy of
``N4x4_T8-characterization/data/18h52/systematic_scan.npz``). Expected values: the fit of the paper's companion
repository (``N4x4_T8-characterization/src/fit.py``, default settings), an independent implementation, written to
``data/n4x4_t8_fit_18h52.json``. The paper gives RMS residuals of 27.7 ADU (MPE) and 12.6 ADU (CMPCE) over all the
scans, 13.7 and 2.8 ADU over the single-input scans.

The fitted matrices themselves are not compared: 20 of the 80 parameters are gauge freedoms, and only some of them
are fixed by the reference gauge, so two equivalent fits can differ by about 0.01 on the matrices while giving the
same intensities. The comparison is on the intensities, on the scans and on set points never measured.
"""

from __future__ import annotations

import json
from pathlib import Path

import astropy.units as u
import numpy as np
import pytest

from phise import fitting, photonics

DATA = Path(__file__).resolve().parent / "data"
Λ = 1.55 * u.um

pytestmark = pytest.mark.slow


def complex_array(d):
    return np.asarray(d["real"]) + 1j * np.asarray(d["imag"])


@pytest.fixture(scope="module")
def paper():
    return json.loads((DATA / "n4x4_t8_fit_18h52.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def scans():
    return fitting.load_phase_scans(DATA / "n4x4_t8_scan_18h52.npz", Λ)


def first_guess():
    return photonics.n4x4_t8(λ0=Λ, crosstalk_in=None, crosstalk_out=None)


def test_mpe_model_reproduces_the_paper(scans, paper):
    fit = fitting.fit_matrix_model(first_guess(), scans, stages=("illumination",), smooth_sines=True, rank=False)
    for key, value in paper["mpe_rms"].items():
        assert fit.rms[key if key == "all" else int(key)] == pytest.approx(value, abs=0.05)
    assert fit.rms["all"] == pytest.approx(27.7, abs=0.05)


def test_cmpce_model_reproduces_the_paper(scans, paper):
    fit = fitting.fit_matrix_model(first_guess(), scans, smooth_sines=True)
    for key, value in paper["cmpce_rms"].items():
        assert fit.rms[key if key == "all" else int(key)] == pytest.approx(value, abs=0.05)
    assert fit.rms["all"] == pytest.approx(12.6, abs=0.05) and fit.rms[1] == pytest.approx(2.8, abs=0.05)
    assert (fit.n_independent, fit.n_parameters) == tuple(paper["independent_parameters"])

    chip = first_guess().with_matrices({"C_in": complex_array(paper["C_in"]), "C_out": complex_array(paper["C_out"])})
    illumination = fitting.Illumination(complex_array(paper["E_on"]), complex_array(paper["E_off"]))
    rng = np.random.default_rng(0)
    unseen = fitting.Measurements(
        Λ, rng.random((2000, 4)) > 0.3, rng.uniform(0, 1550, (2000, 4)) * u.nm, np.zeros((2000, 4))
    )
    for measurements in (scans, unseen):
        expected = fitting.model_intensities(chip, measurements, illumination)
        np.testing.assert_allclose(fit.predict(measurements), expected, rtol=0, atol=1e-5 * expected.max())
