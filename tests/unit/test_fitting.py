"""Fit of the matrix model of a chip on measurements (phise.fitting, spec ajustement_modele_matriciel.md)."""

from __future__ import annotations

import itertools

import astropy.units as u
import numpy as np
import pytest

from phise import fitting, photonics

Λ = 1.55 * u.um
COMBINATIONS = [c for n in range(5) for c in itertools.combinations(range(4), n)]


def scan_design(n_samples: int = 21) -> fitting.Measurements:
    """The measurement plan of the PHOBos bench: 16 combinations of active inputs, each TOPA scanned alone."""
    phases = np.linspace(0, 2 * np.pi, n_samples)
    empty = np.zeros((len(COMBINATIONS), 4, 4, n_samples))
    return fitting.Measurements.from_phase_scans(empty, phases, COMBINATIONS, Λ)


def true_bench(seed: int = 3):
    """A N4x4-T8 with random crosstalk and input fields, as on the bench (fields in √ADU, residual injection)."""
    rng = np.random.default_rng(seed)
    chip = photonics.n4x4_t8(λ0=Λ, ε=0.04, seed=seed)
    E_on = np.sqrt(500) * rng.uniform(0.8, 1.2, 4) * np.exp(1j * rng.uniform(0, 2 * np.pi, 4))
    E_off = 0.6 * (rng.normal(size=4) + 1j * rng.normal(size=4))
    return chip, fitting.Illumination(E_on, E_off)


def measured(noise: float = 0.0, seed: int = 3, n_samples: int = 21):
    chip, illumination = true_bench(seed)
    m = scan_design(n_samples)
    m.intensities = fitting.model_intensities(chip, m, illumination)
    if noise:
        m.intensities = m.intensities + np.random.default_rng(seed + 1).normal(0, noise, m.intensities.shape)
    return chip, illumination, m


def first_guess():
    return photonics.n4x4_t8(λ0=Λ, crosstalk_in=None, crosstalk_out=None)


def random_set_points(n: int = 300, seed: int = 7) -> fitting.Measurements:
    """Measurements never seen by the fit: several shifters at once, random active inputs."""
    rng = np.random.default_rng(seed)
    return fitting.Measurements(Λ, rng.random((n, 4)) > 0.3, rng.uniform(0, 1550, (n, 4)) * u.nm, np.zeros((n, 4)))


# Model ---------------------------------------------------------------------------------------------------------------


def test_model_intensities_match_the_transfer_matrix_of_the_chip():
    chip, illumination = true_bench()
    m = random_set_points(20)
    expected = [
        np.abs(chip.matrix(Λ, φ) @ illumination.fields(active[None, :])[0]) ** 2
        for active, φ in zip(m.active, m.φ, strict=True)
    ]
    np.testing.assert_allclose(fitting.model_intensities(chip, m, illumination), expected, rtol=1e-12)


def test_model_intensities_of_a_chip_with_splitters():
    chip = photonics.superkn(λ0=Λ, ε=0.03, seed=2)
    m = fitting.Measurements(
        Λ, np.ones((3, 4), bool), np.random.default_rng(0).uniform(0, 1550, (3, 14)) * u.nm, np.zeros((3, 7))
    )
    illumination = fitting.Illumination(np.array([1.0, 0.5j, -0.3, 0.2 + 0.1j]), np.zeros(4, complex))
    expected = [np.abs(chip.matrix(Λ, φ) @ illumination.E_on) ** 2 for φ in m.φ]
    np.testing.assert_allclose(fitting.model_intensities(chip, m, illumination), expected, rtol=1e-12)


def test_phase_scans_layout():
    """One measurement per combination, scanned shifter and sample; set points φ = phase λ / 2π on the scanned one."""
    m = scan_design(5)
    assert len(m) == 16 * 4 * 5
    k = 16 * 4 * 5 - 1  # last row: all inputs active, shifter 4 scanned, last sample (2π)
    assert m.active[k].all()
    np.testing.assert_allclose(m.φ[k].to_value(u.nm), [0, 0, 0, Λ.to_value(u.nm)])
    assert m.select([1]).n_active.tolist() == [1] * (4 * 4 * 5)


def test_smooth_sines_keeps_exact_sinusoids_and_rejects_other_data():
    _, _, m = measured()
    np.testing.assert_allclose(m.smooth_sines().intensities, m.intensities, rtol=1e-9, atol=1e-9)
    with pytest.raises(ValueError, match="phase scans"):
        random_set_points().smooth_sines()


def test_measurements_check_their_shapes():
    with pytest.raises(ValueError):
        fitting.Measurements(Λ, np.ones((3, 4), bool), np.zeros((2, 4)) * u.nm, np.zeros((3, 4)))


# Gauge ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(20))
def test_gauge_leaves_every_intensity_unchanged(seed):
    chip, illumination = true_bench(seed)
    matrices = {p.name: p.matrix * 1.3 for p in chip.free_parameters()}  # norms above 1
    m = random_set_points()
    before = fitting.model_intensities(chip, m, illumination, matrices)
    lit, bounded = fitting.bound_spectral_norms(illumination, matrices)
    lit, fixed = fitting.reference_gauge(chip, lit, bounded)
    np.testing.assert_allclose(fitting.model_intensities(chip, m, lit, fixed), before, rtol=1e-12)
    assert all(np.linalg.norm(C, 2) <= 1 + 1e-12 for C in fixed.values())


def test_reference_gauge_is_the_gauge_of_the_4x4_mmi_paper():
    """reference_gauge of N4x4_T8-characterization/src/model.py: real positive diagonals of C_in and C_out (column
    phases of C_in moved into the fields, row phases of C_out removed), real E_on[0]."""
    chip, illumination = true_bench(5)
    C_in, C_out = chip.crosstalk()["C_in"], chip.crosstalk()["C_out"]
    lit, fixed = fitting.reference_gauge(chip, illumination, {"C_in": C_in, "C_out": C_out})

    column = np.exp(1j * np.angle(np.diag(C_in)))
    row = np.exp(1j * np.angle(np.diag(C_out)))
    global_phase = np.exp(1j * np.angle(illumination.E_on[0] * column[0]))
    np.testing.assert_allclose(fixed["C_in"], C_in / column[None, :], rtol=1e-14)
    np.testing.assert_allclose(fixed["C_out"], C_out / row[:, None], rtol=1e-14)
    np.testing.assert_allclose(lit.E_on, illumination.E_on * column / global_phase, rtol=1e-14)
    np.testing.assert_allclose(lit.E_off, illumination.E_off * column / global_phase, rtol=1e-14)


# Fit -----------------------------------------------------------------------------------------------------------------


def test_fit_recovers_a_chip_without_noise():
    _, illumination, m = measured()
    truth, _ = true_bench()
    fit = fitting.fit_matrix_model(first_guess(), m, rank=False)
    assert fit.rms["all"] < 1e-6 * m.intensities.mean()
    # Compare intensities, not parameters: the gauge freedoms that are not fixed leave them undetermined.
    unseen = random_set_points()
    expected = fitting.model_intensities(truth, unseen, illumination)
    np.testing.assert_allclose(fit.predict(unseen), expected, rtol=1e-6, atol=1e-6 * expected.max())


def test_fit_with_noise_leaves_residuals_at_the_noise_level():
    _, _, m = measured(noise=5.0)
    fit = fitting.fit_matrix_model(first_guess(), m, loss="linear", rank=False)
    assert fit.rms["all"] == pytest.approx(5.0, rel=0.05)


def test_the_measurements_constrain_60_of_the_80_parameters():
    """4x4 MMI paper: 80 real parameters (E_on, E_off, C_in, C_out), 60 independent, 20 gauge freedoms."""
    _, _, m = measured()
    fit = fitting.fit_matrix_model(first_guess(), m)
    assert (fit.n_independent, fit.n_parameters) == (60, 80)


def test_fit_leaves_the_first_guess_unchanged_and_returns_a_usable_chip():
    _, _, m = measured()
    chip = first_guess()
    fit = fitting.fit_matrix_model(chip, m, rank=False)
    assert np.array_equal(chip.crosstalk()["C_in"], np.eye(4))
    np.testing.assert_array_equal(fit.chip.crosstalk()["C_in"], fit.matrices["C_in"])
    assert fit.first_guess is chip
    assert fit.residuals.shape == m.intensities.shape


def test_rms_is_computed_on_every_measurement_given():
    _, _, m = measured(noise=2.0)
    fit = fitting.fit_matrix_model(first_guess(), m, n_active=(1, 2), smooth_sines=True, rank=False)
    assert set(fit.rms) == {0, 1, 2, 3, 4, "all"}


def test_illumination_stage_alone_is_the_model_without_crosstalk():
    """With the identity as first guess, the stage "illumination" is the MPE model of the paper: C_in = C_out = 1."""
    _, _, m = measured()
    fit = fitting.fit_matrix_model(first_guess(), m, stages=("illumination",), gauge=None, rank=False)
    for C in fit.matrices.values():
        np.testing.assert_array_equal(C, np.eye(4))


def test_fixed_crosstalk_is_not_fitted():
    _, _, m = measured()
    layers = [
        [photonics.Crosstalk(guides=(0, 1, 2, 3), name="C_in", free=False)],
        [photonics.PhaseShifters((0, 1, 2, 3), chromatic=False)],
        [photonics.Combiner(photonics.MMI_4X4, (0, 1, 2, 3))],
        [photonics.Crosstalk(guides=(0, 1, 2, 3), name="C_out")],
    ]
    chip = photonics.PhotonicChip(4, layers, Λ)
    fit = fitting.fit_matrix_model(chip, m, rank=False)
    assert list(fit.matrices) == ["C_out"]
    np.testing.assert_array_equal(fit.chip.crosstalk()["C_in"], np.eye(4))


def test_cophasing_error_of_the_bench_comes_from_the_input_fields():
    """Without crosstalk, the phases of E_on are the cophasing error of the bench (input 1 as reference)."""
    chip = photonics.n4x4_t8_ideal(λ0=Λ)
    ξ = np.array([0.0, 30.0, -20.0, 55.0])
    illumination = fitting.Illumination(20 * np.exp(2j * np.pi * ξ / Λ.to_value(u.nm)), np.zeros(4, complex))
    m = scan_design()
    m.intensities = fitting.model_intensities(chip, m, illumination)
    layers = [
        [photonics.PhaseShifters((0, 1, 2, 3), chromatic=False)],
        [photonics.Combiner(photonics.MMI_4X4, (0, 1, 2, 3))],
    ]
    fit = fitting.fit_matrix_model(photonics.PhotonicChip(4, layers, Λ), m, fit_residual_injection=False, rank=False)
    np.testing.assert_allclose(fit.cophasing_error(Λ).to_value(u.nm), ξ, atol=1e-6)


def test_fit_saves_and_loads(tmp_path):
    _, _, m = measured()
    fit = fitting.fit_matrix_model(first_guess(), m, rank=False)
    fit.save(tmp_path / "fit")
    chip, illumination = fitting.MatrixFit.load(tmp_path / "fit", first_guess())
    np.testing.assert_array_equal(chip.crosstalk()["C_out"], fit.matrices["C_out"])
    np.testing.assert_array_equal(illumination.E_on, fit.illumination.E_on)


def test_unknown_options_are_rejected():
    _, _, m = measured()
    with pytest.raises(ValueError, match="stage"):
        fitting.fit_matrix_model(first_guess(), m, stages=("everything",))
    with pytest.raises(ValueError, match="gauge"):
        fitting.fit_matrix_model(first_guess(), m, stages=(), gauge="minimal", rank=False)
