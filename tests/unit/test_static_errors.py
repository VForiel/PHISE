"""Static errors of the system: crosstalk of the chip and cophasing error, instead of the errors σ."""

from __future__ import annotations

import json

import astropy.units as u
import numpy as np
import pytest

import phise
from phise import calibration, io, photonics
from phise.examples import contexts
from phise.perturbations import draw_cophasing_error

Λ = 1.55 * u.um
ξ = np.array([3.0, -12.0, 7.5, 20.0]) * u.nm


def quiet_context(chip=None, monochromatic=True):
    """SVLTI context without piston nor companion, with an ideal camera."""
    ctx = contexts.get_SVLTI().replace(Γ=0 * u.nm, monochromatic=monochromatic)
    ctx.target.companions = []
    ctx.camera = phise.Camera(e=1 * u.s, ideal=True)
    ctx.chip = photonics.superkn(λ0=Λ) if chip is None else chip
    ctx.interferometer.ξ = None
    return ctx


# Phase shifters ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("preset", ["superkn", "n4x4_t8", "n4x4_t8_ideal", "bracewell", "double_bracewell"])
def test_errors_σ_are_refused_with_a_migration_message(preset):
    with pytest.raises(TypeError, match="removed in PHISE 0.3"):
        getattr(photonics, preset)(σ=np.zeros(14) * u.nm)
    with pytest.raises(TypeError, match="removed in PHISE 0.3"):
        getattr(photonics, preset)(manufacturing_errors=np.zeros(14) * u.nm)


def test_generic_chip_refuses_σ_and_unknown_arguments():
    layers = [[photonics.PhaseShifters((0, 1))]]
    with pytest.raises(TypeError, match="removed in PHISE 0.3"):
        photonics.PhotonicChip(2, layers, Λ, σ=np.zeros(2) * u.nm)
    with pytest.raises(TypeError, match="unexpected"):
        photonics.PhotonicChip(2, layers, Λ, colour="blue")


def test_shifters_only_apply_their_set_points():
    chip = photonics.mmi_kernel_nuller(λ0=Λ)
    φ = np.array([10.0, 200.0, -30.0, 400.0]) * u.nm
    phases = np.exp(2j * np.pi * φ.to_value(u.m) / Λ.to_value(u.m))
    np.testing.assert_allclose(chip.matrix(Λ, φ), photonics.MMI_4X4 @ np.diag(phases), atol=1e-15)


# Cophasing error -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("monochromatic", [True, False])
def test_cophasing_error_adds_to_the_pistons(monochromatic):
    """A context with ξ and pistons p gives the outputs of the same context without ξ and with pistons p + ξ."""
    ctx = quiet_context(monochromatic=monochromatic)
    p = np.array([5.0, 0.0, -8.0, 2.0]) * u.nm
    without = ctx.noiseless_rates(pistons=p + ξ)
    ctx.interferometer.ξ = ξ
    np.testing.assert_allclose(ctx.noiseless_rates(pistons=p), without, rtol=1e-12)
    series = ctx.simulate(pistons=np.tile(p, (3, 1)))["outputs"][0]
    np.testing.assert_allclose(series, np.tile(without, (3, 1)), rtol=1e-12)


def test_cophasing_error_adds_to_the_given_upstream_pistons():
    ctx = quiet_context()
    p = np.array([5.0, 0.0, -8.0, 2.0]) * u.nm
    expected = ctx.observe(upstream_pistons=p + ξ, rng=0)
    ctx.interferometer.ξ = ξ
    np.testing.assert_allclose(ctx.observe(upstream_pistons=p, rng=0), expected, rtol=1e-12)


def test_cophasing_error_shifts_the_transmission_maps():
    """The maps include ξ: a 4-input chip with ξ equals the chip with set points φ = ξ on its input shifters."""
    ctx = quiet_context(photonics.mmi_kernel_nuller(λ0=Λ))
    ctx.chip.φ = ξ
    expected = ctx.get_transmission_maps(N=8)
    ctx.chip.φ = np.zeros(4) * u.nm
    ctx.interferometer.ξ = ξ
    for maps, reference in zip(ctx.get_transmission_maps(N=8), expected, strict=True):
        np.testing.assert_allclose(maps, reference, atol=1e-14)


def test_legacy_errors_on_input_shifters_are_a_cophasing_error():
    """σ on the 4 shifters of the ideal N4x4-T8 of version 0.1 equals ξ = σ upstream (exact at λ0)."""
    σ = np.array([0.0, 30.0, -10.0, 45.0]) * u.nm
    legacy = phise.N4x4_T8_Ideal(φ=np.zeros(4) * u.nm, σ=σ, λ0=Λ)
    chip = photonics.n4x4_t8_ideal(λ0=Λ)
    ψ = np.array([0.5, 0.5j, -0.5, 0.5 + 0.1j])
    cophasing = np.exp(2j * np.pi * σ.to_value(u.m) / Λ.to_value(u.m))
    np.testing.assert_allclose(chip.get_output_fields(ψ * cophasing, Λ), legacy.get_output_fields(ψ=ψ, λ=Λ), atol=1e-13)


def test_cophasing_error_must_match_the_telescopes():
    ctx = quiet_context()
    with pytest.raises(ValueError):
        ctx.interferometer.ξ = np.zeros(3) * u.nm
    ctx.interferometer.ξ = ξ
    with pytest.raises(ValueError, match="ξ"):
        ctx.interferometer.telescopes = ctx.interferometer.telescopes[:3]


def test_draw_cophasing_error_is_reproducible():
    a, b = draw_cophasing_error(10 * u.nm, 4, seed=1), draw_cophasing_error(10 * u.nm, 4, seed=1)
    np.testing.assert_array_equal(a.value, b.value)
    assert a.unit == u.nm
    assert np.std(draw_cophasing_error(10 * u.nm, 100_000, seed=2).value) == pytest.approx(10, rel=0.02)


# Crosstalk -----------------------------------------------------------------------------------------------------------


def test_crosstalk_draws_are_reproducible_and_passive():
    a = photonics.draw_crosstalk(4, 0.03, rng=5)
    np.testing.assert_array_equal(a, photonics.draw_crosstalk(4, 0.03, rng=5))
    assert np.linalg.norm(a, 2) <= 1 + 1e-12
    np.testing.assert_array_equal(photonics.draw_crosstalk(4, 0.0, rng=5), np.eye(4))


@pytest.mark.parametrize(("ε", "ε_diag"), [(0.03, None), (0.03, 0.01), (0.0, 0.05)])
def test_crosstalk_levels_are_the_rms_of_the_deviations(ε, ε_diag):
    """Off-diagonal RMS ε, diagonal RMS ε_diag (ε when not given), on the raw draw (before the passive scaling)."""
    rng = np.random.default_rng(6)
    draws = [photonics.draw_crosstalk(4, ε, ε_diag, rng, passive=False) for _ in range(5000)]
    deviations = np.array(draws) - np.eye(4)
    mask = np.eye(4, dtype=bool)
    off = np.sqrt(np.mean(np.abs(deviations[:, ~mask]) ** 2))
    diag = np.sqrt(np.mean(np.abs(deviations[:, mask]) ** 2))
    assert off == pytest.approx(ε, rel=0.02, abs=1e-12)
    assert diag == pytest.approx(ε if ε_diag is None else ε_diag, rel=0.03)


def test_superkn_has_a_crosstalk_at_the_entrance_and_after_each_layer_of_shifters():
    chip = photonics.superkn(λ0=Λ)
    shapes = {name: matrix.shape for name, matrix in chip.crosstalk().items()}
    assert shapes == {"C0": (4, 4), "C1": (4, 4), "C2": (4, 4), "C3": (7, 7)}


@pytest.mark.parametrize("preset", ["superkn", "bracewell", "double_bracewell", "mmi_kernel_nuller", "n4x4_t8"])
def test_every_section_between_shifters_has_one_crosstalk(preset):
    """One crosstalk before the first layer of shifters, and one in each section after a layer of shifters."""
    chip = getattr(photonics, preset)(λ0=Λ)
    sections, current = [], []
    for layer in chip.layers:
        if any(isinstance(c, photonics.PhaseShifters) for c in layer):
            sections.append(current)
            current = []
        else:
            current += [c for c in layer if isinstance(c, photonics.Crosstalk)]
    sections.append(current)
    assert [len(section) for section in sections] == [1] * len(sections)


def test_presets_draw_their_crosstalk_from_a_seed():
    a = photonics.superkn(ε=0.03, seed=4)
    b = photonics.superkn(crosstalk_level=0.03, seed=4)
    c = photonics.superkn(ε=0.03, seed=5)
    for name, matrix in a.crosstalk().items():
        np.testing.assert_array_equal(matrix, b.crosstalk()[name])
        assert not np.array_equal(matrix, c.crosstalk()[name])
        assert not np.allclose(matrix, np.eye(len(matrix)))
    ideal = photonics.superkn()
    assert all(np.array_equal(m, np.eye(len(m))) for m in ideal.crosstalk().values())


def test_with_crosstalk_leaves_the_original_chip_unchanged():
    chip = photonics.mmi_kernel_nuller(λ0=Λ)
    drawn = chip.with_crosstalk(0.05, seed=1)
    assert np.array_equal(chip.crosstalk()["C0"], np.eye(4))
    assert not np.array_equal(drawn.crosstalk()["C0"], np.eye(4))


def test_fixed_crosstalk_is_not_drawn():
    layers = [[photonics.Crosstalk(guides=(0, 1), free=False)], [photonics.PhaseShifters((0, 1))]]
    chip = photonics.PhotonicChip(2, layers, Λ).with_crosstalk(0.1, seed=0)
    np.testing.assert_array_equal(chip.crosstalk()["C0"], np.eye(2))
    assert chip.free_parameters() == []


def test_n4x4_t8_keeps_its_measured_matrices_unless_ε_is_given():
    np.testing.assert_array_equal(photonics.n4x4_t8().crosstalk()["C_in"], photonics.CROSSTALK_IN_T8)
    drawn = photonics.n4x4_t8(ε=0.03).crosstalk()["C_in"]
    assert not np.allclose(drawn, photonics.CROSSTALK_IN_T8)


# Calibration ---------------------------------------------------------------------------------------------------------


def test_calibration_compensates_the_cophasing_error_without_crosstalk():
    ctx = quiet_context()
    ctx.interferometer.ξ = ξ
    calibration.coordinate_descent(ctx)
    rates = ctx.noiseless_rates()
    assert rates[1:].sum() / rates[0] < 1e-9


def test_crosstalk_sets_a_floor_to_the_null():
    """With ε = 0.03, the crosstalk level of the N4x4-T8 measured on the PHOBos bench, calibration cannot reach a
    perfect null: the 4x4 MMI paper (Foriel et al.) predicts a floor of 8.7e-4 for the measured chip and measures
    9.5e-4. Bounds of one decade around that order of magnitude."""
    ctx = quiet_context(photonics.superkn(λ0=Λ, ε=0.03, seed=0))
    ctx.interferometer.ξ = ξ
    calibration.coordinate_descent(ctx)
    rates = ctx.noiseless_rates()
    assert 1e-4 < rates[1:].sum() / rates[0] < 1e-2


# Matrix model --------------------------------------------------------------------------------------------------------


def test_equation_of_the_n4x4_t8():
    assert photonics.n4x4_t8().equation() == "E_out = C_out · M · P(φ) · C_in · D · A · E_in"


def test_equation_numbers_repeated_layers():
    equation = photonics.superkn().equation()
    assert equation.startswith("E_out = Π · Π · M3 · C3 · P3(φ) · S · Π · M2 · C2 · P2(φ) · M1 · C1 · P1(φ) · C0")


def test_free_parameters_list_the_crosstalk_and_their_first_guess():
    free = photonics.n4x4_t8(crosstalk_in=None).free_parameters()
    assert [(p.name, p.layer, p.n_real) for p in free] == [("C_in", 2, 32), ("C_out", 5, 32)]
    np.testing.assert_array_equal(free[0].matrix, np.eye(4))
    np.testing.assert_array_equal(free[1].matrix, photonics.CROSSTALK_OUT_T8)
    assert "identity" in str(free[0])


def test_with_matrices_replaces_named_crosstalk():
    chip = photonics.n4x4_t8_ideal(λ0=Λ).with_matrices({"C_out": photonics.CROSSTALK_OUT_T8})
    np.testing.assert_array_equal(chip.crosstalk()["C_out"], photonics.CROSSTALK_OUT_T8)
    with pytest.raises(KeyError):
        chip.with_matrices({"C_middle": np.eye(4)})


# Serialisation and aliases -------------------------------------------------------------------------------------------


def test_contexts_save_the_cophasing_error_and_the_crosstalk(tmp_path):
    ctx = contexts.get_VLTI(seed=3)
    ctx.save(tmp_path / "ctx.json")
    loaded = phise.Context.load(tmp_path / "ctx.json")
    np.testing.assert_array_equal(loaded.interferometer.ξ.value, ctx.interferometer.ξ.value)
    np.testing.assert_array_equal(loaded.chip.matrix(Λ), ctx.chip.matrix(Λ))
    assert loaded.chip.equation() == ctx.chip.equation()


def test_files_of_version_1_are_read_when_their_errors_are_zero(tmp_path):
    ctx = quiet_context()
    data = io.context_to_dict(ctx)
    data["version"] = 1
    del data["interferometer"]["ξ"]
    data["interferometer"]["chip"]["σ"] = {"value": [0.0] * 14, "unit": "nm"}
    loaded = io.context_from_dict(json.loads(json.dumps(data)))
    np.testing.assert_array_equal(loaded.interferometer.ξ.value, np.zeros(4))
    data["interferometer"]["chip"]["σ"] = {"value": [1.0] * 14, "unit": "nm"}
    with pytest.raises(TypeError, match="removed in PHISE 0.3"):
        io.context_from_dict(json.loads(json.dumps(data)))


def test_ascii_aliases_of_the_static_errors():
    itf = quiet_context().interferometer
    itf.cophasing_error = ξ
    assert itf.ξ is itf.cophasing_error
    chip = photonics.superkn(crosstalk_level=0.0, diagonal_crosstalk_level=0.02, design_wavelength=Λ, seed=1)
    assert not np.allclose(chip.crosstalk()["C0"], np.eye(4))
    assert chip.design_wavelength == chip.λ0


# Contexts of version 0.2 -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["VLTI", "SVLTI", "LIFE"])
def test_legacy_contexts_rebuild_the_superkn_of_version_0_2(name):
    from phise.examples import legacy_contexts

    with pytest.warns(DeprecationWarning, match="rebuilds the context of PHISE 0.2"):
        ctx = getattr(legacy_contexts, f"get_{name}")(seed=4)
    assert isinstance(ctx.chip, phise.SuperKN)
    expected = np.abs(np.random.default_rng(4).normal(0, 10, 14))
    np.testing.assert_allclose(ctx.chip.σ.to_value(u.nm), expected)
    np.testing.assert_array_equal(ctx.interferometer.ξ.value, np.zeros(4))


def test_legacy_phob_context_has_the_n4x4_t8_of_version_0_1():
    from phise.examples import legacy_contexts

    with pytest.warns(DeprecationWarning):
        ctx = legacy_contexts.get_PHOB(seed=2)
    assert isinstance(ctx.chip, phise.N4x4_T8)
    np.testing.assert_allclose(ctx.chip.σ.to_value(u.um), np.random.default_rng(2).random(4) * 1.55)
