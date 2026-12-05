"""Generic layered chip model."""

from __future__ import annotations

import warnings

import astropy.units as u
import numpy as np
import pytest

import phise
from phise import photonics as ph

Λ = 1.55 * u.um
HADAMARD = np.array([[1, 1], [1, -1]]) / np.sqrt(2)


def test_combiner_applies_its_matrix_to_its_guides():
    chip = ph.PhotonicChip(n_inputs=3, layers=[[ph.Combiner(HADAMARD, guides=(0, 2))]], λ0=Λ)
    expected = np.eye(3, dtype=complex)
    expected[np.ix_([0, 2], [0, 2])] = HADAMARD
    np.testing.assert_allclose(chip.matrix(Λ), expected, atol=1e-15)


def test_phase_shifters_delay_their_guides():
    chip = ph.PhotonicChip(n_inputs=2, layers=[[ph.PhaseShifters(guides=(0, 1))]], λ0=Λ)
    φ = np.array([110.0, 400.0]) * u.nm
    expected = np.diag(np.exp(2j * np.pi * np.array([110.0, 400.0]) / 1600.0))
    np.testing.assert_allclose(chip.matrix(1.6 * u.um, φ=φ), expected, atol=1e-15)
    assert chip.n_shifters == 2


def test_splitter_divides_a_guide_in_place():
    chip = ph.PhotonicChip(n_inputs=2, layers=[[ph.Splitter(guide=0)]], λ0=Λ)
    expected = np.array([[1, 0], [1, 0], [0, np.sqrt(2)]]) / np.sqrt(2)
    np.testing.assert_allclose(chip.matrix(Λ), expected, atol=1e-15)


def test_layers_apply_in_order_and_permutations_reorder_guides():
    layers = [[ph.PhaseShifters(guides=(0,))], [ph.Permutation((1, 0))]]
    chip = ph.PhotonicChip(n_inputs=2, layers=layers, λ0=Λ, φ=np.array([Λ.to_value(u.nm) / 4]) * u.nm)
    np.testing.assert_allclose(chip.get_output_fields(np.array([1.0, 0.0]), Λ), [0, 1j], atol=1e-15)


def test_kernels_are_combinations_of_output_intensities():
    chip = ph.PhotonicChip(n_inputs=2, layers=[[ph.Combiner(HADAMARD, guides=(0, 1))]], λ0=Λ, kernels=[[1, -1]])
    np.testing.assert_allclose(chip.process_outputs(np.array([3.0, 1.0])), [2.0])


def test_amplifying_matrices_are_reported():
    with pytest.warns(UserWarning, match="amplif"):
        ph.PhotonicChip(n_inputs=2, layers=[[ph.Combiner(2 * np.eye(2), guides=(0, 1))]], λ0=Λ)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ph.PhotonicChip(n_inputs=2, layers=[[ph.Combiner(HADAMARD, guides=(0, 1))]], λ0=Λ)


@pytest.mark.parametrize("λ", [Λ, 1.62 * u.um])
def test_superkn_preset_matches_the_superkn_class(λ):
    """Without crosstalk, the preset is the class of version 0.1; errors σ on the input shifters of the class are a
    static cophasing error of the inputs."""
    rng = np.random.default_rng(2)
    φ = rng.uniform(0, 1550, 14) * u.nm
    σ = np.zeros(14) * u.nm
    σ[:4] = rng.normal(0, 20, 4) * u.nm
    attenuation, opd = np.array([1.0, 0.9, 0.95, 0.8]), np.array([0.0, 12.0, -30.0, 5.0]) * u.nm
    order = [0, 2, 1, 3, 4, 6, 5]
    legacy = phise.SuperKN(φ=φ, σ=σ, λ0=Λ, output_order=order, input_attenuation=attenuation, input_opd=opd)
    chip = ph.superkn(φ=φ, λ0=Λ, output_order=order, input_attenuation=attenuation, input_opd=opd)
    cophasing = np.exp(2j * np.pi * σ[:4].to_value(u.m) / λ.to_value(u.m))
    for ψ in rng.normal(size=(5, 4)) + 1j * rng.normal(size=(5, 4)):
        np.testing.assert_allclose(
            chip.get_output_fields(ψ * cophasing, λ), legacy.get_output_fields(ψ=ψ, λ=λ), atol=1e-13
        )
    out = rng.uniform(0, 1, 7)
    np.testing.assert_allclose(chip.process_outputs(out), legacy.process_outputs(out))


@pytest.mark.parametrize("cls,preset", [(phise.N4x4_T8, ph.n4x4_t8), (phise.N4x4_T8_Ideal, ph.n4x4_t8_ideal)])
@pytest.mark.parametrize("λ", [Λ, 1.62 * u.um])
def test_n4x4_presets_match_their_classes(cls, preset, λ):
    rng = np.random.default_rng(3)
    φ = rng.uniform(0, 1550, 4) * u.nm
    legacy, chip = cls(φ=φ, σ=np.zeros(4) * u.nm, λ0=Λ), preset(φ=φ, λ0=Λ)
    for ψ in rng.normal(size=(5, 4)) + 1j * rng.normal(size=(5, 4)):
        np.testing.assert_allclose(chip.get_output_fields(ψ, λ), legacy.get_output_fields(ψ=ψ, λ=λ), atol=1e-13)
    out = rng.uniform(0, 1, 4)
    np.testing.assert_allclose(chip.process_outputs(out), legacy.process_outputs(out))


def test_presets_work_in_a_context():
    ctx = phise.examples.contexts.get_VLTI()
    ctx.interferometer.ξ = None
    λ0 = ctx.chip.λ0
    ctx.chip = phise.SuperKN(φ=np.zeros(14) * u.nm, σ=np.zeros(14) * u.nm, λ0=λ0)
    legacy = ctx.observe(upstream_pistons=np.zeros(4) * u.nm, rng=np.random.default_rng(0))
    ctx.chip = ph.superkn(λ0=λ0)
    generic = ctx.observe(upstream_pistons=np.zeros(4) * u.nm, rng=np.random.default_rng(0))
    np.testing.assert_allclose(generic, legacy, rtol=1e-9)


def test_bracewell_dark_output_follows_sin_squared():
    """Bracewell (1978): a source at angle θ along a baseline B has a dark transmission sin²(π B θ / λ)."""
    chip = ph.bracewell(λ0=Λ)
    B, λ = 50.0, Λ.to_value(u.m)
    for θ in np.linspace(0, 2e-8, 7):
        phase = np.pi * B * θ / λ
        ψ = np.array([np.exp(-1j * phase), np.exp(1j * phase)]) / np.sqrt(2)
        bright, dark = np.abs(chip.get_output_fields(ψ, Λ)) ** 2
        assert dark == pytest.approx(np.sin(phase) ** 2, abs=1e-14)
        assert bright + dark == pytest.approx(1.0)


def test_double_bracewell_null_output():
    """Double Bracewell (Angel & Woolf 1997): null output |(E1 + E4) - (E2 + E3)|² / 4, lossless chip."""
    chip = ph.double_bracewell(λ0=Λ)
    rng = np.random.default_rng(4)
    for E in rng.normal(size=(5, 4)) + 1j * rng.normal(size=(5, 4)):
        out = np.abs(chip.get_output_fields(E, Λ)) ** 2
        assert out[1] == pytest.approx(abs((E[0] + E[3]) - (E[1] + E[2])) ** 2 / 4)
        assert out.sum() == pytest.approx(np.sum(np.abs(E) ** 2))


def test_mmi_kernel_nuller_is_the_ideal_4x4_mmi():
    """Ideal 4x4 MMI kernel nuller (thesis, chapter 2): kernel = difference of the conjugate quadrature outputs."""
    chip = ph.mmi_kernel_nuller(λ0=Λ)
    M = 0.5 * np.array([[1, 1, 1, 1], [1, -1j, 1j, -1], [1, 1j, -1j, -1], [1, -1, -1, 1]])
    E = np.array([0.3 + 0.1j, -0.2j, 0.5, 0.1 - 0.4j])
    out = np.abs(M @ E) ** 2
    np.testing.assert_allclose(np.abs(chip.get_output_fields(E, Λ)) ** 2, out, atol=1e-15)
    np.testing.assert_allclose(chip.process_outputs(out), [out[1] - out[2]], atol=1e-15)


def _n4x4_chips(ideal: bool) -> list:
    zero = np.zeros(4) * u.nm
    if ideal:
        return [phise.N4x4_T8_Ideal(φ=zero, σ=zero, λ0=Λ), ph.n4x4_t8_ideal(λ0=Λ)]
    return [phise.N4x4_T8(φ=zero, σ=zero, λ0=Λ), ph.n4x4_t8(λ0=Λ)]


@pytest.mark.parametrize("chip", _n4x4_chips(ideal=False) + _n4x4_chips(ideal=True))
def test_n4x4_kernel_is_the_difference_of_the_quadrature_outputs(chip):
    """4x4 MMI kernel nuller: outputs bright, dark 1, dark 2, double Bracewell, and K = I_D1 - I_D2."""
    np.testing.assert_allclose(chip.process_outputs(np.array([10.0, 3.0, 1.0, 0.5])), [2.0])


@pytest.mark.parametrize("chip", _n4x4_chips(ideal=True))
def test_n4x4_kernel_is_odd(chip):
    """Mirrored source (conjugate input phasors): the two quadrature outputs swap, so the kernel changes sign."""
    rng = np.random.default_rng(5)
    for phases in rng.uniform(0, 2 * np.pi, (5, 4)):
        ψ = np.exp(1j * phases)
        k = chip.process_outputs(np.abs(chip.get_output_fields(ψ, Λ)) ** 2)
        k_mirror = chip.process_outputs(np.abs(chip.get_output_fields(ψ.conj(), Λ)) ** 2)
        assert abs(k[0]) > 1e-3
        np.testing.assert_allclose(k_mirror, -k, atol=1e-14)


def test_measured_matrices_round_trip(tmp_path):
    path = tmp_path / "crosstalk_in.json"
    ph.save_matrix(path, ph.CROSSTALK_IN_T8, description="input crosstalk, PHOBos bench")
    matrix, description = ph.load_matrix(path)
    np.testing.assert_array_equal(matrix, ph.CROSSTALK_IN_T8)
    assert description == "input crosstalk, PHOBos bench"
    chip = ph.n4x4_t8(crosstalk_in=matrix)
    ψ = np.array([0.5, 0.5j, -0.5, 0.5])
    np.testing.assert_allclose(chip.get_output_fields(ψ, Λ), ph.n4x4_t8().get_output_fields(ψ, Λ), atol=1e-15)


@pytest.mark.parametrize("matrix", [HADAMARD, ph.CROSS_RECOMBINER_2X2, ph.MMI_4X4], ids=["nuller", "cross", "mmi"])
def test_unitary_chromatic_model_conserves_energy(matrix):
    """Phases of the eigenmodes scale as λ/λ0 (self-imaging, Soldano & Pennings 1995): unitary at every λ."""
    guides = tuple(range(len(matrix)))
    combiner = ph.Combiner(matrix, guides, chromatic="unitary")
    λ0 = Λ.to_value(u.m)
    np.testing.assert_allclose(combiner.matrix(λ0, λ0), matrix, atol=1e-12)
    for λ in np.array([1.40, 1.50, 1.70]) * 1e-6:
        M = combiner.matrix(λ, λ0)
        np.testing.assert_allclose(M @ M.conj().T, np.eye(len(matrix)), atol=1e-12)
        assert not np.allclose(M, matrix)


def test_the_phase_scaling_model_of_version_0_1_is_not_unitary():
    """State of play, E7: scaling the phases of the matrix elements creates or destroys light away from λ0."""
    M = ph.Combiner(HADAMARD, (0, 1), chromatic="phase-scaling").matrix(1.7e-6, Λ.to_value(u.m))
    assert not np.allclose(M @ M.conj().T, np.eye(2), atol=1e-3)


def test_superkn_preset_can_use_the_unitary_chromatic_model():
    chip = ph.superkn(λ0=Λ, chromatic="unitary")
    for λ in (1.45, 1.55, 1.65) * u.um:
        assert np.linalg.svd(chip.matrix(λ), compute_uv=False).max() == pytest.approx(1.0)
