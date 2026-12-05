"""Batch engine: noiseless photon rates of every output for many frames at once.

The functions work on plain NumPy arrays in SI units. The chain for a frame ``f``, a source ``s``, a telescope
``t`` and an output ``o`` is

1. input field: ``ψ[f, s, t] = sqrt(N[s, t]) exp(2iπ (p[f, t] · θ[s] + δ[f, t]) / λ)``, where ``N`` is the photon
   rate collected by the telescope, ``p`` its projected position (east, north), ``θ`` the angular offset of the
   source (east, north) and ``δ`` the piston of the telescope;
2. chip: ``φ[f, s, o] = Σ_t M[o, t] ψ[f, s, t]``, with ``M`` the transfer matrix of the chip at ``λ``;
3. output rate: sources are mutually incoherent, ``R[f, o] = Σ_s |φ[f, s, o]|²`` (photons per second).

Every chip is linear in its input fields, so its transfer matrix is obtained by propagating each unit input
(:func:`chip_matrix`); the engine therefore works with any chip.
"""

from __future__ import annotations

import astropy.units as u
import numpy as np


def chip_matrix(chip, λ: u.Quantity) -> np.ndarray:
    """Transfer matrix of a chip at wavelength ``λ``, shape ``(n_outputs, n_inputs)``.

    Column ``j`` is the output of the chip when only input ``j`` receives a unit field.
    """
    unit_inputs = np.eye(chip.nb_inputs, dtype=np.complex128)
    return np.array([chip.get_output_fields(ψ=e, λ=λ) for e in unit_inputs]).T


def source_offsets(separations: np.ndarray, position_angles: np.ndarray) -> np.ndarray:
    """Angular offsets (east, north) of sources, shape ``(n_sources, 2)``.

    ``separations`` and ``position_angles`` in radians; the offset is ``sin(ρ)`` along the direction of position
    angle ``θ`` (north through east), as in the input fields of version 0.1.
    """
    s = np.sin(separations)
    return np.column_stack([s * np.sin(position_angles), s * np.cos(position_angles)])


def input_fields(rates: np.ndarray, positions: np.ndarray, offsets: np.ndarray, pistons: np.ndarray, λ: float):
    """Complex input fields, shape ``(n_frames, n_sources, n_telescopes)``.

    Args:
        rates: Photon rate of each source on each telescope, shape ``(n_sources, n_telescopes)``, photons/s.
        positions: Projected positions, shape ``(n_frames, n_telescopes, 2)`` or ``(n_telescopes, 2)``, m.
        offsets: Angular offsets of the sources, shape ``(n_sources, 2)``, rad.
        pistons: Optical path added to each telescope, shape ``(n_frames, n_telescopes)``, m.
        λ: Wavelength, m.
    """
    positions = np.broadcast_to(positions, (pistons.shape[0], *positions.shape[-2:]))
    geometric = np.einsum("ftk,sk->fst", positions, offsets)
    phase = 2 * np.pi * (geometric + pistons[:, None, :]) / λ
    return np.sqrt(rates)[None, :, :] * np.exp(1j * phase)


def output_rates(fields: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Photon rate of each output, shape ``(n_frames, n_outputs)``: incoherent sum over the sources."""
    outputs = np.einsum("ot,fst->fso", matrix, fields)
    return np.sum(np.abs(outputs) ** 2, axis=1)


def band_weights(λ: np.ndarray) -> np.ndarray:
    """Trapezoidal weights (in nm) that integrate a spectral density sampled at ``λ`` (nm) over the band."""
    if len(λ) == 1:
        return np.ones(1)
    weights = np.zeros(len(λ))
    steps = np.diff(λ)
    weights[:-1] += steps / 2
    weights[1:] += steps / 2
    return weights


def processing_matrix(chip) -> np.ndarray:
    """Matrix ``K`` of the processed outputs (kernels), ``kernels = K @ intensities``.

    Shape ``(n_processed, n_outputs)``. The processing of every chip is a linear combination of output intensities,
    so ``K`` is read by processing each unit intensity vector.
    """
    if chip.nb_processed_outputs == 0:
        return np.zeros((0, chip.nb_raw_outputs))
    unit_outputs = np.eye(chip.nb_raw_outputs)
    return np.array([chip.process_outputs(e) for e in unit_outputs]).T


# JAX path ------------------------------------------------------------------------------------------------------------
#
# The same chain written with jax.numpy: it runs on a GPU when one is available and gives exact gradients.
# Computations use double precision inside a local ``jax.enable_x64`` context, without changing the global JAX
# configuration of the user.


def _jax_rates(rates, positions, offsets, pistons, λ, matrix):
    import jax.numpy as jnp

    positions = jnp.broadcast_to(positions, (pistons.shape[0], *positions.shape[-2:]))
    phase = 2 * jnp.pi * (jnp.einsum("ftk,sk->fst", positions, offsets) + pistons[:, None, :]) / λ
    fields = jnp.sqrt(rates)[None, :, :] * jnp.exp(1j * phase)
    outputs = jnp.einsum("ot,fst->fso", matrix, fields)
    return jnp.sum(jnp.abs(outputs) ** 2, axis=1)


def jax_output_rates(rates, positions, offsets, pistons, λ, matrix, device=None) -> np.ndarray:
    """Photon rate of each output, computed with JAX: same arguments and result as :func:`input_fields` followed by
    :func:`output_rates`. ``device`` selects a JAX device (a GPU for instance); the default device otherwise."""
    import jax

    with jax.enable_x64(True):
        arrays = [jax.device_put(np.asarray(a), device) for a in (rates, positions, offsets, pistons, matrix)]
        rates_, positions_, offsets_, pistons_, matrix_ = arrays
        return np.asarray(jax.jit(_jax_rates)(rates_, positions_, offsets_, pistons_, λ, matrix_))


def jax_gradient(metric, rates, positions, offsets, pistons, λ, matrix) -> np.ndarray:
    """Gradient of ``metric(output_rates)`` with respect to the pistons (m), shape of ``pistons``.

    ``metric`` must be written with operations JAX can differentiate (indexing, sums, ``jax.numpy`` functions).
    """
    import jax

    def objective(p):
        return metric(_jax_rates(rates, positions, offsets, p, λ, matrix))

    with jax.enable_x64(True):
        return np.asarray(jax.grad(objective)(np.asarray(pistons, dtype=float)))
