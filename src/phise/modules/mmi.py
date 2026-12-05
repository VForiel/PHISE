"""Ideal 2x2 photonic combiners used by the chip models.

- ``nuller_2x2``: Hadamard combiner, one bright and one dark output.
- ``cross_recombiner_2x2``: cross recombiner with outputs in phase quadrature.
"""

import numba as nb
import numpy as np


@nb.njit(cache=True)
def nuller_2x2(beams: np.ndarray) -> np.ndarray:
    """Ideal 2x2 nuller (Hadamard) applied to two complex beams.

    Args:
        beams: Array of shape (2,) or (2, M) of input complex amplitudes.

    Returns:
        Complex array of shape (2,) or (2, M):
        - index 0: bright (constructive) output,
        - index 1: dark (destructive) output.
    """
    N = 1 / np.sqrt(2) * np.array([[1, 1], [1, -1]], dtype=np.complex128)
    return N @ beams


@nb.njit(cache=True)
def cross_recombiner_2x2(beams: np.ndarray) -> np.ndarray:
    """2x2 cross recombiner (MMI) with ideal quadrature phase.

    Args:
        beams: Array of shape (2,) or (2, M) of input complex amplitudes.

    Returns:
        Complex array of shape (2,) or (2, M) for MMI outputs.
    """
    θ: float = np.pi / 2
    S = (
        1
        / np.sqrt(2)
        * np.array([[np.exp(1j * θ / 2), np.exp(-1j * θ / 2)], [np.exp(-1j * θ / 2), np.exp(1j * θ / 2)]])
    )
    return S @ beams


IDEAL_MMI_4X4 = 0.5 * np.array(
    [[1, 1, 1, 1], [1, -1j, 1j, -1], [1, 1j, -1j, -1], [1, -1, -1, 1]],
    dtype=np.complex128,
)
"""Transfer matrix of the ideal 4x4 MMI kernel nuller: bright output, two conjugate outputs in quadrature, and a
double-Bracewell output (thesis, chapter 2)."""


def ideal_mmi_4x4_outputs(ψ: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Output intensities of the ideal 4x4 MMI: bright, darks (3) and kernel (difference of the conjugate pair)."""
    out = np.abs(IDEAL_MMI_4X4 @ np.asarray(ψ, dtype=np.complex128)) ** 2
    return float(out[0]), out[1:], np.array([out[1] - out[2]])
