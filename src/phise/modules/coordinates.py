"""Coordinate utilities for (u, v) maps, polar angle and separation.

This module provides utilities to generate normalized spatial coordinate
maps (u, v), the polar angle θ and angular separation ρ over a given field
of view, plus conversion helpers between (θ, ρ) and (u, v).

Docstrings follow the Google style (compatible with Sphinx Napoleon).
"""

import astropy.units as u
import matplotlib.pyplot as plt
import numba as nb
import numpy as np

try:
    plt.rcParams["image.origin"] = "lower"
except Exception:
    # Some mocked matplotlib backends or minimal stubs may not accept assignments
    pass


@nb.njit(cache=True)
def get_maps_jit(N: int, fov: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate (u, v), θ and ρ maps in polar representation (njit version).

    Args:
        N: Grid resolution (samples per axis).
        fov: Total field of view (same unit as ρ; scalar value, e.g. in mas or rad).

    Returns:
        Tuple with:
        - x_map (np.ndarray): Normalized u map of shape (N, N) in [-1, 1].
        - y_map (np.ndarray): Normalized v map of shape (N, N) in [-1, 1].
        - alpha (np.ndarray): Polar angle θ map in radians, shape (N, N).
        - theta (np.ndarray): Separation ρ map, shape (N, N), expressed in ``fov`` units.
    """
    x_map = np.zeros((N, N))
    y_map = np.zeros((N, N))
    for i, v in enumerate(np.linspace(-1, 1, N)):
        x_map[:, i] = v
        y_map[i, :] = v
    ρ_map = np.sqrt(x_map**2 + y_map**2) * fov / 2
    θ_map = np.arctan2(x_map, y_map) % (2 * np.pi)  # position angle: from north (y) through east (x)
    return x_map, y_map, θ_map, ρ_map


def get_maps(N: int, fov: u.Quantity) -> tuple[np.ndarray, np.ndarray, u.Quantity, u.Quantity]:
    """Generate (u, v), θ and ρ maps with units handling.

    This interface converts and annotates outputs with ``astropy`` units.

    Args:
        N: Grid resolution (samples per axis).
        fov: Total field of view as an ``astropy.units.Quantity`` (e.g. mas, rad).

    Returns:
        Tuple with:
        - x_map (np.ndarray): Normalized u map of shape (N, N) in [-1, 1].
        - y_map (np.ndarray): Normalized v map of shape (N, N) in [-1, 1].
        - alpha (Quantity): θ map in radians (``u.rad``), shape (N, N).
        - theta (Quantity): ρ map, shape (N, N), in ``fov`` units.
    """
    (x_map, y_map, θ_map, ρ_map) = get_maps_jit(N=N, fov=fov.value)
    θ_map *= u.rad
    ρ_map *= fov.unit
    return x_map, y_map, θ_map, ρ_map


def plot_uv_map(N: int = 101, fov: u.Quantity = 10 * u.mas):
    """Figure with the normalised sky coordinates (x east, y north), the separation and the position angle maps.

    Args:
        N: Number of pixels along each axis.
        fov: Full field of view.

    Returns:
        matplotlib.figure.Figure: The figure.
    """
    x, y, θ, ρ = get_maps(N=N, fov=fov)
    half = fov.value / 2
    extent = (-half, half, -half, half)
    fig, axs = plt.subplots(2, 2, figsize=(13, 10))
    maps = [
        (x, "x (east, normalised)"),
        (y, "y (north, normalised)"),
        (ρ.value, f"Separation ({ρ.unit})"),
        (θ.value, f"Position angle ({θ.unit})"),
    ]
    for ax, (image, title) in zip(axs.flat, maps, strict=True):
        im = ax.imshow(image, extent=extent, cmap="viridis")
        ax.set_title(title)
        ax.set_xlabel(f"East offset ({fov.unit})")
        ax.set_ylabel(f"North offset ({fov.unit})")
        fig.colorbar(im, ax=ax)
    return fig


def ρθ_to_xy(ρ: u.Quantity, θ: u.Quantity, fov: u.Quantity) -> tuple[u.Quantity, u.Quantity]:
    """Convert (θ, ρ) to Cartesian coordinates (u, v) with units.

    Args:
        θ: Position angle (north through east) in angle units (converted to ``u.rad``).
        ρ: Angular separation (converted to radians for computation).
        fov: Total field of view (converted to radians for normalization).

    Returns:
        Tuple ``(u, v)`` as unitless Quantities (normalized values),
        corresponding to normalized coordinates in [-1, 1].
    """
    θ = θ.to(u.rad).value
    ρ = ρ.to(u.rad).value
    fov = fov.to(u.rad).value
    return ρθ_to_xy_jit(ρ=ρ, θ=θ, fov=fov)


@nb.njit(cache=True)
def ρθ_to_xy_jit(ρ: float, θ: float, fov: float) -> tuple[float, float]:
    """Convert (θ, ρ) to normalized Cartesian coordinates (u, v) (njit version).

    Args:
        θ: Position angle (north through east) in radians.
        ρ: Angular separation in radians.
        fov: Total field of view in radians (used for normalization).

    Returns:
        Tuple ``(u, v)`` representing normalized positions in [-1, 1].
    """
    x = 2 * ρ / fov * np.sin(θ)  # east
    y = 2 * ρ / fov * np.cos(θ)  # north
    return x, y
