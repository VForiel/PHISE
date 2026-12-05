"""Machine learning for calibration and detection, with JAX.

Networks are small dense networks with explicit parameters (a list of ``(weights, biases)`` pairs), trained with
the Adam optimiser on CPU or GPU through JAX. Two uses:

- **calibration**: :func:`calibration_dataset` draws chips with random manufacturing errors and records their
  response to probe inputs; a network learns the relative phases to compensate, applied with
  :func:`predict_calibration`;
- **detection**: :func:`train_detector` learns to tell series of kernel values with and without companion apart;
  :func:`detector_score` gives a score evaluated with the ROC tools of :mod:`phise.detection`.
"""

from __future__ import annotations

import json
from pathlib import Path

import astropy.units as u
import numpy as np

from .units import to_value

# Networks ------------------------------------------------------------------------------------------------------------


def init_network(sizes: list[int], rng: np.random.Generator | int | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
    """Parameters of a dense network with layer sizes ``sizes`` (input, hidden…, output); Glorot initialisation."""
    rng = np.random.default_rng(rng)
    return [
        (rng.normal(0, np.sqrt(2 / (n_in + n_out)), (n_in, n_out)), np.zeros(n_out))
        for n_in, n_out in zip(sizes[:-1], sizes[1:], strict=True)
    ]


def _forward(params, x):
    import jax.numpy as jnp

    for weights, biases in params[:-1]:
        x = jnp.tanh(x @ weights + biases)
    weights, biases = params[-1]
    return x @ weights + biases


def predict(params, x: np.ndarray) -> np.ndarray:
    """Output of the network for the inputs ``x``, shape ``(n_samples, n_outputs)``."""
    import jax

    with jax.enable_x64(True):
        return np.asarray(_forward(params, np.asarray(x, dtype=float)))


def train(
    params,
    x: np.ndarray,
    y: np.ndarray,
    loss: str = "mse",
    epochs: int = 200,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    rng: np.random.Generator | int | None = None,
):
    """Train a network with Adam (Kingma & Ba 2015) on mini-batches.

    Args:
        params: Initial parameters (:func:`init_network`).
        x, y: Inputs ``(n_samples, n_inputs)`` and targets ``(n_samples, n_outputs)``.
        loss: ``"mse"`` (mean squared error) or ``"logistic"`` (binary cross-entropy on the first output, ``y`` in
            {0, 1}).
        epochs, batch_size, learning_rate: Optimisation settings.
        rng: Seed or generator of the batch order.

    Returns:
        The trained parameters and the loss on the whole training set after each epoch.
    """
    import jax
    import jax.numpy as jnp

    rng = np.random.default_rng(rng)
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)

    def objective(p, xb, yb):
        out = _forward(p, xb)
        if loss == "logistic":
            return jnp.mean(jnp.logaddexp(0.0, out[:, 0]) - yb[:, 0] * out[:, 0])
        return jnp.mean((out - yb) ** 2)

    β1, β2, ε = 0.9, 0.999, 1e-8

    @jax.jit
    def step(p, m, v, t, xb, yb):
        g = jax.grad(objective)(p, xb, yb)
        m = jax.tree_util.tree_map(lambda a, b: β1 * a + (1 - β1) * b, m, g)
        v = jax.tree_util.tree_map(lambda a, b: β2 * a + (1 - β2) * b**2, v, g)
        correction = jnp.sqrt(1 - β2**t) / (1 - β1**t)
        p = jax.tree_util.tree_map(lambda a, b, c: a - learning_rate * correction * b / (jnp.sqrt(c) + ε), p, m, v)
        return p, m, v

    with jax.enable_x64(True):
        p = jax.tree_util.tree_map(jnp.asarray, params)
        m = jax.tree_util.tree_map(jnp.zeros_like, p)
        v = jax.tree_util.tree_map(jnp.zeros_like, p)
        losses, t = [float(objective(p, x, y))], 0
        for _ in range(epochs):
            order = rng.permutation(len(x))
            for start in range(0, len(x), batch_size):
                batch = order[start : start + batch_size]
                t += 1
                p, m, v = step(p, m, v, t, x[batch], y[batch])
            losses.append(float(objective(p, x, y)))
        return [(np.asarray(w), np.asarray(b)) for w, b in p], np.array(losses)


def save(path, params, metadata: dict | None = None) -> None:
    """Write the parameters of a network and their metadata (JSON) to a ``.npz`` file (no pickle)."""
    arrays = {f"{kind}{i}": array for i, (w, b) in enumerate(params) for kind, array in (("w", w), ("b", b))}
    np.savez(path, __metadata__=np.array(json.dumps(metadata or {})), **arrays)


def load(path) -> tuple[list[tuple[np.ndarray, np.ndarray]], dict]:
    """Read a network written by :func:`save`: its parameters and metadata."""
    with np.load(Path(path), allow_pickle=False) as archive:
        n_layers = sum(1 for name in archive.files if name.startswith("w"))
        params = [(archive[f"w{i}"], archive[f"b{i}"]) for i in range(n_layers)]
        return params, json.loads(str(archive["__metadata__"]))


# Calibration ---------------------------------------------------------------------------------------------------------


def _probe_inputs(n_inputs: int) -> np.ndarray:
    """Probe input fields: every pair of inputs lit together, in phase and in quadrature."""
    probes = []
    for i in range(n_inputs):
        for j in range(i + 1, n_inputs):
            for relative_phase in (0, np.pi / 2):
                ψ = np.zeros(n_inputs, dtype=complex)
                ψ[i], ψ[j] = 1 / np.sqrt(2), np.exp(1j * relative_phase) / np.sqrt(2)
                probes.append(ψ)
    return np.array(probes)


def probe_features(chip, λ: u.Quantity, ξ: u.Quantity | None = None) -> np.ndarray:
    """Output intensities of the chip for each probe input, as one feature vector.

    ``ξ`` is a static cophasing error of the inputs (optical path per input), applied to every probe.
    """
    probes = _probe_inputs(chip.nb_inputs)
    if ξ is not None:
        probes = probes * np.exp(2j * np.pi * to_value(ξ, u.m) / to_value(λ, u.m))[None, :]
    matrix = chip.matrix(λ) if hasattr(chip, "matrix") else None
    if matrix is None:
        return np.concatenate([np.abs(chip.get_output_fields(ψ=ψ, λ=λ)) ** 2 for ψ in probes])
    return (np.abs(probes @ matrix.T) ** 2).ravel()


def calibration_dataset(chip, λ: u.Quantity, n: int, error_rms: u.Quantity, rng=None) -> tuple[np.ndarray, np.ndarray]:
    """Probe features of a chip for ``n`` random static cophasing errors of its inputs.

    Only relative phases between inputs can be measured, so the targets are the cophasing errors of inputs 2 to n
    relative to input 1, in nm. The set points are those of the chip (zero for a chip not yet calibrated).

    Returns:
        features ``(n, n_features)`` and targets ``(n, n_inputs - 1)``.
    """
    rng = np.random.default_rng(rng)
    rms = to_value(error_rms, u.nm)
    features, targets = [], []
    for _ in range(n):
        ξ = rng.normal(0, rms, chip.nb_inputs)
        features.append(probe_features(chip, λ, ξ * u.nm))
        targets.append(ξ[1:] - ξ[0])
    return np.array(features), np.array(targets)


def predict_calibration(params, chip, λ: u.Quantity, scale: u.Quantity, ξ: u.Quantity | None = None) -> u.Quantity:
    """Set points that compensate the relative cophasing errors predicted by the network (trained on targets/scale).

    The first ``chip.nb_inputs`` shifters must act on the inputs, as in the presets of :mod:`phise.photonics`.
    ``ξ`` is the cophasing error that the probes go through (unknown to the network, which only sees the outputs).
    """
    relative = predict(params, probe_features(chip, λ, ξ)[None, :])[0] * scale.to_value(u.nm)
    φ = np.zeros(chip.n_shifters)
    φ[1 : chip.nb_inputs] = -relative
    return np.mod(φ, λ.to_value(u.nm)) * u.nm


def null_depth(chip, λ: u.Quantity, ξ: u.Quantity | None = None) -> float:
    """Light of the dark outputs over the bright output for a star on axis: equal inputs in phase, up to the
    static cophasing error ``ξ`` (optical path per input)."""
    ψ = np.full(chip.nb_inputs, 1 / np.sqrt(chip.nb_inputs) + 0j)
    if ξ is not None:
        ψ = ψ * np.exp(2j * np.pi * to_value(ξ, u.m) / to_value(λ, u.m))
    out = np.abs(chip.get_output_fields(ψ, λ)) ** 2
    return float(out[1:].sum() / out[0])


# Detection -----------------------------------------------------------------------------------------------------------

_QUANTILES = np.linspace(0.05, 0.95, 19)


def detection_features(series: np.ndarray) -> np.ndarray:
    """Features of series of kernel values ``(n_series, n_frames)``: quantiles, robustly scaled."""
    series = np.asarray(series, dtype=float)
    q = np.quantile(series, _QUANTILES, axis=1).T
    scale = np.median(np.abs(series - np.median(series, axis=1, keepdims=True)), axis=1, keepdims=True) + 1e-30
    return q / scale


def train_detector(h0_series: np.ndarray, h1_series: np.ndarray, epochs: int = 200, rng=None):
    """Network scoring series of kernel values: trained to output a high score with a companion (logistic loss)."""
    rng = np.random.default_rng(rng)
    x = np.concatenate([detection_features(h0_series), detection_features(h1_series)])
    y = np.concatenate([np.zeros(len(h0_series)), np.ones(len(h1_series))])[:, None]
    params = init_network([x.shape[1], 32, 1], rng)
    params, _ = train(params, x, y, loss="logistic", epochs=epochs, rng=rng)
    return params


def detector_score(params, series: np.ndarray) -> np.ndarray:
    """Detection score of each series (higher: a companion is more likely)."""
    return predict(params, detection_features(series))[:, 0]
