# Performance

PHISE simulates many frames at once with a batch engine (`phise.engine`): input fields, chip and detector
are evaluated with array operations on blocks of 4096 frames, and blocks can run in parallel threads.

```python
ctx = phise.examples.contexts.get_VLTI().replace(seed=1)
result = ctx.simulate(n_frames=1_000_000, n_jobs=4)   # same result whatever n_jobs
outputs, kernels = result["outputs"], result["kernels"]  # (hour angle, frame, output)
```

## Timings

Laptop CPU (Intel, 4 cores), Python 3.13, measured by `benchmarks/run.py` (results in `benchmarks/results/`).

| Operation | 0.1.1 | 0.2 | Gain |
|---|---|---|---|
| 2 000 monochromatic frames (`observation_serie`) | 0.635 s | 0.0065 s | ×97 |
| 200 polychromatic frames, 5 wavelengths | 2.52 s | 0.0061 s | ×414 |
| Transmission maps, 100 × 100 pixels | 0.060 s | 0.0032 s | ×19 |
| H0/H1 detection vectors, 2 × 1 000 frames | 0.70 s | 0.083 s | ×8.5 |
| Creation of a camera | 4 ms | 0.07 ms | ×57 |
| `simulate`, 200 000 frames, 1 thread | — | 0.50 s (2.5 µs per frame) | |
| `simulate`, 200 000 frames, 4 threads | — | 0.23 s (1.1 µs per frame) | |

## Gradients and GPUs

The noiseless part of the engine also exists in JAX: `engine.jax_output_rates` (on any JAX device, a GPU when the
`gpu` extra is installed) and `engine.jax_gradient` (gradient of a metric of the output rates with respect to the
pistons). A GPU is never required.
