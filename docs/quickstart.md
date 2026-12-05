# Quick start

## Installation

PHISE needs Python 3.12 or later.

```bash
pip install phise
```

For development, from a clone of the repository: `pip install -e ".[dev,docs]"`. A GPU is never required; with
an NVIDIA GPU, `pip install "phise[gpu]"` lets the JAX parts of PHISE use it.

## A first observation

Ready-made contexts reproduce the scenarios of the thesis: `get_VLTI`, `get_SVLTI` (the VLTI without atmosphere),
`get_LIFE` and `get_PHOB` (the laboratory bench).

```python
import astropy.units as u
import numpy as np

import phise
from phise.examples import contexts

ctx = contexts.get_VLTI().replace(seed=1)  # same seed, same results
print(ctx.interferometer.λ, ctx.Γ, ctx.target.companions[0].ρ)

outputs = ctx.observe()  # one exposure: detected value of each of the 7 outputs
kernels = ctx.chip.process_outputs(outputs)  # the 3 kernels
```

## Many frames at once

`simulate` runs the batch engine: noiseless photon rates of every output for many frames, then the detector. The
result keeps the axes, the units and the context that produced it.

```python
result = ctx.simulate(n_frames=20_000, n_jobs=2)
print(result["outputs"].shape, result.axes["outputs"], result.units["outputs"])
k1 = result["kernels"][0, :, 0]  # first kernel, every frame
print(f"kernel 1: median {np.median(k1):.3g}, spread {np.std(k1):.3g}")
result.save("night.npz")
```

## Building a context

Every physical quantity has a unit; Greek parameter names have ASCII aliases (see the alias table). Companion
angles are position angles, from north through east.

```python
chip = phise.photonics.superkn(λ0=1.55 * u.um, crosstalk_level=0.03, seed=0)  # static imperfections of the chip
ctx = phise.Context(
    interferometer=phise.Interferometer(
        latitude=-24.6275 * u.deg,
        wavelength=1.55 * u.um,
        bandwidth=0.1 * u.um,
        field_of_view=10 * u.mas,
        throughput=0.02,
        telescopes=phise.telescope.get_VLTI_UTs(),
        chip=chip,
        camera=phise.Camera(exposure_time=1 * u.s, ron=10.0, dc=100.0),
        cophasing_error=phise.perturbations.draw_cophasing_error(10 * u.nm, 4, seed=0),  # static, added to Γ
    ),
    target=phise.Target(
        flux=phise.spectra.magnitude(0, "H"),
        declination=-64.71 * u.deg,
        companions=[phise.Companion(contrast=1e-3, separation=4 * u.mas, position_angle=30 * u.deg)],
    ),
    h=0 * u.hourangle,
    Δh=2 * u.hourangle,
    piston_rms=100 * u.nm,
    seed=2,
)
ctx.save("my_context.json")  # readable JSON with units; phise.Context.load to read it back
```

## Calibrating the chip

```python
before = ctx.noiseless_rates()
history = phise.calibration.coordinate_descent(ctx)
after = ctx.noiseless_rates()
print(f"null depth {before[1:].sum() / before[0]:.2e} -> {after[1:].sum() / after[0]:.2e}")
```

## Detection performance

```python
from phise import detection

h0 = ctx.copy()
h0.target.companions = []
k_h0 = h0.simulate(n_frames=200 * 300)["kernels"][0][:, 0].reshape(300, 200)
k_h1 = ctx.simulate(n_frames=200 * 300)["kernels"][0][:, 0].reshape(300, 200)
reference = h0.simulate(n_frames=200)["kernels"][0][:, 0]
t0 = [detection.median_shift(s, reference) for s in k_h0]
t1 = [detection.median_shift(s, reference) for s in k_h1]
print(f"AUC {detection.auc_of(t0, t1):.3f}, power at 1 % false alarms {detection.power(t0, t1, 0.01):.2f}")
```

## Transmission maps

```python
raw_maps, kernel_maps = ctx.get_transmission_maps(N=64)
figure = ctx.plot_transmission_maps(N=64)  # a matplotlib figure, shown by notebooks
```
