# Migrating from 0.1

Scripts written for PHISE 0.1 keep running with 0.2: the classes, functions and attribute names of 0.1 are still
there. Some **results change**, because version 0.2 corrects physical errors of 0.1. Each correction is listed in the
changelog of the repository (`CHANGELOG.md`, identifiers `Cn`).

## Results that change

| Change | What to do |
|---|---|
| Photon counts were 1/(2π) of the received photons with the default camera | Nothing: counts are now right. Signal-to-noise ratios in the photon-noise regime improve by up to √(2π) |
| Collecting areas of the VLTI UTs (×0.26) and LIFE collectors (×0.25) | Nothing |
| Manufacturing errors applied to the 14 shifters of SuperKN (4 before) | Nothing |
| Companion angles are position angles, from north through east | Replace `θ` by `90° − θ` to keep a companion where it was |
| The LIFE preset observes at 4 µm and turns in space | `get_LIFE(λ=1.55 * u.um)` for the former wavelength |
| The polychromatic mode detects the band once | Nothing |
| Presets draw their manufacturing errors from a seed | `get_VLTI(seed=…)` to change them |
| The kernel of `N4x4_T8` and `N4x4_T8_Ideal` is `I_D1 - I_D2` (it was `I_D2 - I_N`, not a kernel) | Nothing: raw outputs are unchanged |

```python
import astropy.units as u

import phise

old_angle = 30 * u.deg
companion = phise.Companion(c=1e-3, ρ=4 * u.mas, θ=90 * u.deg - old_angle)
```

## Random numbers

PHISE no longer draws from the global state of NumPy: `np.random.seed` has no effect. Give a seed to the context
(or an `rng` to a call):

```python
from phise.examples import contexts

ctx = contexts.get_VLTI().replace(seed=42)
a = ctx.observe(rng=1)
```

## Faster series

`observation_serie`, `test_statistics.get_vectors` and `roc.generate_data` run on the batch engine; for new code,
`ctx.simulate(n_frames=…)` returns a `Result` with named axes.

## Chips

New code can describe chips with `phise.photonics` (layers of components); `photonics.superkn()`,
`photonics.n4x4_t8()` and `photonics.n4x4_t8_ideal()` give the same outputs as the classes of 0.1.
`phise.calibration.coordinate_descent` calibrates any chip.
