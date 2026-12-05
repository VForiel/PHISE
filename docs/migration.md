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
| Presets draw their static errors from a seed | `get_VLTI(seed=…)` to change them |
| The kernel of `N4x4_T8` and `N4x4_T8_Ideal` is `I_D1 - I_D2` (it was `I_D2 - I_N`, not a kernel) | Nothing: raw outputs are unchanged |
| Version 0.3: the ready-made contexts use the chips of `phise.photonics`, with a crosstalk level `ε = 0.03` and a static cophasing error of 10 nm RMS instead of the errors `σ`: calibration now reaches a floor of about 1e-3 | See below |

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

New code can describe chips with `phise.photonics` (layers of components); without crosstalk,
`photonics.superkn()`, `photonics.n4x4_t8()` and `photonics.n4x4_t8_ideal()` give the same outputs as the classes of
0.1 with `σ = 0`. `phise.calibration.coordinate_descent` calibrates any chip.

## From 0.2 to 0.3: static errors, no more `σ`

The phase shifters of `phise.photonics` only apply their set points, `P(φ)` instead of `P(φ + σ)`. An error on a
shifter could not be told apart from an offset of its set point, so calibration always cancelled it and no null floor
appeared. The static errors are now:

- the **crosstalk matrices** of the chip, one at the entrance and one after each layer of shifters, drawn around the
  identity with the level `ε` (alias `crosstalk_level`; `ε_diag` for the diagonal, `ε` by default), measured, or
  fitted on bench data;
- the **static cophasing error** `ξ` of the interferometer (alias `cophasing_error`), one optical path per telescope,
  added to the piston of every frame.

Analyses written for version 0.2 can keep their results with `phise.examples.legacy_contexts` (same functions as
`contexts`, deprecated): it rebuilds the contexts of version 0.2 exactly, with the chips of version 0.1 and their
errors `σ`, until the API freeze.

Passing `σ` to a chip of `phise.photonics` raises a `TypeError`. The classes of 0.1 (`SuperKN`, `N4x4_T8`…) keep
`σ` until the API freeze: errors on their input shifters are a cophasing error, errors on internal shifters have no
exact equivalent (use `ε`).

```python
import astropy.units as u

from phise import photonics
from phise.examples import contexts
from phise.perturbations import draw_cophasing_error

ctx = contexts.get_VLTI()
ctx.chip = photonics.superkn(λ0=1.55 * u.um, crosstalk_level=0.03, seed=1)  # was σ=… on the 14 shifters
ctx.interferometer.cophasing_error = draw_cophasing_error(10 * u.nm, 4, seed=1)  # was σ on the input shifters
```
