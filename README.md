# PHISE
PHotonic Interferometric Simulation for Exoplanets

PHISE simulates nulling interferometers with photonic beam combiners for the direct detection of exoplanets, from
the observed scene to the detector, and gives the tools to calibrate the photonic chip and to quantify the detection
performance.

PHISE was first written for a PhD thesis on photonic kernel nulling ([VForiel/PhD-Theory](https://github.com/VForiel/PhD-Theory));
its scope reflects these needs: kernel nullers on the VLTI, on the LIFE mission and on a laboratory bench.

Documentation: https://phise.readthedocs.io/ · Install: `pip install phise` (Python 3.12+)

```python
import phise
from phise.examples import contexts

ctx = contexts.get_VLTI().replace(seed=1)
result = ctx.simulate(n_frames=100_000)  # 7 outputs and 3 kernels per frame, about 2 µs per frame
maps = ctx.get_transmission_maps(N=100)  # transmission of every output over the field of view
```

## What PHISE does

- **End-to-end simulation**: target and companions (black-body or magnitude spectra, chromatic contrasts) →
  telescope array (2D or 3D stations, Earth rotation, space arrays) → piston (white, AR(1), power spectrum or
  measured series) → photonic chip → detector (photon, dark and read-out noise, saturation, pixel integration).
- **Fast batch engine**: many frames at once, in parallel threads, with results that do not depend on the number
  of threads; a JAX path gives gradients and runs on GPUs when available (never required).
- **Photonic chips as layers of components**: combiners (MMI, couplers), crosstalk matrices (drawn from a level
  `ε`, measured or fitted), phase shifters, splitters, delays; a static cophasing error of the system; ready-made SuperKN, N4x4-T8, Bracewell, double Bracewell
  and 4x4 MMI kernel nuller; chromatic models, including an energy-conserving one.
- **Calibration** of the phase shifters of any chip (coordinate descent of the thesis, trial and error,
  obstruction fitting) and **learned calibration** with JAX networks.
- **Detection**: test statistics with one interface (mean, median, Kolmogorov-Smirnov, Anderson-Darling, Cauchy
  likelihood ratio…), exact ROC curves, power at a false-alarm rate, bootstrap intervals, contrast limits versus
  separation, learned detectors.
- **Reproducible**: explicit seeds, contexts saved as readable JSON with units, results saved with their metadata.

## Model scope

PHISE represents the light collected by each telescope by one complex amplitude per source and per wavelength
(single-mode waveguides, scalar fields), and every photonic component by a complex transfer matrix. Polarisation,
wavefront optics and resolved sources (stellar diameter, exozodiacal disks) are out of scope. The modelling choices
and approximations are detailed in the [documentation](https://phise.readthedocs.io/).

## Reliability

- Results are checked by an independent validation suite (analytical results, publications, astropy, scipy) and
  compared with the frozen results of version 0.1.1; any change of a result is recorded in the
  [changelog](CHANGELOG.md). Version 0.2 corrects several errors of 0.1: see
  the [migration guide](docs/migration.md).
- The model, its approximations and the way results are checked are described in [docs/design.md](docs/design.md).

## Development notes

- **Unicode identifiers**: parameters are named after the physics (`λ`, `Δλ`, `φ`, `ξ`, `ε`, `ρ`, `θ`, `Γ`, `η`…);
  each has an ASCII alias (`wavelength`, `bandwidth`, `piston_rms`…).
- Contributions and reports are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md). If you use PHISE, please cite it
  ([CITATION.cff](CITATION.cff)). You can support the project through
  [GitHub Sponsors](https://github.com/sponsors/VForiel).

## AI disclosure

PHISE is mostly written by hand: it was developed during my PhD, and I wanted to understand every part of it
rather than use a black box. AI tools wrote most of the documentation (to keep it consistent with the code), helped
to find bugs and propose optimizations, and wrote part of version 0.2 (corrections and some new modules, all checked
by the validation suite); these commits are co-signed. More on the [credits page](docs/credits.md).
