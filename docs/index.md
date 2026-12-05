# PHISE Documentation

**PHISE** (PHotonic Interferometry Simulation for Exoplanets) is a Python package for simulation and analysis of interferometric instruments using layered photonic chips for exoplanet detection.

PHISE was originally designed for the specific needs of a PhD thesis on photonic kernel nulling ([VForiel/PhD-Theory](https://github.com/VForiel/PhD-Theory)). Its scope reflects these needs.

> **Development status.** PHISE is heading for version 1.0. Every change of a numerical result is listed in the
> changelog, and the results of version 0.1.1 are kept as a reference that the tests compare against
> ([Design](design.md)). The API may still change before 1.0, with deprecation warnings; see the
> [migration guide](migration.md).

## Overview

PHISE models interferometric instruments with photonic beam combiners, from the observed scene to the detector. With PHISE you can:

- **Simulate the full chain** in a single `Context` object: target and companions → telescope array → photonic chip → camera. Derived quantities (projected positions, photon rates) always follow the parameters.
- **Follow Earth rotation**: telescope positions are projected onto the sky plane over the whole observation. Ready-made VLTI (4 UTs), LIFE and PHOBos bench contexts are provided.
- **Model photonic kernel nullers**:
  - `SuperKN`: 14 phase shifters, 7 outputs, 3 kernels.
  - `N4x4_T8` / `N4x4_D8`: 4×4 chips using crosstalk matrices measured on a real component, plus an ideal variant.
  - Any layered chip described with `phise.photonics` (Bracewell, double Bracewell, MMI kernel nuller…).
- **Include static defects and active control**: crosstalk and imperfections of the chip, static cophasing error of the system, tunable phase shifters, input attenuation and OPD.
- **Fit the matrix model of a chip** (crosstalk matrices and input fields) on phase scans measured on a bench (`phise.fitting`).
- **Calibrate the chip** by coordinate descent (any chip), trial and error, or obstruction of the inputs (SuperKN).
- **Simulate the detector**: photon noise, dark current, read-out noise, full-well saturation, gain, dark calibration, and pixel images of each output. A helper computes a reference exposure time.
- **Visualise the instrument response**: transmission maps and their gradients, phasor diagrams (Laugiergrams), projected baselines.
- **Quantify detection performance**: test statistics (Kolmogorov–Smirnov, Cramér–von Mises, Anderson–Darling, Wasserstein, Cauchy likelihood ratio…), ROC curves, power at a given false-alarm rate, contrast limits versus separation.
- **Learn calibrations and detectors** with small neural networks written in JAX (`phise.ml`).
- **Run fast**: a batch engine simulates many frames at once (numba), with a JAX path for gradients; `astropy` units at every API boundary.

The physical model, its approximations and the way results are checked are described in [Design](design.md).

## Development Notes

- **Unicode identifiers**: variables, including many API parameters, use Greek letters and symbols (`λ`, `Δλ`, `φ`, `ξ`, `ε`, `ρ`, `θ`, `Γ`, `η`…) so that the code reads like the physical expressions it implements. Each has an ASCII alias ([aliases](aliases.md)). These characters can be typed with configurable keyboard shortcuts, available natively on Linux and macOS and through [WinCompose](https://github.com/samhocevar/wincompose) on Windows.
- **Review**: the project does not yet have a strict contribution process with review by an independent contributor. Both the code and this documentation may therefore contain errors. Reports are welcome on the [GitHub repository](https://github.com/VForiel/PHISE/issues).

## Quick Links

```{toctree}
:maxdepth: 2

quickstart.md
design.md
migration.md
aliases.md
performance.md
api_references.md
contribute.md
credits.md
```

## Installation

See the [Quickstart Guide](quickstart.md) for installation instructions.

## Citation

If you use PHISE in scientific work, please cite the repository and related publications. Lead author: Vincent Foriel.

## Support

Issues and contributions are welcome on the [GitHub repository](https://github.com/VForiel/PHISE). Please note the development status warnings above before reporting issues.
