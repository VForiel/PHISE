# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/) from 1.0 on. Changes of numerical results are marked
with an identifier `Cn`.

## [Unreleased]

### Added

- Frozen reference of version 0.1.1 (`tests/reference/`, `tests/regression/`): no numerical result changes
  without a correction listed in this changelog.
- Continuous integration (lint, typing, tests on Linux/Windows/macOS, docs) and PyPI publishing
  workflow; benchmarks (`benchmarks/run.py`).

### Changed

- Packaging with hatchling, version from git tags; dependencies reduced to numpy, scipy, astropy, numba, jax and
  matplotlib (no more torch, streamlit, jupyterlab… installed with PHISE).
- `phise.__version__` comes from the package metadata; importing PHISE no longer reads `pyproject.toml` nor runs
  `git`.

- **Companion angles are position angles**, measured from north through east (formerly from east towards north):
  `PA = 90° − θ_old` (correction C8).
- The LIFE preset observes at 4 µm (`get_LIFE(λ=1.55 * u.um)` for the former wavelength); presets take a `seed`.

### Fixed

Physics corrections:

- C1: the detector integrates the spot over each pixel; a single pixel counts the whole output (counts were
  1/(2π) of the photons with the default camera).
- C2: manufacturing errors apply to the 14 shifters of SuperKN (only 4 were applied).
- C3: collecting areas of the UTs (8.2 m) and LIFE collectors (2 m).
- C4: the polychromatic mode integrates noiseless rates over the band and detects once.
- C5: `SuperKN.rebind_outputs` recovers the wiring of the outputs.
- C6: saturation applies to electrons, before the read-out noise.
- C7: reproducible presets.
- C9: `Camera(dc=0)`, detached telescopes, `plot_distributions` without H0, `expected_outputs` of the N4x4 chips,
  detection-capability draft and saved ROC curves no longer raise.

### Added

- `SVLTI` preset (VLTI without atmosphere); independent validation suite (`tests/validation`).

### Removed

- Commented-out legacy code of `phise.modules.mmi`.

## [0.1.1]

Version published on PyPI; the code of commit `db7ba06` serves as the frozen reference of the tests.
