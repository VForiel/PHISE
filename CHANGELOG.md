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

### Removed

- Commented-out legacy code of `phise.modules.mmi`.

## [0.1.1]

Version published on PyPI; the code of commit `db7ba06` serves as the frozen reference of the tests.
