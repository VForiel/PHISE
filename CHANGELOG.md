# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/) from 1.0 on. Changes of numerical results are listed in the
"Fixed" sections with an identifier `Cn`.

## [0.3.0] - unreleased

Breaking change: the static errors of the system are no longer errors `σ` of the phase shifters.

### Added — fit of the matrix model of a chip

- `phise.fitting`: `Measurements` (with `from_phase_scans`, `smooth_sines`, `select`), `load_phase_scans`,
  `Illumination`, `model_intensities`, `fit_matrix_model` and `MatrixFit` (fitted chip, RMS per number of active
  inputs, rank of the Jacobian, `predict`, `cophasing_error`, `save`/`load`). Reproduces the CMPCE fit of the 4x4 MMI
  paper on the series 18h52 (test data in `tests/validation/data/`).

### Changed — static errors (correction C13)

- **The phase shifters of `phise.photonics` only apply their set points**, `P(φ)` instead of `P(φ + σ)`: the
  argument `σ` is removed and raises a `TypeError` with a migration message. The classes of version 0.1 keep `σ`
  until the API freeze.
- New component `photonics.Crosstalk` (named, free or fixed) and `photonics.draw_crosstalk(n, ε, ε_diag)`; every preset
  has a crosstalk at the entrance and one after each layer of shifters (SuperKN: 4), identities unless the crosstalk
  level `ε` (alias `crosstalk_level`) or `ε_diag` (alias `diagonal_crosstalk_level`) is given with a `seed`.
- `PhotonicChip.equation()`, `free_parameters()`, `crosstalk()`, `with_crosstalk()`, `with_matrices()` and
  `plot_output_phase()`; ASCII aliases `set_points` and `design_wavelength`; `bright_shifters`/`kernel_shifters` for
  the trial-and-error calibration; `input_attenuation` (matrix `A` of the presets), so that the obstruction
  calibration `calibrate_obs` works on `photonics.superkn`.
- `Interferometer.ξ` (alias `cophasing_error`): static cophasing error of the system, added to the piston of every
  frame (also to given pistons and to the transmission maps); `perturbations.draw_cophasing_error(rms, n, seed)`.
- The ready-made contexts use the chips of `phise.photonics` with `ε = 0.03` and a cophasing error of 10 nm RMS;
  calibration now reaches a null floor of about 1.5×10⁻³ (C13).
- `ml.calibration_dataset`, `ml.predict_calibration` and `ml.null_depth` work on the cophasing error `ξ`.
- Context files: format version 2 (`ξ`); version 1 is read when its errors `σ` are zero.
- `phise.examples.legacy_contexts` (deprecated): the contexts of version 0.2, with the chips of version 0.1 and their
  errors `σ`, rebuilt exactly for the analyses written for 0.2, until the API freeze.

## [0.2.0] - 2026-12-05

### Added

- Detection (`phise.detection`): test statistics with one interface (including a Cauchy likelihood ratio), exact
  ROC curves, AUC, power at a false-alarm rate, bootstrap intervals, contrast limit versus separation.
- Machine learning with JAX (`phise.ml`): dense networks trained with Adam; learned calibration of the relative
  input phases from probe responses; learned detector of companions from kernel series.
- Piston processes in time (`phise.perturbations`: white, AR(1), power spectrum, user series), `ctx.piston`;
  three-dimensional stations and space arrays (`l=None`); Earth rotation during exposures
  (`simulate(subexposures=…)`); energy-conserving chromatic model of combiners (`chromatic="unitary"`).
- Spectra (`phise.spectra`): black bodies and magnitudes (J, H, K, L'); `Target.f` and `Companion.c` accept
  functions of the wavelength, used in the band integration of the polychromatic mode.
- Generic chips (`phise.photonics`): layers of combiners, phase shifters, splitters, delays; presets `superkn`,
  `n4x4_t8`, `n4x4_t8_ideal` (equal to the 0.1 classes), `bracewell`, `double_bracewell`, `mmi_kernel_nuller`;
  measured matrices saved and loaded as JSON. Calibration of any chip by coordinate descent
  (`calibration.coordinate_descent`); `Context.noiseless_rates`.
- Batch engine (`phise.engine`): `Context.simulate(n_frames, hour_angles, pistons, n_jobs)` returns a `Result`;
  `observe`, `observation_serie`, transmission maps and H0/H1 generation use it (×8 to ×400 faster, see
  `docs/performance.md`); results do not depend on `n_jobs`. JAX path with gradients (`engine.jax_output_rates`,
  `engine.jax_gradient`). The master dark is acquired when first needed.
- Contexts saved and loaded as readable JSON with units (`ctx.save(path)`, `Context.load(path)`, `phise.io`);
  `phise.results.Result`: arrays with named axes, units and metadata, saved as `.npz` without pickle.
- ASCII aliases of the Greek parameters (`wavelength` for `λ`, `piston_rms` for `Γ`, `position_angle` for `θ`…),
  as keyword arguments and attributes, listed in the documentation (`docs/aliases.md`).
- Reproducible random numbers: `Context(seed=…)`, `Camera(seed=…)`, `rng=` arguments of `observe`, `get_flux`,
  `get_image`, `take_dark`, `get_vectors`, `generate_data` and `phase.perturb`; independent streams for the piston
  and the detector; copies of a context get derived streams. The global NumPy state is no longer used.
- Explicit public API: `__all__` in `phise`, `phise.classes`, `phise.modules`, `phise.examples.contexts`; names
  exposed by the star imports of 0.1 (`phise.telescope`, `phise.superkn`…) stay available.
- `Context.copy()` and `Context.replace(**changes)`; projected positions and photon rates are computed on demand.
- `SVLTI` preset (VLTI without atmosphere).
- Independent validation suite (`tests/validation`) and frozen reference of version 0.1.1 (`tests/reference/`,
  `tests/regression/`): no numerical result changes without a correction listed in this changelog.
- Design page of the documentation (`docs/design.md`): model, approximations, how results are checked.
- Continuous integration (lint, typing, tests on Linux/Windows/macOS, docs) and PyPI publishing from GitHub
  releases; benchmarks (`benchmarks/run.py`).

### Changed

- **Companion angles are position angles**, measured from north through east (formerly from east towards north):
  `PA = 90° − θ_old` (correction C8).
- The LIFE preset observes at 4 µm (`get_LIFE(λ=1.55 * u.um)` for the former wavelength); presets take a `seed`.
- Quantities are kept exactly as given (value and unit) instead of being stored in internal units and
  converted back; parameters are checked by `phise.units` with messages naming the parameter and the expected unit;
  negative or zero wavelengths, bandwidths, areas, exposure times, separations and pistons are rejected; NumPy
  numbers are accepted for dimensionless parameters.
- Library code logs through `logging` (logger `phise.*`) instead of printing; progress and verbose messages are
  INFO records (`logging.basicConfig(level=logging.INFO)` to see them). Plotting functions return their figure
  instead of calling `plt.show()`; `plot_projected_positions` accepts `ax=`; `coordinates.plot_uv_map(N, fov)`
  works again; `Chip.laugiergram(show=...)` ignores `show`.
- Importing PHISE no longer changes the matplotlib settings (`image.origin`); its maps set `origin="lower"`
  themselves.
- `N4x4_T8_Ideal` is `N4x4_T8` with identity crosstalk matrices (same outputs).
- Packaging with hatchling, version from git tags; dependencies reduced to numpy, scipy, astropy, numba, jax and
  matplotlib (no more torch, streamlit, jupyterlab… installed with PHISE).
- `phise.__version__` comes from the package metadata; importing PHISE no longer reads `pyproject.toml` nor runs
  `git`.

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
- C10: the LIFE array is a space array (`l=None`) that turns rigidly around the line of sight. It was imitated by
  an array at the pole, whose projection shortened the baselines by `|sin δ|` = 0.904 along one direction: the
  projected baselines of the LIFE preset are now 1.106 times longer along that direction.
- C11: the kernel of the 4x4 MMI chips (`N4x4_T8`, `N4x4_T8_Ideal`, `photonics.n4x4_t8`) is the difference of the
  two quadrature outputs, `I_D1 - I_D2`. It was the difference of the second quadrature output and the
  double-Bracewell output, which is not a kernel (not antisymmetric, biased by phase errors). Raw outputs unchanged.
- C12: `perturbations.PSDPiston` draws series whose variance is the integral of their spectrum (it was twice
  that integral).

Other fixes:

- A camera switched from ideal to real mode acquires its master dark again; it kept the zero dark of the ideal mode,
  so its readings were not dark subtracted.
- `str()` of a space array (`l=None`) no longer raises.
- `N4x4_T8.calibrate` no longer clips the outputs recorded in its `depths` history.

### Removed

- Commented-out legacy code of `phise.modules.mmi`.
- The `hdr` parameter of `Camera`, which had no effect.
- Unfinished drafts `phise.classes.chip_new` and `phise.classes.subcomponents` (never functional, replaced by
  `phise.photonics`) and the empty `PhaseList` classes.

### Deprecated

- `phise.modules.ml` (TensorFlow): replaced by `phise.ml` (JAX).

## [0.1.1]

Version published on PyPI; the code of commit `db7ba06` serves as the frozen reference of the tests.
