# Design

This page describes what PHISE models, the approximations it makes, and how the code is organised and checked.
Read it before interpreting a result.

## Model

PHISE rests on two choices.

- **Scalar fields.** The light collected by each telescope is one complex amplitude per source and per wavelength,
  whose squared modulus is a photon rate. It is the field of the single guided mode of the chip input: the spatial
  profile of the wavefront and polarisation are not modelled.
- **Matrix description of the chip.** Every component (MMI, splitter, phase shifter, crosstalk) is a complex
  transfer matrix, and the chip applies their product to the vector of input fields,
  $\psi_\text{out} = M_n \cdots M_2 M_1\, \psi_\text{in}$. Light is never propagated inside a component. Sources are
  mutually incoherent: the output intensities are summed over the sources, $I_k = \sum_s |\psi_{\text{out},k,s}|^2$.

A simulation therefore goes: target and companions, then telescopes (photon rates and geometric phases), then chip
(transfer matrices), then camera (noise). The `Context` object holds the whole chain.

| Domain | Modelled | Not modelled |
|---|---|---|
| Scene | Star and point-like companions (contrast, separation, position angle); black-body or magnitude spectra, chromatic contrasts | Resolved sources (stellar diameter, exozodiacal disk), thermal and sky background |
| Array | 2D or 3D stations projected with hour angle, declination and latitude; space arrays turning around the line of sight; ideal delay lines | Delay-line errors |
| Time | Series of exposures over an hour-angle span; Earth rotation during an exposure | |
| Atmosphere | Piston per telescope: white Gaussian, AR(1), given power spectrum, measured series | Injection fluctuations (tip-tilt, Strehl), scintillation |
| Chip | Transfer matrices, phase shifters, crosstalk drawn from a level `ε`, measured or fitted | Propagation inside the chip, dispersion, thermal drift |
| Detector | Photon, dark and read-out noise, full well, gain, Gaussian spot per output | Non-linearity, pixel non-uniformity, excess noise, cosmic rays |

## Approximations

### Scene and photon flux

- The star and its companions are point sources. A companion of contrast `c` sends `c` times the flux of the star,
  at every wavelength unless `c` is a function of the wavelength.
- A telescope of area $a_i$ behind the global throughput `η` collects
  $\dot N_i = \eta\, f(\lambda)\, a_i\, \Delta\lambda\, \lambda / (h c)$ photons per second, with $f$ the spectral
  flux density of the star. `η` is the same for all telescopes and achromatic.
- **Monochromatic mode** (`monochromatic=True`): every photon of the band is propagated at the central wavelength.
  Bandwidth smearing is ignored.
- **Polychromatic mode**: the band is sampled at `spectral_samples` wavelengths (5 by default). The noiseless photon
  rates are computed at each of them and integrated over the band (trapezoidal rule), then the camera reads each
  output once.

### Array geometry

- Stations are given east, north (and up). They are projected on the plane perpendicular to the line of sight with
  the hour angle (positive to the west), the declination of the target and the latitude of the array: this is the
  standard $(u, v)$ projection without the $1/\lambda$ factor. A space array (`l=None`) turns rigidly around the
  line of sight, one turn per 24 h of hour angle.
- Delay lines are ideal: the star on axis reaches all inputs in phase, apart from the piston. A source in the
  direction $\hat s$ receives the geometric phase $2\pi\, (\vec p_i \cdot \hat s) / \lambda$, with $\vec p_i$ the
  projected position of telescope $i$.
- Companion angles are astronomical position angles, from north through east; on the sky `x` points east and `y`
  north.

### Atmosphere and time

- The residual piston is an optical path per telescope and per frame, the same at every wavelength. By default it
  is white and Gaussian of RMS `Γ`; `ctx.piston` takes an AR(1) process, a process of given power spectral density
  or a measured series (`phise.perturbations`).
- An observation of span `Δh` is a series of exposures of duration `e`. Earth rotation during an exposure is
  followed with `simulate(subexposures=k)`, which averages the rates over `k` parts of the exposure.

### Chips

- `SuperKN`: ideal lossless 2×2 nullers and quadrature cross-recombiners with Y-splitters. Its chromatic response
  is approximated by scaling the MMI phases by `λ0/λ`, which is not exactly unitary away from `λ0`;
  `phise.photonics` offers an energy-conserving alternative (`chromatic="unitary"`).
- `N4x4_T8`: an ideal 4×4 MMI behind four phase shifters, between input and output crosstalk matrices measured on
  the chip; `N4x4_T8_Ideal` uses identity crosstalk matrices. `N4x4_D8`: two stages of 2×2 nullers with four
  shifters each (double Bracewell), between measured crosstalk matrices. The measured matrices are neither unitary
  nor chromatic, and the shifter phases are evaluated at `λ0`: these chips have no chromatic response.
- Phase shifters (`φ`) are static optical paths, with no dispersion, thermal crosstalk or drift.
- The static errors of the system are the crosstalk matrices of the chip (achromatic; in `phise.photonics`, one at
  the entrance and one after each layer of shifters) and the static cophasing error `ξ` of the interferometer, added
  to the piston of every frame. The classes of version 0.1 keep their manufacturing errors `σ`.
- `phise.fitting` fits the matrix model of a chip (crosstalk matrices and input fields) on phase scans measured on
  a bench; on the series 18h52 it reproduces the fit of the 4x4 MMI paper.
- Kernels are linear combinations of output intensities, for instance $K = I_{D1} - I_{D2}$ for the 4×4 MMI.
- `phise.photonics` describes any chip as layers of components and warns when a matrix amplifies light (largest
  singular value above 1), as measured crosstalk matrices may do.

### Detector

- Each output falls on its own detector area as a centred Gaussian spot of width `spot_size` (pixels), integrated
  over each pixel; a single-pixel camera counts the whole output.
- The noise chain is: quantum efficiency, Poisson photo-electrons (Gaussian above 2×10⁹), Poisson dark current,
  full-well clipping, Gaussian read-out noise, gain and rounding to integer ADU, then subtraction of a master dark
  averaged over 1000 frames. An ideal camera (`ideal=True`) returns the photon counts.

## Code organisation

- **Context.** A context owns copies of the objects it receives: changing an interferometer after giving it to a
  context does not change the context. `ctx.copy()` and `ctx.replace(**changes)` give variants. Projected positions
  and photon rates are computed when read, so they always follow the parameters.
- **Batch engine.** `Context.simulate` builds arrays in SI units (input fields for sources × frames × wavelengths),
  propagates them through the chip matrix and reads them with the camera, many frames at once. The hot loops are
  compiled with numba and run on the CPU. `phise.engine` also has a JAX path for the noiseless rates, which gives
  exact gradients with respect to the set points and can run on a GPU.
- **Random numbers.** All draws come from `numpy.random.Generator` objects passed explicitly (`seed=` or `rng=`),
  never from the global NumPy state. The piston and the detector have independent streams, and the engine draws per
  block of frames, so that results do not depend on the number of threads. Same seed, platform and version give
  the same results.
- **Units and names.** Every user-facing physical quantity is an `astropy` quantity; the engine works on SI floats.
  Parameters are named after the physics (`λ`, `Δλ`, `Γ`, `φ`, `ξ`, `ε`, `ρ`, `θ`, `η`), each with an ASCII alias
  ([aliases](aliases.md)).
- **Machine learning.** `phise.ml` uses JAX (small dense networks and an Adam optimiser), with datasets generated
  by the engine.

## How results are checked

- **Independent tests** (`tests/validation/`). Expected values come from analytical results, publications or
  established libraries (astropy, scipy), never from running PHISE: transmission of a Bracewell nuller, variance of
  the piston processes, photon transfer of the detector, projection of the baselines…
- **Frozen reference of version 0.1.1** (`tests/regression/`, `tests/reference/`). The outputs of version 0.1.1 on
  a set of cases covering the API are stored. Deterministic results must agree to a relative tolerance of 1e-12;
  random ones are compared in distribution (means and standard deviations within 5σ, two-sample
  Kolmogorov-Smirnov test).
- **Corrections.** A result may differ from the reference only through a correction listed with an identifier `Cn`
  in the [changelog](https://github.com/VForiel/PHISE/blob/main/CHANGELOG.md); the affected case of the reference
  is then regenerated.

## Stability

The public API is the names listed in `__all__` of `phise` and of its subpackages. Before version 1.0, a renamed or
moved name keeps working with a `DeprecationWarning` that gives the new name; from 1.0 on, PHISE follows semantic
versioning. Saved contexts carry a format version, and later versions read earlier files.
