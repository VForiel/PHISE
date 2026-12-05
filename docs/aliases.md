# ASCII aliases

The parameters of PHISE are named after the physics (`λ`, `Δλ`, `Γ`…), so that the code reads like the equations.
Each Greek name, and a few one-letter names, also has a descriptive ASCII alias. Aliases work as keyword
arguments and as attributes; giving both names of a parameter is an error.

```python
companion = phise.Companion(contrast=1e-3, separation=4 * u.mas, position_angle=30 * u.deg)
ctx.interferometer.wavelength  # same as ctx.interferometer.λ
ctx = ctx.replace(piston_rms=10 * u.nm)  # same as Γ=10 * u.nm
```

Greek letters can be typed with configurable keyboard shortcuts, available natively on Linux and macOS and through
[WinCompose](https://github.com/samhocevar/wincompose) on Windows.

| Class | Name | ASCII alias |
|---|---|---|
| `Context` | `Δh` | `hour_angle_span` |
| `Context` | `Γ` | `piston_rms` |
| `Interferometer` | `l` | `latitude` |
| `Interferometer` | `λ` | `wavelength` |
| `Interferometer` | `Δλ` | `bandwidth` |
| `Interferometer` | `fov` | `field_of_view` |
| `Interferometer` | `η` | `throughput` |
| `Interferometer` | `ξ` | `cophasing_error` |
| `Target` | `f` | `flux` |
| `Target` | `δ` | `declination` |
| `Companion` | `c` | `contrast` |
| `Companion` | `ρ` | `separation` |
| `Companion` | `θ` | `position_angle` |
| `Telescope` | `a` | `area` |
| `Telescope` | `r` | `position` |
| `Camera` | `e` | `exposure_time` |
| `PhotonicChip` | `φ` | `set_points` |
| `PhotonicChip` | `λ0` | `design_wavelength` |
| `photonics` presets | `φ` | `set_points` |
| `photonics` presets | `λ0` | `design_wavelength` |
| `photonics` presets | `ε` | `crosstalk_level` |
| `photonics` presets | `ε_diag` | `diagonal_crosstalk_level` |
| `SuperKN` | `φ` | `set_points` |
| `SuperKN` | `σ` | `manufacturing_errors` |
| `SuperKN` | `λ0` | `design_wavelength` |

The N4x4 chips of version 0.1 (`N4x4_T8`, `N4x4_T8_Ideal`, `N4x4_D8`) have the same aliases as `SuperKN`. The errors
`σ` only remain in these classes, kept as the frozen reference of version 0.1.1 until the API freeze; the generic
chips of `phise.photonics` have no `σ`.
