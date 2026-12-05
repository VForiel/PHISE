# `phise.fitting`

Fit of the matrix model of a photonic chip on bench measurements: the digital twin of a real chip.

## Matrix model of a chip

A chip of `phise.photonics` declares its matrix model: fixed matrices (MMI, combiners), crosstalk matrices
(`photonics.Crosstalk`, fitted, their current value being the first guess) and phase shifters (`P(φ)`, whose set
points are known). The presets have one crosstalk at the entrance and one after each layer of shifters: the shifters
are what separates the matrices, fixed combiners and crosstalk being degenerate between two layers of shifters.

```python
import astropy.units as u

from phise import photonics

chip = photonics.n4x4_t8(λ0=1.55 * u.um, crosstalk_in=None, crosstalk_out=None)  # first guess: identities
print(chip.equation())  # E_out = C_out · M · P(φ) · C_in · D · A · E_in
for parameter in chip.free_parameters():
    print(parameter)  # C_in   layer 2, guides (0, 1, 2, 3), 32 real parameters, first guess: identity
```

## Fitting phase scans of the PHOBos bench

For each combination of active inputs (shutters), each shifter is scanned alone from 0 to 2π while the outputs are
recorded. The model of each measurement is `I = |F(φ) · E|²`, with `E_on[j]` on the active inputs and `E_off[j]`
(residual injection) on the others. The defaults reproduce the CMPCE fit of the 4x4 MMI paper: soft-ℓ1 loss, first
stage on the input fields alone (the MPE model), then everything; crosstalk scaled down to `‖C‖₂ ≤ 1` and reference
gauge (real positive diagonals, real `E_on[0]`).

```python
from phise import fitting

scans = fitting.load_phase_scans("systematic_scan.npz", λ=1.55 * u.um)
fit = fitting.fit_matrix_model(chip, scans, smooth_sines=True)
print(fit.rms)  # RMS of the residuals per number of active inputs, and "all"
print(fit.n_independent, "independent parameters out of", fit.n_parameters)
twin = fit.chip  # the chip with the fitted crosstalk, ready for a Context
ξ = fit.cophasing_error(1.55 * u.um)  # static cophasing error of the bench, for Interferometer.ξ
fit.save("n4x4_t8_fit")
```

On the series 18h52 of the paper, the fit gives 27.7 ADU of RMS residual with the model without crosstalk and
12.6 ADU with it (2.8 ADU on the single-input scans), as in the paper.

Some parameter combinations are not measured: for the N4x4-T8, 60 of the 80 real parameters are independent. The
reference gauge fixes the phases and the scale, not all the 20 flat directions, so two fits of the same data from
different starting points can give matrices that differ by about 0.01 while predicting the same intensities. Compare
fits through their intensities (`fit.predict`), not through matrix elements.

```{automodule} phise.fitting
:members:
```
