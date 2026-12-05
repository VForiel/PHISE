"""Cases of the frozen reference of PHISE 0.1.1.

Each case is a function returning a dict of NumPy arrays. The same functions are run

- by ``validation/freeze_reference.py`` on the unchanged code of version 0.1.1 (commit ``db7ba06``), to write
  ``tests/reference/v0.1.1/<case>.npz``;
- by ``tests/regression/test_reference.py`` on the current code, which compares the results.

Cases only use the public API of version 0.1.1, so that they also check its backward compatibility.
Inputs are drawn from local ``numpy.random.Generator`` objects, independent of PHISE. Stochastic cases seed the
legacy global state as well, since version 0.1.1 draws from it; their results are compared in distribution.

A case that changes after a physics correction is regenerated in a dedicated commit citing its entry
``Cn`` in ``CHANGELOG.md``.
"""

from __future__ import annotations

import warnings

import astropy.units as u
import numpy as np

import phise
from phise import Camera, Companion, Context, Interferometer, SuperKN, Target
from phise.classes import telescope as _telescope

DETERMINISTIC: dict[str, callable] = {}
STOCHASTIC: dict[str, callable] = {}


def deterministic(func):
    DETERMINISTIC[func.__name__] = func
    return func


def stochastic(func):
    STOCHASTIC[func.__name__] = func
    return func


# Building blocks --------------------------------------------------------------

Λ = 1.55 * u.um


def _σ(seed: int = 7, scale: float = 10.0) -> u.Quantity:
    return np.abs(np.random.default_rng(seed).normal(0, scale, 14)) * u.nm


def _superkn(σ=None, φ=None) -> SuperKN:
    return SuperKN(
        φ=np.zeros(14) * u.nm if φ is None else φ,
        σ=np.zeros(14) * u.nm if σ is None else σ,
        λ0=Λ,
        name="Reference SuperKN",
    )


def _ctx(
    chip=None,
    telescopes=None,
    camera=None,
    companions=None,
    h=0 * u.hourangle,
    Δh=None,
    Γ=0 * u.nm,
    δ=-64.71 * u.deg,
    l=-24.6275 * u.deg,
    λ=Λ,
    Δλ=0.1 * u.um,
    monochromatic=True,
) -> Context:
    camera = Camera(e=1 * u.s, ideal=True) if camera is None else camera
    ctx = Context(
        interferometer=Interferometer(
            l=l,
            λ=λ,
            Δλ=Δλ,
            fov=10 * u.mas,
            η=0.02,
            telescopes=_telescope.get_VLTI_UTs() if telescopes is None else telescopes,
            chip=_superkn() if chip is None else chip,
            camera=camera,
        ),
        target=Target(
            f=1e-12 * u.W / u.m**2 / u.nm,
            δ=δ,
            companions=[] if companions is None else companions,
        ),
        h=h,
        Δh=camera.e.to(u.hour).value * u.hourangle if Δh is None else Δh,
        Γ=Γ,
        monochromatic=monochromatic,
    )
    return ctx


def _companions() -> list[Companion]:
    return [
        Companion(c=1e-2, ρ=4 * u.mas, θ=0 * u.deg),
        Companion(c=3e-3, ρ=2.5 * u.mas, θ=37 * u.deg),
        Companion(c=1e-4, ρ=7 * u.mas, θ=200 * u.deg),
    ]


def _inputs(n: int = 8, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.normal(size=(n, 4)) + 1j * rng.normal(size=(n, 4))).astype(np.complex128)


# Deterministic cases ----------------------------------------------------------


@deterministic
def projected_positions():
    """Projected positions of the VLTI UTs over a grid of hour angles, latitudes and declinations."""
    out = []
    for h in (-3, -1, 0, 2.5):
        for l in (-24.6275, 10.0, 45.0):
            for δ in (-64.71, -10.0, 20.0):
                ctx = _ctx(h=h * u.hourangle, l=l * u.deg, δ=δ * u.deg)
                out.append(ctx.p.to(u.m).value)
    return {"p": np.array(out)}


@deterministic
def photon_rates():
    """Photon rate per telescope for the VLTI and LIFE arrays."""
    vlti = _ctx()
    life = _ctx(telescopes=_telescope.get_LIFE_telescopes())
    narrow = _ctx(Δλ=10 * u.nm, λ=2.2 * u.um)
    return {
        "vlti": vlti.pf.to(1 / u.s).value,
        "life": life.pf.to(1 / u.s).value,
        "narrow": narrow.pf.to(1 / u.s).value,
    }


@deterministic
def input_fields():
    """Complex input fields of the star and three companions, at two hour angles."""
    out = []
    for h in (0, 1.5):
        ctx = _ctx(companions=_companions(), h=h * u.hourangle)
        out.append(ctx.get_input_fields())
    return {"fields": np.array(out)}


def _chip_fields(chip, λs):
    ψs = _inputs()
    fields = np.array([[chip.get_output_fields(ψ=ψ, λ=λ) for ψ in ψs] for λ in λs])
    if chip.nb_processed_outputs == 0:  # N4x4_D8 0.1.1: process_outputs does not compile
        return fields, np.zeros(fields.shape[:2] + (0,))
    processed = np.array([[chip.process_outputs(np.abs(f) ** 2) for f in row] for row in fields])
    return fields, processed


@deterministic
def superkn_fields():
    """SuperKN output fields for random inputs and set points, with errors on the first layer only or all layers."""
    rng = np.random.default_rng(11)
    φ = rng.uniform(0, 1550, 14) * u.nm
    λs = (Λ, 1.62 * u.um)
    out = {}
    σ_first = np.zeros(14)
    σ_first[:4] = _σ().value[:4]
    for name, σ in (("ideal", np.zeros(14) * u.nm), ("first_layer", σ_first * u.nm), ("all_layers", _σ())):
        chip = _superkn(σ=σ, φ=φ)
        chip.input_attenuation = np.array([1.0, 0.9, 0.95, 0.85])
        chip.input_opd = np.array([0.0, 12.0, -30.0, 5.0]) * u.nm
        fields, processed = _chip_fields(chip, λs)
        out[f"{name}_fields"] = fields
        out[f"{name}_processed"] = processed
    return out


@deterministic
def superkn_analytical():
    """Closed-form SuperKN outputs."""
    bright, darks, kernels = [], [], []
    for ψ in _inputs():
        b, d, k = _superkn().expected_outputs(ψ)
        bright.append(b)
        darks.append(d)
        kernels.append(k)
    return {"bright": np.array(bright), "darks": np.array(darks), "kernels": np.array(kernels)}


@deterministic
def n4x4_fields():
    """Output fields of the N4x4 chips for random inputs and set points."""
    rng = np.random.default_rng(13)
    out = {}
    for cls, n_shifters in ((phise.N4x4_T8, 4), (phise.N4x4_T8_Ideal, 4), (phise.N4x4_D8, 8)):
        σ = np.random.default_rng(14).normal(0, 20, n_shifters) * u.nm
        chip = cls(φ=rng.uniform(0, 1550, n_shifters) * u.nm, σ=σ, λ0=Λ)
        fields, processed = _chip_fields(chip, (Λ, 1.62 * u.um))
        out[f"{cls.__name__}_fields"] = fields
        out[f"{cls.__name__}_processed"] = processed
    return out


@deterministic
def transmission_maps():
    """Numerical and analytical transmission maps of the SuperKN on the VLTI."""
    out = {}
    for name, σ in (("ideal", np.zeros(14) * u.nm), ("errors", _σ())):
        ctx = _ctx(chip=_superkn(σ=σ), h=0.7 * u.hourangle)
        raw, processed = ctx.get_transmission_maps(N=24)
        out[f"{name}_raw"] = raw
        out[f"{name}_processed"] = processed
    from phise.modules import transmission_map as tm

    ctx = _ctx(h=0.7 * u.hourangle)
    b, d, k = tm.get_analytical_transmission_map_jit(
        24, ctx.p.to(u.m).value, ctx.interferometer.λ.to(u.m).value, ctx.interferometer.fov.to(u.mas).value
    )
    out["analytical_bright"] = b
    out["analytical_darks"] = d
    out["analytical_kernels"] = k
    return out


@deterministic
def noiseless_observation():
    """Outputs of an ideal camera with given pistons, monochromatic and polychromatic, flux and image modes."""
    pistons = np.array([0.0, 20.0, -35.0, 50.0]) * u.nm
    out = {}
    for mono in (True, False):
        ctx = _ctx(chip=_superkn(σ=_σ()), companions=_companions(), monochromatic=mono)
        tag = "mono" if mono else "poly"
        out[f"{tag}_flux"] = ctx.observe(upstream_pistons=pistons, spectral_samples=5)
        ctx.camera.resolution = 5
        out[f"{tag}_image"] = ctx.observe(upstream_pistons=pistons, spectral_samples=5, mode="image")
    return out


@deterministic
def hour_angles():
    """Hour angles of a sequence of exposures."""
    ctx = _ctx(camera=Camera(e=10 * u.min, ideal=True), h=1 * u.hourangle, Δh=2 * u.hourangle)
    return {"h": ctx.get_h_range().to(u.hourangle).value}


@deterministic
def reference_exposure_time():
    """Reference exposure time for several cameras."""
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for fwc, dc, qe, spot in ((1e5, 100.0, 0.8, 1.0), (4e4, 10.0, 0.6, 2.3), (1e6, 1000.0, 1.0, 0.5)):
            camera = Camera(e=1 * u.ms, ideal=True, fwc=fwc, dc=dc, qe=qe, spot_size=spot)
            ctx = _ctx(camera=camera, Δh=1 * u.hourangle)
            out.append(ctx.get_reference_exposure_time(target_adu_fraction=0.5).to(u.s).value)
    return {"e": np.array(out)}


@deterministic
def test_statistics():
    """Every test statistic of ``ALL_TESTS`` on fixed samples."""
    from phise.modules import test_statistics as ts

    rng = np.random.default_rng(17)
    a = rng.standard_cauchy(400) * 0.3
    b = rng.standard_cauchy(400) * 0.3 + 0.2
    names = sorted(ts.ALL_TESTS)
    return {"values": np.array([float(ts.ALL_TESTS[name](a, b)) for name in names])}


@deterministic
def roc_curve():
    """ROC curve of the median statistic on fixed samples."""
    from phise.modules import roc
    from phise.modules import test_statistics as ts

    rng = np.random.default_rng(19)
    t0 = rng.normal(size=(60, 50))
    t1 = rng.normal(loc=0.3, size=(60, 50))
    pfa, pdet, thresholds = roc.compute_roc_curve(t0, t1, ts.median)
    return {"pfa": pfa, "pdet": pdet, "thresholds": thresholds}


@deterministic
def calibration_trial_error():
    """Trial-and-error calibration of a SuperKN with manufacturing errors, ideal camera, no piston."""
    ctx = _ctx(chip=_superkn(σ=_σ()))
    history = ctx.calibrate_gen(β=0.5)
    return {
        "φ": ctx.chip.φ.to(u.nm).value,
        "depth": history["depth"],
        "shifters": history["shifters"],
    }


@deterministic
def phase_and_coordinates():
    """Phase helpers and sky coordinate maps."""
    from phise.modules import coordinates, phase

    ψ = _inputs()[0]
    x, y, θ, ρ = coordinates.get_maps(N=9, fov=10 * u.mas)
    return {
        "shift": phase.shift(ψ, np.array([10, 200, 400, 1600]) * u.nm, Λ),
        "bound": phase.bound(np.array([-100.0, 0.0, 1700.0, 3200.0]) * u.nm, Λ).to(u.nm).value,
        "x": x,
        "y": y,
        "θ": θ.to(u.rad).value,
        "ρ": ρ.to(u.mas).value,
    }


# Stochastic cases -------------------------------------------------------------


def _seed(obj, seed: int) -> None:
    """Seed the random numbers: global state for 0.1.1, explicit seed from 0.2 on."""
    np.random.seed(seed)
    if hasattr(obj, "reseed"):
        obj.reseed(seed)
    elif hasattr(type(obj), "seed"):
        obj.seed = seed


@stochastic
def camera_noise():
    """Photometric values of a noisy camera for a fixed field."""
    camera = Camera(e=10 * u.ms, ron=10.0, dc=100.0, qe=0.8, gain=2.0, fwc=1e5)
    _seed(camera, 101)
    ψ = np.array([np.sqrt(2e5) + 0j, np.sqrt(5e4) + 0j])
    return {"flux": np.array([camera.get_flux(ψ) for _ in range(4000)])}


@stochastic
def observation_series():
    """Monochromatic series with piston and noisy camera on the VLTI (raw outputs and kernels)."""
    camera = Camera(e=1 * u.s, ron=10.0, dc=100.0, qe=0.8)
    ctx = _ctx(chip=_superkn(σ=_σ()), companions=_companions()[:1], camera=camera, Γ=100 * u.nm)
    _seed(ctx, 202)
    outs = ctx.observation_serie(n=3000)[:, 0, :]
    kernels = np.array([ctx.chip.process_outputs(o) for o in outs])
    return {"outputs": outs, "kernels": kernels}


@stochastic
def polychromatic_series():
    """Polychromatic observations with piston and noisy camera."""
    camera = Camera(e=1 * u.s, ron=10.0, dc=100.0, qe=0.8)
    ctx = _ctx(chip=_superkn(σ=_σ()), camera=camera, Γ=30 * u.nm, monochromatic=False)
    _seed(ctx, 303)
    return {"outputs": np.array([ctx.observe(spectral_samples=5) for _ in range(1500)])}


ALL_CASES = {**DETERMINISTIC, **STOCHASTIC}
