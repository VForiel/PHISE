"""Indicators of the thesis studies, computed with any version of PHISE.

The same script runs on version 0.1.1 and on the current code; ``impact_report.py`` compares the two::

    python validation/impact.py --source tmp/phise-0.1.1/src --out tmp/impact-0.1.1.json
    python validation/impact.py --source src --out tmp/impact-current.json

Contexts are written explicitly with the API of 0.1.1, as a user script would, with the scenarios of the thesis
(VLTI and SVLTI at 1.55 µm, LIFE at 4 µm; companion at 4 mas and angle 0).
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=4000)
    parser.add_argument("--angle", type=float, default=0.0, help="companion angle in degrees")
    args = parser.parse_args()
    sys.path.insert(0, str(args.source.resolve()))
    warnings.simplefilter("ignore")

    import astropy.units as u
    import numpy as np

    import phise
    from phise.classes import telescope

    np.random.seed(0)  # noqa: NPY002 (version 0.1.1 draws from the global state)
    σ = np.abs(np.random.default_rng(0).normal(0, 10, 14)) * u.nm

    def scenario(name, contrast, with_companion=True):
        λ = {"VLTI": 1.55, "SVLTI": 1.55, "LIFE": 4.0}[name] * u.um
        tels = telescope.get_LIFE_telescopes() if name == "LIFE" else telescope.get_VLTI_UTs()
        companions = [phise.Companion(c=contrast, ρ=4 * u.mas, θ=args.angle * u.deg)] if with_companion else []
        return phise.Context(
            interferometer=phise.Interferometer(
                l=-90 * u.deg if name == "LIFE" else -24.6275 * u.deg,
                λ=λ,
                Δλ=0.1 * u.um,
                fov=10 * u.mas,
                η=0.02,
                telescopes=tels,
                chip=phise.SuperKN(φ=np.zeros(14) * u.nm, σ=np.zeros(14) * u.nm, λ0=λ),
                camera=phise.Camera(e=1 * u.s),
            ),
            target=phise.Target(f=1e-12 * u.W / u.m**2 / u.nm, δ=-64.71 * u.deg, companions=companions),
            h=0 * u.hourangle,
            Δh=1 * u.s.to(u.hour) * u.hourangle,
            Γ=(100 if name == "VLTI" else 1) * u.nm,
            monochromatic=True,
        )

    results = {"phise": getattr(phise, "__version__", "unknown"), "indicators": {}}
    ind = results["indicators"]

    for name, contrast in (("VLTI", 1e-2), ("SVLTI", 1e-4), ("LIFE", 1e-6)):
        h1, h0 = scenario(name, contrast), scenario(name, contrast, with_companion=False)
        out1 = np.array([h1.observe() for _ in range(args.frames)])
        out0 = np.array([h0.observe() for _ in range(args.frames)])
        k1 = np.array([h1.chip.process_outputs(o) for o in out1])
        k0 = np.array([h0.chip.process_outputs(o) for o in out0])
        ind[f"{name}: bright output, counts per 1 s exposure"] = float(np.mean(out0[:, 0]))
        ind[f"{name}: null depth (darks / bright), median"] = float(np.median(out0[:, 1:].sum(axis=1) / out0[:, 0]))
        snr = np.abs(k1.mean(axis=0) - k0.mean(axis=0)) / k0.std(axis=0)
        ind[f"{name}: kernel signal-to-noise per frame, best kernel"] = float(snr.max())
        threshold = np.quantile(np.abs(k0).max(axis=1), 0.99)
        ind[f"{name}: detection rate per frame at 1 % false alarms"] = float(
            np.mean(np.abs(k1).max(axis=1) > threshold)
        )

    calib = scenario("SVLTI", 1e-4, with_companion=False)
    calib.chip.σ = σ
    calib.camera = phise.Camera(e=1 * u.s, ideal=True)
    calib.Γ = 0 * u.nm
    raw = calib.observe()
    ind["Calibration: null depth before (errors |N(0,10 nm)|)"] = float(raw[1:].sum() / raw[0])
    history = calib.calibrate_gen(β=0.5)
    raw = calib.observe()
    ind["Calibration: null depth after trial-and-error"] = float(raw[1:].sum() / raw[0])
    ind["Calibration: iterations"] = len(history["depth"])

    exposure = scenario("VLTI", 1e-2)
    exposure.camera = phise.Camera(e=1 * u.s, fwc=1e5, dc=100.0)
    ind["Reference exposure time, VLTI, s"] = float(exposure.get_reference_exposure_time().to_value(u.s))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
