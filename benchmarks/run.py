"""Performance benchmarks of PHISE.

Measures the operations that dominate real studies and writes the timings to ``benchmarks/results/<label>.json``::

    python benchmarks/run.py --label 0.1.1 --source tmp/phise-0.1.1/src
    python benchmarks/run.py --label current

Each timing is the best of a few repetitions, after a warm-up run that triggers numba compilation. Only the
public API of version 0.1.1 is used, so that every version can be measured with the same script.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def best_time(func, repeat: int = 3) -> float:
    func()  # warm-up (compilation)
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        func()
        times.append(time.perf_counter() - start)
    return min(times)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--source", type=Path, default=ROOT / "src")
    args = parser.parse_args()

    start = time.perf_counter()
    sys.path.insert(0, str(args.source.resolve()))
    import astropy.units as u
    import numpy as np

    import phise

    import_time = time.perf_counter() - start
    warnings.simplefilter("ignore")

    def vlti():
        ctx = phise.examples.contexts.VLTI.get()
        ctx.Δh = ctx.camera.e.to(u.hour).value * u.hourangle
        return ctx

    preset_time = best_time(vlti, repeat=1)
    ctx = vlti()

    n_mono = 2000
    mono = best_time(lambda: ctx.observation_serie(n=n_mono))

    poly_ctx = vlti()
    poly_ctx.monochromatic = False
    n_poly = 200
    poly = best_time(lambda: poly_ctx.observation_serie(n=n_poly))

    tmap = best_time(lambda: ctx.get_transmission_maps(N=100))

    camera = best_time(lambda: phise.Camera(e=1 * u.s), repeat=3)

    from phise.modules import test_statistics

    h0h1_ctx = vlti()
    with_progress = {"progress_callback": lambda _: None}
    h0h1 = best_time(lambda: test_statistics.get_vectors(h0h1_ctx, nmc=10, size=100, **with_progress), repeat=1)

    batch = {}
    if hasattr(ctx, "simulate"):
        n_batch = 200_000
        for n_jobs in (1, 4):
            batch[f"simulate_{n_batch}_frames_{n_jobs}_threads"] = best_time(
                lambda n_jobs=n_jobs: ctx.simulate(n_frames=n_batch, n_jobs=n_jobs), repeat=2
            )

    results = {
        "label": args.label,
        "phise": getattr(phise, "__version__", "unknown"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "numpy": np.__version__,
        "seconds": {
            "import": import_time,
            "vlti_preset": preset_time,
            "camera_creation": camera,
            f"monochromatic_frames_{n_mono}": mono,
            f"polychromatic_frames_{n_poly}_x5": poly,
            "transmission_maps_100x100": tmap,
            "h0_h1_vectors_1000x2": h0h1,
            **batch,
        },
        "per_frame_ms": {
            "monochromatic": mono / n_mono * 1e3,
            "polychromatic_5_samples": poly / n_poly * 1e3,
            "h0_h1_pair": h0h1 / 1000 * 1e3,
        },
    }
    out = ROOT / "benchmarks" / "results" / f"{args.label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
