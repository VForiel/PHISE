"""Write the frozen reference of PHISE.

Runs every case of ``tests/regression/cases.py`` with the PHISE source tree given on the command line and writes
one NPZ file per case, plus ``manifest.yml`` (versions, commit, date), into the output directory.

The reference of version 0.1.1 is produced from an unchanged checkout of commit ``db7ba06``::

    git worktree add tmp/phise-0.1.1 v0.1.1
    python validation/freeze_reference.py --source tmp/phise-0.1.1/src --out tests/reference/v0.1.1

After a physics correction, the affected cases are regenerated with the current tree
(``--source src --case <name>``), in a commit citing its entry ``Cn`` in ``CHANGELOG.md``.
"""

from __future__ import annotations

import argparse
import datetime
import importlib
import platform
import subprocess
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True, help="directory containing the 'phise' package")
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument("--case", action="append", help="only regenerate these cases")
    args = parser.parse_args()

    sys.path.insert(0, str(args.source.resolve()))
    sys.path.insert(0, str(ROOT / "tests" / "regression"))
    warnings.simplefilter("ignore")

    import numpy as np

    phise = importlib.import_module("phise")
    cases = importlib.import_module("cases")

    names = args.case or list(cases.ALL_CASES)
    args.out.mkdir(parents=True, exist_ok=True)
    for name in names:
        result = cases.ALL_CASES[name]()
        np.savez_compressed(args.out / f"{name}.npz", **result)
        print(f"{name}: {', '.join(f'{k}{tuple(v.shape)}' for k, v in result.items())}")

    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=args.source, capture_output=True, text=True
    ).stdout.strip()
    manifest = args.out / "manifest.yml"
    lines = [] if not manifest.exists() or not args.case else manifest.read_text(encoding="utf-8").splitlines()
    lines.append(f"- date: {datetime.date.today().isoformat()}")
    lines.append(f"  cases: [{', '.join(names)}]")
    lines.append(f"  source_commit: {commit or 'unknown'}")
    lines.append(f"  phise: {getattr(phise, '__version__', 'unknown')}")
    lines.append(f"  python: {platform.python_version()}")
    lines.append(f"  platform: {platform.platform()}")
    for module in ("numpy", "scipy", "astropy", "numba"):
        lines.append(f"  {module}: {importlib.import_module(module).__version__}")
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
