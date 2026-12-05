"""Check that the analyses of PhD-Theory still import with the current PHISE.

PhD-Theory is a separate repository that uses PHISE heavily; it cannot be cloned by the CI of PHISE. Run this
script locally with the PhD-Theory environment and the PHISE source tree first on the path::

    /path/to/PhD-Theory/.venv/bin/python validation/phd_theory_smoke.py /path/to/PhD-Theory

Every package of ``src/analysis`` is imported; the script fails if one of them fails because of PHISE.
"""

from __future__ import annotations

import importlib
import sys
import traceback
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    thesis = Path(sys.argv[1]).resolve()
    sys.path[:0] = [str(ROOT / "src"), str(thesis), str(thesis / "src")]
    warnings.simplefilter("ignore")
    import phise

    print(f"phise {phise.__version__} from {Path(phise.__file__).parent}")
    failures = 0
    for package in sorted(p.name for p in (thesis / "src" / "analysis").iterdir() if (p / "__init__.py").exists()):
        try:
            importlib.import_module(f"analysis.{package}")
            print(f"ok      {package}")
        except Exception:
            failures += 1
            print(f"FAILED  {package}")
            traceback.print_exc(limit=-2)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
