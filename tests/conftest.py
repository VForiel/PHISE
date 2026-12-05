"""Shared pytest configuration."""

import sys
from pathlib import Path

# Regression cases are imported as a plain module by the tests and by validation/freeze_reference.py.
sys.path.insert(0, str(Path(__file__).parent / "regression"))
