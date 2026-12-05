"""Public API: explicit __all__ lists, every public name documented."""

from __future__ import annotations

import importlib

import pytest

PACKAGES = ["phise", "phise.classes", "phise.modules", "phise.examples.contexts"]


@pytest.mark.parametrize("name", PACKAGES)
def test_packages_declare_their_public_names(name):
    package = importlib.import_module(name)
    assert hasattr(package, "__all__"), f"{name} has no __all__"
    for public in package.__all__:
        assert hasattr(package, public), f"{name}.{public} is listed in __all__ but does not exist"


@pytest.mark.parametrize("name", PACKAGES)
def test_public_names_have_a_docstring(name):
    package = importlib.import_module(name)
    missing = [p for p in package.__all__ if not (getattr(package, p).__doc__ or "").strip()]
    assert not missing, f"undocumented public names in {name}: {missing}"


def test_unfinished_drafts_are_not_shipped():
    for draft in ("phise.classes.chip_new", "phise.classes.subcomponents"):
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(draft)
