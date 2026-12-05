"""Ready-made contexts: reproducible, and matching the scenarios of the thesis (VLTI, SVLTI, LIFE).

Scenario parameters: Foriel et al., statistical analysis of kernel-nulling outputs (thesis, chapter 3, table of
the three scenarios): VLTI and SVLTI at 1.55 µm with the UTs, cophasing residual 100 nm (VLTI) or 1 nm (SVLTI);
LIFE at 4 µm with 2 m collectors and 1 nm.
"""

from __future__ import annotations

import astropy.units as u
import numpy as np
import pytest

from phise.examples import contexts


@pytest.mark.parametrize("name", ["VLTI", "SVLTI", "LIFE"])
def test_presets_are_reproducible(name):
    get = getattr(contexts, f"get_{name}")
    np.testing.assert_array_equal(get().chip.σ.value, get().chip.σ.value)
    assert not np.array_equal(get(seed=1).chip.σ.value, get(seed=2).chip.σ.value)


@pytest.mark.parametrize(
    ("name", "λ", "Γ"),
    [("VLTI", 1.55 * u.um, 100 * u.nm), ("SVLTI", 1.55 * u.um, 1 * u.nm), ("LIFE", 4 * u.um, 1 * u.nm)],
)
def test_presets_match_the_thesis_scenarios(name, λ, Γ):
    ctx = getattr(contexts, f"get_{name}")()
    # Quantities are stored in internal units and converted back: compare to rounding.
    assert u.isclose(ctx.interferometer.λ, λ, rtol=1e-12)
    assert u.isclose(ctx.chip.λ0, λ, rtol=1e-12)
    assert u.isclose(ctx.Γ, Γ, rtol=1e-12)


def test_svlti_is_the_vlti_without_atmosphere():
    vlti, svlti = contexts.get_VLTI(), contexts.get_SVLTI()
    np.testing.assert_array_equal(vlti.p.value, svlti.p.value)
    np.testing.assert_array_equal(vlti.pf.value, svlti.pf.value)
    np.testing.assert_array_equal(vlti.chip.σ.value, svlti.chip.σ.value)
