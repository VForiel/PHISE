"""Saving and loading contexts as JSON.

A context is written as a readable JSON document: every quantity is ``{"value": …, "unit": "…"}``, complex arrays
are ``{"real": […], "imag": […]}``, infinite numbers are ``"inf"``. The document starts with
``{"format": "phise-context", "version": 1}``; later versions of PHISE keep reading version 1.

Random states are not saved: the context seed is, when it is an integer.
"""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path
from typing import Any

import astropy.units as u
import numpy as np

FORMAT = "phise-context"
VERSION = 1


# Values ------------------------------------------------------------------------


def encode(value: Any) -> Any:
    """JSON-compatible form of a parameter value."""
    if isinstance(value, u.Quantity):
        return {"value": encode(value.value), "unit": (value.unit or u.dimensionless_unscaled).to_string()}
    if isinstance(value, np.ndarray):
        if np.iscomplexobj(value):
            return {"real": value.real.tolist(), "imag": value.imag.tolist()}
        return value.tolist()
    if isinstance(value, (float, np.floating)) and math.isinf(value):
        return "inf" if value > 0 else "-inf"
    if isinstance(value, np.generic):
        return value.item()
    return value


def decode(value: Any) -> Any:
    """Parameter value from its JSON form."""
    if isinstance(value, dict) and set(value) == {"value", "unit"}:
        number = value["value"]
        if isinstance(number, list):
            number = np.asarray(number, dtype=float)
        return u.Quantity(number, u.Unit(value["unit"]))
    if isinstance(value, dict) and set(value) == {"real", "imag"}:
        return np.asarray(value["real"]) + 1j * np.asarray(value["imag"])
    if value in ("inf", "-inf"):
        return float(value)
    return value


def _parameters(obj, exclude: tuple[str, ...] = ()) -> dict:
    """Constructor parameters of ``obj``, read from its attributes of the same name."""
    names = [n for n in inspect.signature(type(obj).__init__).parameters if n not in ("self", *exclude)]
    return {name: encode(getattr(obj, name)) for name in names if hasattr(obj, name)}


# Context -----------------------------------------------------------------------


def context_to_dict(ctx) -> dict:
    """JSON-compatible description of a context."""
    itf = ctx.interferometer
    return {
        "format": FORMAT,
        "version": VERSION,
        "name": ctx.name,
        "h": encode(ctx.h),
        "Δh": encode(ctx.Δh),
        "Γ": encode(ctx.Γ),
        "monochromatic": ctx.monochromatic,
        "seed": ctx.seed if isinstance(ctx.seed, int) else None,
        "interferometer": {
            "name": itf.name,
            "l": None if itf.l is None else encode(itf.l),
            "λ": encode(itf.λ),
            "Δλ": encode(itf.Δλ),
            "fov": encode(itf.fov),
            "η": itf.η,
            "telescopes": [_parameters(t) for t in itf.telescopes],
            "chip": {"type": type(itf.chip).__name__, **_parameters(itf.chip)},
            "camera": _parameters(itf.camera, exclude=("seed",)),
        },
        "target": {
            "name": ctx.target.name,
            "f": encode(ctx.target.f),
            "δ": encode(ctx.target.δ),
            "companions": [_parameters(c) for c in ctx.target.companions],
        },
    }


def context_from_dict(data: dict):
    """Context described by ``data`` (output of :func:`context_to_dict`)."""
    from .classes import Camera, Companion, Context, Interferometer, Target, Telescope, archs

    if data.get("format") != FORMAT:
        raise ValueError(f"not a PHISE context document (format {data.get('format')!r})")
    if data.get("version", 0) > VERSION:
        raise ValueError(
            f"context format version {data['version']} is newer than this PHISE ({VERSION}): upgrade PHISE"
        )

    def build(cls, params: dict):
        return cls(**{name: decode(value) for name, value in params.items()})

    itf = data["interferometer"]
    chip = dict(itf["chip"])
    chip_class = getattr(archs, chip.pop("type"))
    interferometer = Interferometer(
        name=itf["name"],
        l=None if itf["l"] is None else decode(itf["l"]),
        λ=decode(itf["λ"]),
        Δλ=decode(itf["Δλ"]),
        fov=decode(itf["fov"]),
        η=itf["η"],
        telescopes=[build(Telescope, t) for t in itf["telescopes"]],
        chip=build(chip_class, chip),
        camera=build(Camera, itf["camera"]),
    )
    target = Target(
        name=data["target"]["name"],
        f=decode(data["target"]["f"]),
        δ=decode(data["target"]["δ"]),
        companions=[build(Companion, c) for c in data["target"]["companions"]],
    )
    return Context(
        interferometer=interferometer,
        target=target,
        h=decode(data["h"]),
        Δh=decode(data["Δh"]),
        Γ=decode(data["Γ"]),
        monochromatic=data["monochromatic"],
        name=data["name"],
        seed=data.get("seed"),
    )


def save_context(ctx, path: str | Path) -> None:
    """Write a context to a JSON file."""
    Path(path).write_text(json.dumps(context_to_dict(ctx), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_context(path: str | Path):
    """Read a context from a JSON file written by :func:`save_context`."""
    return context_from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
