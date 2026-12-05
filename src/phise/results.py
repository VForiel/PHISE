"""Results of simulations: arrays with named axes, units and metadata."""

from __future__ import annotations

import datetime
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class Result:
    """Arrays produced by a simulation, with what is needed to understand and reproduce them.

    Attributes:
        data: Arrays by name, e.g. ``{"outputs": array of shape (n_frames, n_outputs)}``.
        axes: Names of the axes of each array, e.g. ``{"outputs": ("frame", "output")}``.
        units: Unit of each array, as text (``"adu"``, ``"photon / s"``…).
        metadata: Free information: PHISE version (added automatically), seed, context description, date…
    """

    data: dict[str, np.ndarray]
    axes: dict[str, tuple[str, ...]] = field(default_factory=dict)
    units: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        from . import __version__

        self.metadata.setdefault("phise", __version__)
        self.metadata.setdefault("created", datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"))

    def __getitem__(self, name: str) -> np.ndarray:
        return self.data[name]

    def save(self, path: str | Path) -> None:
        """Write the arrays and their description to a NumPy ``.npz`` file (no pickle)."""
        header = {"axes": {k: list(v) for k, v in self.axes.items()}, "units": self.units, "metadata": self.metadata}
        arrays: dict[str, Any] = {"__phise_result__": np.array(json.dumps(header, ensure_ascii=False)), **self.data}
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: str | Path) -> Result:
        """Read a result written by :meth:`save`."""
        with np.load(path, allow_pickle=False) as archive:
            header = json.loads(str(archive["__phise_result__"]))
            data = {name: archive[name] for name in archive.files if name != "__phise_result__"}
        return cls(
            data=data,
            axes={k: tuple(v) for k, v in header["axes"].items()},
            units=header["units"],
            metadata=header["metadata"],
        )
