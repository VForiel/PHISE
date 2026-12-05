"""Base class of the photonic chips."""

import astropy.units as u
import numpy as np

from ..modules.laugiergram import laugiergram


class Chip:
    """Photonic chip: propagates the input fields of the telescopes to its outputs.

    Subclasses implement ``get_output_fields`` (complex output fields for input fields at a wavelength) and
    ``process_outputs`` (processed observables, such as kernels, from output intensities).
    """

    _parent_interferometer: object

    def __init__(self): ...

    def get_output_fields(
        self, ψ: np.ndarray[complex], λ: u.Quantity, φ: u.Quantity | None = None, σ: u.Quantity | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Propagate input fields through the kernel nuller.

        Signature: (ψ, λ, φ=None, σ=None) -> (raw output fields, processed output fields, output field gradients, null depth).
        Must be overridden in each subclass.
        """
        raise NotImplementedError  # implemented in subclasses

    @property
    def get_output_fields_jit(self):
        """Return the chip-specific @njit function for computing output fields.

        Signature: (ψ, φ, σ, λ, λ0, output_order) -> raw output fields array.
        Must be overridden in each subclass.
        """
        raise NotImplementedError  # implemented in subclasses

    def process_outputs(self, raw_outs: np.ndarray) -> np.ndarray:
        """Process raw output fields to compute processed outputs.

        Signature: (raw_outs) -> processed outputs array.
        Must be overridden in each subclass.
        """
        raise NotImplementedError  # implemented in subclasses

    @property
    def process_outputs_jit(self):
        """Return the chip-specific @njit function for computing processed outputs.

        Signature: (raw_outs) -> processed outputs array.
        Must be overridden in each subclass.
        """
        raise NotImplementedError  # implemented in subclasses

    def laugiergram(self, show=False):
        """Figure with the phasors of each input on each output (Laugiergrams).

        ``show`` is kept for compatibility and ignored: display the returned figure.
        """
        import matplotlib.pyplot as plt

        ψs = np.eye(self.nb_inputs, dtype=np.complex128)

        phasors = np.empty((self.nb_inputs, self.nb_raw_outputs), dtype=np.complex128)
        for i in range(self.nb_inputs):
            phasors[i] = self.get_output_fields(ψs[i], self.parent_interferometer.λ)

        fig, axs = plt.subplots(
            1,
            self.nb_raw_outputs,
            figsize=(3 * self.nb_raw_outputs, 3),
            subplot_kw={"projection": "polar"},
            sharey=True,
            tight_layout=True,
        )
        for i in range(self.nb_raw_outputs):
            laugiergram(
                phasors[:, i],
                ax=axs[i],
                labels=[f"Input {j + 1}" for j in range(self.nb_inputs)] if i == 0 else None,
                relative=True,
            )
            axs[i].set_title(f"Output {i}")

        return fig
