"""Trial-and-error calibration of the phase shifters of a kernel nuller (SuperKN and the N4x4 chips)."""

import logging

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np

from ..phase import bound

logger = logging.getLogger(__name__)


def calibrate_gen(
    ctx,
    β: float,
    verbose: bool = False,
    plot: bool = False,
    figsize: tuple = (10, 10),
    save_as=None,
) -> dict:
    """Calibrate the shifters by trial and error on simulated observations of ``ctx``.

    Each shifter is tried at ±Δφ around its value and moved to the best of the three positions. The shifters of
    ``chip.bright_shifters_indices`` (they send the light to the bright output) maximise the bright output; those of
    ``chip.kernel_shifters_indices`` (they balance the dark outputs) minimise the mean absolute kernel. After each pass
    the step is multiplied by ``β``, from λ/4 down to 1e-6 (unit of λ). The context is changed: its hour-angle span
    is reduced to one exposure and the chip keeps the shifters found, wrapped into one wavelength.

    Args:
        ctx: Context object with interferometer, target, and observation settings
        β (float): Decay factor for the step size (0.5 <= β < 1).
                   Controls convergence speed: smaller β converges faster.
        verbose (bool): If ``True``, print optimization progress for each iteration.
        plot (bool): If ``True``, plot the optimization process (depth and shifter convergence).
        figsize (tuple): Figure size for plots, default (10, 10).
        save_as (str): Path to save the plot if plot is True.

    Returns:
        dict: Dictionary with optimization history containing:
            - 'depth': array of kernel-null depth values across iterations
            - 'shifters': array of phase shifter values across iterations
    """

    ctx.Δh = ctx.interferometer.camera.e.to(u.hour).value * u.hourangle

    ε = 1e-6 * ctx.interferometer.λ.unit  # Minimum shift step size

    # Shifters that contribute to redirecting light to the bright output
    if not hasattr(ctx.interferometer.chip, "bright_shifters_indices"):
        raise NotImplementedError(
            "The current Chip architecture lacks bright_shifters_indices needed for Trial and Error calibration."
        )
    φb = ctx.interferometer.chip.bright_shifters_indices

    # Shifters that contribute to the symmetry of the dark outputs
    if not hasattr(ctx.interferometer.chip, "kernel_shifters_indices"):
        raise NotImplementedError(
            "The current Chip architecture lacks kernel_shifters_indices needed for Trial and Error calibration."
        )
    φk = ctx.interferometer.chip.kernel_shifters_indices

    # History of the optimization
    depth_history = []
    shifters_history = []

    chip = ctx.interferometer.chip

    def kernel_metric(outs):
        """Mean absolute kernel."""
        return 1 / chip.nb_processed_outputs * np.sum(np.abs(chip.process_outputs(outs)))

    Δφ = ctx.interferometer.λ / 4
    while Δφ > ε:
        if verbose:
            logger.info(f"--- New iteration --- Δφ={Δφ:.2e}")
        for i in φb + φk:
            log = ""

            # Observations with the shifter moved by +Δφ, -Δφ and back to its value
            ctx.interferometer.chip.φ[i] += Δφ
            outs_pos = ctx.observe()

            ctx.interferometer.chip.φ[i] -= 2 * Δφ
            outs_neg = ctx.observe()

            ctx.interferometer.chip.φ[i] += Δφ
            outs_old = ctx.observe()

            b_pos = outs_pos[0]
            b_neg = outs_neg[0]
            b_old = outs_old[0]

            k_pos = kernel_metric(outs_pos)
            k_neg = kernel_metric(outs_neg)
            k_old = kernel_metric(outs_old)

            # Save the history
            depth_history.append(k_old / b_old)
            shifters_history.append(np.copy(ctx.interferometer.chip.φ.value))

            # Maximize the bright metric for group 1 shifters
            if i in φb:
                log += f"Shift {i} Bright: {b_neg:.2e} | {b_old:.2e} | {b_pos:.2e} -> "

                if b_pos > b_old and b_pos > b_neg:
                    log += " + "
                    ctx.interferometer.chip.φ[i] += Δφ
                elif b_neg > b_old and b_neg > b_pos:
                    log += " - "
                    ctx.interferometer.chip.φ[i] -= Δφ
                else:
                    log += " = "

            # Minimize the kernel metric for group 2 shifters
            else:
                log += f"Shift {i} Kernel: {k_neg:.2e} | {k_old:.2e} | {k_pos:.2e} -> "

                if k_pos < k_old and k_pos < k_neg:
                    ctx.interferometer.chip.φ[i] += Δφ
                    log += " + "
                elif k_neg < k_old and k_neg < k_pos:
                    ctx.interferometer.chip.φ[i] -= Δφ
                    log += " - "
                else:
                    log += " = "

            if verbose:
                logger.info(log)
        Δφ *= β

    ctx.interferometer.chip.φ = bound(ctx.interferometer.chip.φ, ctx.interferometer.λ)

    if plot:
        shifters_history = np.array(shifters_history)

        _, axs = plt.subplots(2, 1, figsize=figsize, constrained_layout=True)

        axs[0].plot(depth_history)
        axs[0].set_xlabel("Iterations")
        axs[0].set_ylabel("Kernel-Null depth")
        axs[0].set_yscale("log")
        axs[0].set_title("Performance of the Kernel-Nuller")

        for i in range(shifters_history.shape[1]):
            axs[1].plot(shifters_history[:, i], label=f"Shifter {i + 1}")
        axs[1].set_xlabel("Iterations")
        axs[1].set_ylabel("Phase shift")
        axs[1].set_yscale("linear")
        axs[1].set_title("Convergence of the phase shifters")
        # axs[1].legend(loc='upper right')

        if save_as:
            from ..utils import save_plot

            save_plot(save_as, "genetic_calibration.png")

    return {
        "depth": np.array(depth_history),
        "shifters": np.array(shifters_history),
    }
