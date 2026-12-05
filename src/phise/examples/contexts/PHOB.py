"""PHOBos bench scenario: the photonic chip characterised in the laboratory."""

import astropy.units as u
import numpy as np


def get(seed: int = 0):
    """Context of the PHOBos bench: a laser injected into the four inputs of the N4x4-T8 chip.

    The inputs are four holes of 650 µm, 1.3 mm apart on a line, seen as telescopes; the laser is on axis and has
    no companion. The camera is the C-RED 3 in high-gain mode at 600 frames per second. ``seed`` draws the
    manufacturing errors ``σ`` of the shifters, uniform over one wavelength; the noise of the observations is not
    seeded (set ``ctx.seed`` for reproducible observations).
    """

    import phise

    λ = 1.55 * u.um  # Central wavelength

    ctx = phise.Context(
        h=0 * u.hourangle,  # Central hour angle
        Δh=24 * u.hourangle,  # Hour angle range
        Γ=0 * u.nm,  # Input cophasing error (RMS)
        name="Photonics Bench Context",  # Context name
        monochromatic=True,
        interferometer=phise.Interferometer(
            l=-90 * u.deg,  # Latitude
            λ=λ,  # Central wavelength
            Δλ=0.1 * u.um,  # Bandwidth
            fov=10 * u.mas,  # Field of view
            η=0.02,  # Optical efficiency
            telescopes=[
                # 4 horizontal holes of 650 μm diameter each and separated by 1.3 mm center-to-center, representing the 4 inputs of the PHOB testbed
                phise.Telescope(
                    a=np.pi * (650 * u.um / 2) ** 2,
                    r=r,
                    name=f"Input {i + 1}",
                )
                for i, r in enumerate(1.3 * u.mm / 2 * np.array([(-3, 0), (-1, 0), (1, 0), (3, 0)]))
            ],
            name="PHOB",  # Interferometer name
            chip=phise.N4x4_T8(
                φ=np.zeros(4) * λ,  # Injected phase shifts
                σ=np.random.default_rng(seed).random(4) * λ,  # Manufacturing OPD errors, reproducible
                λ0=λ,
                name="N4x4-T8",  # Kernel nuller name
            ),
            camera=phise.Camera(
                e=1 / 600 * u.s,  # Exposure time
                resolution=11,
                qe=0.73,  # Quantum efficiency
                ron=37,  # Read-out noise
                dc=755_000,  # Dark current (in e-/px/s)
                gain=2,  # Gain (e-/ADU)                  | High gain mode on Cred3
                fwc=33_000,  # Full well capacity         | @600 fps
                name="Cred3",  # Camera name
            ),
        ),
        target=phise.Target(
            f=1e-05 * u.W / u.m**2 / u.nm,  # Laser flux (roughly estimated)
            δ=-90 * u.deg,  # Target declination
            name="Tunable Laser",  # Target name
            companions=[],
        ),
    )

    return ctx
