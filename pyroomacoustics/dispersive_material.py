"""Klein-Gordon dispersive wall material for pyroomacoustics.

Provides a physics-based wall material whose frequency-dependent absorption
follows the Klein-Gordon dispersion relation:

    omega^2 = c^2 * k^2 + chi^2

Below the cutoff angular frequency chi, waves are evanescent and fully
absorbed by the wall.  Above cutoff, the wall transmits a fraction of
energy that depends on the impedance mismatch from dispersion.

This gives a physically motivated high-pass absorption profile controlled
by a single parameter ``chi`` (the cutoff frequency in rad/s), rather than
requiring tabulated octave-band coefficients.
"""

import numpy as np

from .parameters import Material


class DispersiveMaterial(Material):
    r"""Wall material with Klein-Gordon dispersive absorption.

    The absorption coefficient at each frequency is computed from the
    transmission of a plane wave through a dispersive slab of thickness
    ``d`` and cutoff frequency ``chi``:

    .. math::

        k(\omega) = \sqrt{\omega^2 - \chi^2} \;/\; c

    For :math:`\omega \geq \chi` (propagating regime), intensity
    transmission through the slab is:

    .. math::

        T(\omega) = \exp\!\bigl(-2\,\alpha\,d\bigr)
        \quad \text{with} \quad
        \alpha = \frac{\chi^2}{2\,c\,\sqrt{\omega^2 - \chi^2}}

    (first-order impedance-mismatch loss).  Energy absorption is
    :math:`a = 1 - T`.

    For :math:`\omega < \chi` (evanescent regime), the wave decays
    exponentially and :math:`a = 1` (total absorption).

    Parameters
    ----------
    chi : float
        Cutoff angular frequency in rad/s.  Typical room-acoustics
        values: 100-5000 rad/s (roughly 16-800 Hz).
    thickness : float
        Slab thickness in metres (default 0.1 m).
    c : float
        Speed of sound in m/s (default 343.0).
    center_freqs : list of float, optional
        Octave-band centre frequencies in Hz.  Defaults to the standard
        architectural set [125, 250, 500, 1000, 2000, 4000, 8000].
    scattering : float, str, or dict, optional
        Scattering specification, forwarded to
        :class:`~pyroomacoustics.parameters.Material`.

    Examples
    --------
    >>> import pyroomacoustics as pra
    >>> from pyroomacoustics.dispersive_material import DispersiveMaterial
    >>> m = DispersiveMaterial(chi=2000.0, thickness=0.1)
    >>> room = pra.ShoeBox([5, 4, 3], materials=m, max_order=3, fs=16000)
    """

    def __init__(
        self,
        chi,
        thickness=0.1,
        c=343.0,
        center_freqs=None,
        scattering=None,
    ):
        if center_freqs is None:
            center_freqs = [125, 250, 500, 1000, 2000, 4000, 8000]

        coeffs = []
        for f in center_freqs:
            omega = 2.0 * np.pi * f
            if omega <= chi:
                # Evanescent: total absorption
                coeffs.append(1.0)
            else:
                # Propagating: impedance-mismatch absorption
                k_disp = np.sqrt(omega ** 2 - chi ** 2) / c
                # Loss rate from impedance mismatch (chi^2 / 2*c*k_disp)
                alpha = chi ** 2 / (2.0 * c * k_disp * omega)
                transmission_intensity = np.exp(-2.0 * alpha * thickness)
                # Clip to [0, 1]
                a = 1.0 - float(np.clip(transmission_intensity, 0.0, 1.0))
                coeffs.append(a)

        absorption = {
            "description": (
                f"Klein-Gordon dispersive wall (chi={chi:.1f} rad/s, "
                f"d={thickness:.3f} m)"
            ),
            "coeffs": coeffs,
            "center_freqs": list(center_freqs),
        }

        super().__init__(energy_absorption=absorption, scattering=scattering)

        # Store parameters for introspection
        self.chi = chi
        self.thickness = thickness
        self.c_sound = c
