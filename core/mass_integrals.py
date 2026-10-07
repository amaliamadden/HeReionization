"""Halo-mass integrals with an exact lower mass threshold.

Mass thresholds such as the quasar-host threshold M_e generally fall between
points of the shared logarithmic mass grid.
Zeroing integrand entries below the threshold and integrating over the full
grid adds a spurious partial interval, and zeroing the *mass coordinates*
themselves adds a whole interval from zero to the threshold.  These helpers
instead insert the threshold as the first quadrature node.
"""

import numpy as np
from scipy.integrate import simpson


def integrate_above_mass(mass, values, threshold):
    """Return the integral of ``values`` over ``mass >= threshold``.

    ``mass`` is a strictly increasing 1-D grid and ``values`` has the mass
    axis first, with any trailing axes (for example wavenumber).  The value at
    the threshold is interpolated linearly in ``ln(mass)`` from the bracketing
    grid points.  The partial interval from the threshold to the next grid
    point uses the trapezoid rule and the remaining grid uses Simpson's rule.
    """
    mass = np.asarray(mass, dtype=float)
    values = np.asarray(values, dtype=float)
    threshold = float(threshold)
    if mass.ndim != 1 or values.shape[0] != mass.size:
        raise ValueError("values must have the mass axis first, matching the mass grid")
    if not np.all(np.diff(mass) > 0):
        raise ValueError("mass grid must be strictly increasing")
    if not np.isfinite(threshold):
        raise ValueError("mass threshold must be finite")

    start = int(np.searchsorted(mass, threshold, side="left"))
    if start >= mass.size:
        return np.zeros(values.shape[1:])
    if start == 0:
        return simpson(values, x=mass, axis=0)

    tail = (
        simpson(values[start:], x=mass[start:], axis=0)
        if mass.size - start >= 2
        else np.zeros(values.shape[1:])
    )
    fraction = np.log(threshold / mass[start - 1]) / np.log(mass[start] / mass[start - 1])
    at_threshold = values[start - 1] + fraction * (values[start] - values[start - 1])
    partial = 0.5 * (mass[start] - threshold) * (at_threshold + values[start])
    return tail + partial
