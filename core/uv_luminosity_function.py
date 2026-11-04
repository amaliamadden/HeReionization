"""High-redshift UV abundances from Wilson & White (2019), Table 3.

https://arxiv.org/abs/1904.13378, equations (2.5)--(2.7).
Distances and comoving number densities use the units in core.my_units.
The luminosity function describes a UV population, not Rubin completeness.
Selection must be stated separately. No extrapolation outside Table 3.
"""

import numpy as np
from scipy.integrate import quad

from core.cosmology import H0_KM_S_MPC, LITTLE_H, OMEGA_M, OMEGA_LAMBDA
from core.my_units import Mpc

LF_Z = np.array([2.0, 3.0, 3.8, 4.9, 5.9])
LF_MSTAR = np.array([-20.60, -20.86, -20.63, -20.96, -20.91])
LF_PHISTAR_MILLI_H3 = np.array([9.70, 5.04, 9.25, 3.22, 1.64])
LF_ALPHA = np.array([-1.60, -1.78, -1.57, -1.60, -1.87])


def parameters(z):
    """Interpolate M*, alpha linearly and phi* logarithmically in redshift.

    Interpolation is our modeling choice, not a prescription in the paper.
    Table 3's (10 h^-1 Mpc)^-3 equals 10^-3 h^3 Mpc^-3.
    """
    z = np.asarray(z, dtype=float)
    if np.any(~np.isfinite(z)) or np.any((z < LF_Z[0]) | (z > LF_Z[-1])):
        raise ValueError("UV luminosity function requires 2 <= z <= 5.9")
    return (np.interp(z, LF_Z, LF_MSTAR),
            np.exp(np.interp(z, LF_Z, np.log(LF_PHISTAR_MILLI_H3)))
            * 1e-3 * LITTLE_H**3 / Mpc**3,
            np.interp(z, LF_Z, LF_ALPHA))


def luminosity_distance(z):
    """Flat project cosmology, consistent with core.preamble.chi."""
    z = np.asarray(z, dtype=float)
    parameters(z)  # enforce the model's domain for all public entry points
    def distance(zi):
        integral = quad(lambda x: 1/np.sqrt(OMEGA_M*(1+x)**3 + OMEGA_LAMBDA),
                        0, zi, epsabs=1e-11, epsrel=1e-11)[0]
        return (1+zi)*299792.458/H0_KM_S_MPC*integral*Mpc
    return np.array([distance(zi) for zi in z.ravel()]).reshape(z.shape)


def absolute_magnitude_limit(z, magnitude_limit):
    """Flat-F_nu UV correction; residual detection-band color term is zero."""
    z, magnitude_limit = np.broadcast_arrays(np.asarray(z, dtype=float),
                                             np.asarray(magnitude_limit, dtype=float))
    if np.any(~np.isfinite(magnitude_limit)):
        raise ValueError("magnitude limit must be finite")
    return magnitude_limit - 5*np.log10(luminosity_distance(z)/Mpc) - 25 + 2.5*np.log10(1+z)


def luminosity_function(magnitude, z):
    """Phi(M,z) per magnitude per comoving volume in project units."""
    mstar, phistar, alpha = parameters(z)
    magnitude = np.asarray(magnitude, dtype=float)
    if np.any(~np.isfinite(magnitude)):
        raise ValueError("absolute magnitude must be finite")
    ratio = 10**(-0.4*(magnitude-mstar))
    return 0.4*np.log(10)*phistar*ratio**(alpha+1)*np.exp(-ratio)


def number_density(z, magnitude_limit, *, completeness):
    """Integrate Phi(M,z) S(M,z) to a stated apparent UV magnitude limit.

    ``completeness`` is explicitly required: a scalar in [0,1], or a callable
    S(M,z) returning a probability. S=1 is an ideal complete UV population.
    It is not a calibrated Rubin catalog or a photo-z uncertainty model.
    """
    z, magnitude_limit = np.broadcast_arrays(np.asarray(z, dtype=float),
                                             np.asarray(magnitude_limit, dtype=float))
    mstar, phistar, alpha = parameters(z)
    mlim = absolute_magnitude_limit(z, magnitude_limit)
    if not callable(completeness):
        completeness = float(completeness)
        if not np.isfinite(completeness) or not 0 <= completeness <= 1:
            raise ValueError("completeness must be between zero and one")
    result = np.empty(z.size)
    for i, (zi, mi, pi, ai, limit) in enumerate(zip(
            z.ravel(), mstar.ravel(), phistar.ravel(), alpha.ravel(), mlim.ravel())):
        # Integrate in ln(L/L*) rather than using scipy's incomplete gamma,
        # which is undefined for our negative shape alpha+1.
        lower = -0.4*np.log(10)*(limit-mi)
        def integrand(log_ratio):
            probability = (completeness(mi-2.5/np.log(10)*log_ratio, zi)
                           if callable(completeness) else completeness)
            if not np.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError("completeness must be between zero and one")
            return np.exp((ai+1)*log_ratio-np.exp(log_ratio))*probability
        # Beyond L/L*=exp(7), the Schechter tail is numerically zero.
        result[i] = pi*quad(integrand, lower, max(7., lower),
                            epsabs=1e-11, epsrel=1e-9)[0]
    return result.reshape(z.shape)


def empirical_bias(z, magnitude_limit):
    """Eq. (2.7), for comparison only; its BX/z~2 extrapolation is unvalidated."""
    z = np.asarray(z, dtype=float)
    parameters(z)
    m = np.asarray(magnitude_limit, dtype=float)
    if np.any(~np.isfinite(m)):
        raise ValueError("magnitude limit must be finite")
    return (-0.98*(m-25)+0.11)*(1+z) + (0.12*(m-25)+0.17)*(1+z)**2
