"""
Gas Density Profile Reproduction
Based on arXiv:2409.05815 - Sorini et al. 2024

This code reproduces gas density profiles from the Simba simulations
as a function of redshift (z), halo mass (M), and radius (r).

"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
import os

from core.preamble import *
from core.my_units import *
from scipy.interpolate import RegularGridInterpolator
from core.camb_wrapper import *
from core. hmf_wrapper import *
from core.hmf_wrapper import _mass_array, _dndlog10m_arrays
from core.surveyclass import *
from core.kszfunctions import *
from copy import deepcopy

_mass_array = deepcopy(_mass_array)
_dndlog10m_arrays = deepcopy(_dndlog10m_arrays)

def get_output_dir():
    """
    Determine output directory - use /mnt/user-data/outputs if it exists,
    otherwise use current directory
    """
    if os.path.exists('/mnt/user-data/outputs'):
        return '/mnt/user-data/outputs'
    else:
        # Create outputs directory in current location
        output_dir = './outputs'
        os.makedirs(output_dir, exist_ok=True)
        return output_dir


def critical_density(z):
    """
    Critical density at redshift z in M_sun / Mpc^3
    """
    rho_c = (3 * H(z)**2) / (8 * np.pi * GN)
    return rho_c

def r200c(M200c, z):
    """
    Virial radius R_200c(M,z) in Mpc, defined by:

        M200c = (4π/3) * 200 * ρ_c(z) * R_200c^3
    """
    rho_c = critical_density(z)
    R = (3.0 * M200c / (4.0 * np.pi * 200.0 * rho_c)) ** (1.0 / 3.0)
    R_com = R * (1.0 + z)  # convert to comoving Mpc
    return R_com


# ---------------------------------------------------------------------
# Simba-50 polynomial fits for η0(M), β(M)  (Table 2 of Sorini+24)
#   η0(M) = sum_i η0_i [log10(M / Mref)]^i
#   β(M)  = sum_i β_i  [log10(M / Mref)]^i
#
# Mref = 10^12.5 Msun
# Only Simba-50 column is encoded here.
# ---------------------------------------------------------------------

MREF = 10.0**(12.5)*MSolar  # Msun

# Coefficients for Simba-50 (η0_i, β_i) from Table 2
# Index i is the polynomial order.
ETA0_COEFFS = np.array([
    1.759,   # η0,0
    -1.859,  # η0,1
    -0.66,   # η0,2
    2.10,    # η0,3
    0.59,    # η0,4
    -1.49,   # η0,5
    -0.073,  # η0,6
    0.412    # η0,7
])             # higher orders assumed 0

BETA_COEFFS = np.array([
    0.045,      # β0
    0.619,      # β1
    0.71,       # β2
    -0.282,     # β3
    -0.69,      # β4
    -0.059,     # β5
    0.127,      # β6
    -0.495      # β7
])              # higher orders assumed 0


def poly_eval(coeffs, x):
    """
    Evaluate Σ_i coeffs[i] * x^i (simple polynomial in x).
    """
    powers = np.ones_like(x, dtype=float)
    result = np.zeros_like(x, dtype=float)
    for c in coeffs:
        result += c * powers
        powers *= x
    return result

def eta0_simba50(M200c):
    """
    Present-day slope η0(M) for Simba-50.
    M200c in Msun.
    """
    x = np.log10(M200c / MREF)
    return poly_eval(ETA0_COEFFS, x)

def beta_simba50(M200c):
    """
    Redshift-evolution exponent β(M) for Simba-50.
    M200c in Msun.
    """
    x = np.log10(M200c / MREF)
    return poly_eval(BETA_COEFFS, x)

def eta_simba50(M200c, z):
    eta0 = eta0_simba50(M200c)
    beta = beta_simba50(M200c)
    return eta0 * (1+z)**beta

# Polynomials for the normalisation log A0(M) and α(M) (Table 3, Simba-50)
LOGA0_COEFFS = np.array([
    0.006,      # logA0,0
    1.67,       # logA0,1
    -3.19,      # logA0,2
    1.87,       # logA0,3
    -0.322      # logA0,4   (higher orders are 0)
])

ALPHA_COEFFS = np.array([
    -0.025,     # α0
    -1.05,      # α1
    3.56,       # α2
    -2.29,      # α3
    0.401       # α4  (α5 = 0)
])


def logA0_simba50(M200c):
    x = np.log10(M200c / MREF)
    return poly_eval(LOGA0_COEFFS, x)


def alpha_simba50(M200c):
    """
    Power-law index α(M) controlling redshift evolution of the normalisation:

        log A(M,z) = log A0(M) + α(M) * log10(1 + z)
    """
    x = np.log10(M200c / MREF)
    return poly_eval(ALPHA_COEFFS, x)


def gas_density_profile(r, M200c, z):
    """
    Physical gas density profile ρ_gas(r | M,z) in Msun/Mpc^3
    using the Sorini+24 fit (Simba-50).

    Parameters
    ----------
    r : float or array
        Radius in Mpc.
    M200c : float
        Halo mass in Msun.
    z : float
        Redshift.

    Returns
    -------
    rho : float or array
        Gas density ρ_gas(r).
    """
    r = np.atleast_1d(r).astype(float)
    R = r200c(M200c, z)
    eta = eta_simba50(M200c, z)

    # Normalisation at R200c:
    logA0 = logA0_simba50(M200c)
    alpha = alpha_simba50(M200c)
    logA = logA0 + alpha * np.log10(1.0 + z)  # eq. (5)
    rho_R = critical_density(z) * 10.0**logA

    rho = rho_R * (r / R) ** (-eta)
    if np.isscalar(r):
        return float(rho[0])
    return rho


def fourier_transform_gas_profile(k, M_200c, z, r_max_factor=1.0, n_r=500):
    """
    Calculate the Fourier transform of the gas density profile (vectorized)

    u(k|m,z) = ∫₀^R_vir dr 4πr² [sin(kr)/(kr)] [ρ(r|m,z)/m]

    Parameters:
    -----------
    k : float or array, shape (n_k,)
        Wavenumber in inverse length units
    M_200c : float or array, shape (n_m,)
        Halo mass(es)
    z : float
        Redshift
    r_max_factor : float, optional
        Maximum radius as fraction of R_200c (default: 1.0)
    n_r : int, optional
        Number of radial points for integration (default: 500)

    Returns:
    --------
    u_k : array, shape (n_m, n_k)
        Fourier transform u(k, M) (dimensionless, normalized by mass)
    """
    from scipy.integrate import simpson

    # Ensure arrays
    k = np.atleast_1d(k)
    M_200c = np.atleast_1d(M_200c)

    n_k = len(k)
    n_m = len(M_200c)

    # Get R_200c for each mass: shape (n_m,)
    R_200c = r200c(M_200c, z)

    # Set integration limits for each mass
    r_min = 0.05 * R_200c  # shape (n_m,)
    r_max = r_max_factor * R_200c  # shape (n_m,)

    # Create radial grid for each mass: shape (n_m, n_r)
    t = np.linspace(0, 1, n_r)  # shape (n_r,)
    r = r_min[:, np.newaxis] + (r_max - r_min)[:, np.newaxis] * t  # shape (n_m, n_r)

    # Get gas density at all radii for all masses: shape (n_m, n_r)
    rho = gas_density_profile(r, M_200c[:, np.newaxis], z)

    # Compute integrated mass for normalization: shape (n_m,)
    mass_integrand = 4 * np.pi * r**2 * rho  # shape (n_m, n_r)
    integrated_mass = simpson(mass_integrand, x=r, axis=1)  # shape (n_m,)

    # Broadcast for vectorized computation
    # r: (n_m, n_r) -> (n_m, 1, n_r)
    # k: (n_k,) -> (1, n_k, 1)
    r_3d = r[:, np.newaxis, :]
    k_3d = k[np.newaxis, :, np.newaxis]
    rho_3d = rho[:, np.newaxis, :]

    # Compute kr product: shape (n_m, n_k, n_r)
    kr = k_3d * r_3d

    # Compute sinc term with safe handling of kr -> 0
    sinc_term = np.where(kr < 1e-10, 1.0, np.sin(kr) / kr)

    # Full integrand: shape (n_m, n_k, n_r)
    integrand = 4 * np.pi * r_3d**2 * sinc_term * rho_3d / integrated_mass[:, np.newaxis, np.newaxis]

    # Integrate over r (axis=2): shape (n_m, n_k)
    u_k = simpson(integrand, x=r_3d, axis=2)

    # Squeeze output if inputs were scalar
    if n_m == 1 and n_k == 1:
        return u_k[0, 0]
    elif n_m == 1:
        return u_k[0, :]
    elif n_k == 1:
        return u_k[:, 0]
    return u_k

def baryon_mass_in_halo(M_200c, z):
    """
    Compute M_e(M_200c, z) by integrating the gas density profile:
        M_e = ∫ 4π r^2 ρ_gas(r, M_200c, z) dr
    from 0.05 * R_200c to R_200c.
    """
    # Standard R_200c definition
    R_200c = r200c(M_200c,z)

    def integrand(r):
        # This is your new ρ_e(r, M, z) ≡ gas_density_profile(r, M, z)
        rho_gas = gas_density_profile(r, M_200c, z)
        return 4.0 * np.pi * r**2 * rho_gas

    r_min = 0.05 * R_200c
    integrated_mass, error = quad(integrand, r_min, R_200c)
    return integrated_mass


def Pge1h(kmin, kmax, experiment, zarray, n=100):
    """
    Calculate 1-halo term of galaxy-electron cross power spectrum
    
    P_ge^1h(k) = 1/(n̄_g ρ̄_e) ∫ dM n(M) N_g(M) M_e(M) U_g(M,k) u_e(M,k)

    Now:
    - ρ_e(r, M, z) = gas_density_profile(r, M, z)
    - M_e(M, z) = ∫_{0.05 R_200c}^{R_200c} 4π r^2 ρ_e(r, M, z) dr
    """
    zarray = np.sort(zarray)[::-1]
    kspace = np.logspace(np.log10(kmin), np.log10(kmax), n)
    m = deepcopy(_mass_array)                       # halo masses
    dndm = mass_function_interp(zarray)            # shape: (len(zarray), len(m))
    
    ng = experiment.ng(zarray)                     # mean galaxy number density at each z
    Mg = experiment.Mg(zarray)                     # some characteristic mass from HOD
    i_array = find_closest_index(Mg, m)

    integral = []
    for i, z in enumerate(zarray):
        # If you want the local gas density instead, you can call gas_density_profile(r, m, z)
        # but in the denominator we keep the cosmic mean ρ̄_b as before:
        # ρ̄_b(z) = Ω_b * ρ_crit(z)

        j = i_array[i]

        # Enforce M >= 1e11 Msun (or Msun/h, depending on _mass_array)
        j_min = np.searchsorted(m, 10**11 * MSolar)
        j_eff = max(j, j_min)

        # Slice halo masses above both Mg(z) and 1e11 Msun
        m_slice = m[j_eff:]

        M_b = np.array([
            baryon_mass_in_halo(M_200c=M_halo, z=z) for M_halo in m_slice
        ])  # shape: (len(m_slice),)

        # Galaxy FT (NFW profile), shape: (len(m_slice), len(kspace))
        U_g = NFW_FT(kspace, m_slice, z)[0]

        # Electron/gas FT for each mass, same shape
        u_e = fourier_transform_gas_profile(kspace, m_slice, z)

        # Integrand: n(M) * N_g(M) * M_e(M,z) * U_g(M,k) * u_e(M,k)
        Mg_z = Mg[i]                     # characteristic mass at this z
        N_g_M = m_slice / Mg_z          # N_g(M,z) = M / M_g(z)

        integrand_Mk = (
            dndm[i, j:, np.newaxis]          # n(M)
            * N_g_M[:, np.newaxis]           # N_g(M)
            * M_b[:, np.newaxis]             # M_e(M, z)
            * U_g                            # U_g(M, k)
            * u_e                            # u_e(M, k)
        )

        # Integrate over mass
        integral.append(simpson(y=integrand_Mk, x=m_slice, axis=0))

    integral = np.array(integral)  # shape: (len(zarray), len(kspace))

    # Mean baryon density in denominator (cosmic mean)
    rho_b = OmegaB * RhoCrit

    Pge1h_result = integral / (ng[:, np.newaxis] * rho_b)

    return kspace, Pge1h_result



def Pge2h(kmin, kmax, experiment, zarray, n=100):
    """
    Calculate 2-halo term of galaxy-electron cross power spectrum
    
    P_ge^2h(k) = P_lin(k) × [∫ dM n(M) b_h(M) N_g(M) U_g(M,k) / n̄_g] 
                           × [∫ dM n(M) b_h(M) M_e(M,z) u_e(M,k) / ρ̄_e(z)]
    
    Now:
    - ρ_e(r, M, z) = gas_density_profile(r, M, z)
    - M_e(M, z) = ∫_{0.05 R_200c}^{R_200c} 4π r^2 ρ_e(r, M, z) dr
    """
    from copy import deepcopy
    from scipy.integrate import simpson
    
    # Use zarray as provided
    zarray = np.asarray(zarray)
    
    # Linear spectra
    kspace, P_lin = ps.lin_spec(zarray, kmin, kmax, n=n)
    m = deepcopy(_mass_array)
    
    # Get mass function and bias
    dndm = mass_function_interp(zarray)   # shape: (len(zarray), len(m))
    bias = halo_bias(zarray, m)           # shape: (len(zarray), len(m))
    
    ng = experiment.ng(zarray)
    Mg = experiment.Mg(zarray)
    i_array = find_closest_index(Mg, m)
    
    
    # Arrays to store the two integrals
    integral_g = []  # Galaxy term
    integral_e = []  # Electron term
    
    for i, z in enumerate(zarray):
        
        # Mean baryon density at this redshift (cosmic mean)
        rho_b = OmegaB * RhoCrit
        
        j = i_array[i]

        # Enforce M >= 1e11 Msun (or Msun/h, depending on _mass_array)
        j_min = np.searchsorted(m, 10**11 * MSolar)
        j_eff = max(j, j_min)

        # Slice halo masses above both Mg(z) and 1e11 Msun
        m_slice = m[j_eff:]
        
        # M_b(M, z): baryon mass in halo via gas density integral
        M_b = np.array([
            baryon_mass_in_halo(M_200c=M_halo, z=z) for M_halo in m_slice
        ])  # shape: (len(m_slice),)
        
        # Get galaxy FT (NFW profile)
        U_g = NFW_FT(kspace, m_slice, z)[0]  # shape: (len(m_slice), len(kspace))
        
        # Get electron/gas FT - vectorized
        u_e = fourier_transform_gas_profile(kspace, m_slice, z)  # same shape
        
        # First integral: ∫ dM n(M) b_h(M) N_g(M) U_g(M,k) / n̄_g
        # Here N_g(M) = 1 (can be replaced by your HOD).
        Mg_z = Mg[i]                     # characteristic mass at this z
        N_g_M = m_slice / Mg_z          # N_g(M,z) = M / M_g(z)
        
        integrand_g = (
            dndm[i, j:, np.newaxis] *
            bias[i, j:, np.newaxis] *
            N_g_M[:, np.newaxis] *
            U_g / ng[i]
        )
        integral_g.append(simpson(y=integrand_g, x=m_slice, axis=0))
        
        # Second integral: ∫ dM n(M) b_h(M) M_e(M,z) u_e(M,k) / ρ̄_e(z)
        integrand_e = (
            dndm[i, j:, np.newaxis] *
            bias[i, j:, np.newaxis] *
            M_b[:, np.newaxis] *
            u_e / rho_b
        )
        integral_e.append(simpson(y=integrand_e, x=m_slice, axis=0))
    
    integral_g = np.array(integral_g)  # shape: (len(zarray), len(kspace))
    integral_e = np.array(integral_e)  # shape: (len(zarray), len(kspace))
    
    # 2-halo power spectrum
    Pge2h_result = P_lin * integral_g * integral_e
    
    return kspace, Pge2h_result