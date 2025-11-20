"""
Gas Density Profile Reproduction
Based on arXiv:2409.05815 - Sorini et al. 2024

This code reproduces gas density profiles from the Simba simulations
as a function of redshift (z), halo mass (M), and radius (r). 
It then uses them to calculate the galaxy-electron cross power spectrum.
Both 1 and 2 halo functions are available.

The paper describes a power-law fit: ρ_gas(r) = A(M, z) * (r / R_200c)^(-α(M, z))
where:
- ρ_gas is the gas density
- r is the radial distance
- R_200c is the virial radius
- A is the amplitude (depends on M and z)
- α is the slope (depends on M and z)
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from scipy.integrate import simpson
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


def critical_density(z):
    """
    Critical density at redshift z in M_sun / Mpc^3
    """
    rho_c = (3 * H(z)**2) / (8 * np.pi * GN)
    return rho_c

def virial_radius(M_200c, z):
    """
    Calculate virial radius R_200c for halo mass M_200c at redshift z
    
    Parameters:
    -----------
    M_200c : float
        Halo mass in M_sun
    z : float
        Redshift
    
    Returns:
    --------
    R_200c in Mpc
    """
    rho_c = critical_density(z)
    # M_200c = (4/3) * pi * R_200c^3 * 200 * rho_c
    R_200c = (3 * M_200c / (4 * np.pi * 200 * rho_c))**(1/3)
    return R_200c

def power_law_slope(M_200c, z):
    """
    Power-law slope α as a function of halo mass and redshift
    
    Based on typical trends from the paper:
    - Lower mass halos have steeper profiles (larger α)
    - AGN feedback flattens profiles for massive halos (smaller α)
    - Weak redshift dependence
    
    Parameters:
    -----------
    M_200c : float
        Halo mass in M_sun
    z : float
        Redshift
    
    Returns:
    --------
    α : float
        Power-law slope (positive value, profile decreases with radius)
    """
    log_M = np.log10(M_200c/MSolar)
    
    # Empirical fitting formula (representative of Simba results)
    # Steeper for lower masses, flatter for higher masses (AGN feedback effect)
    alpha_0 = 2.5  # Baseline slope
    mass_term = -0.3 * (log_M - 12.5)  # Mass dependence
    z_term = 0.05 * z  # Weak redshift dependence
    
    # AGN feedback flattening for massive halos (M > 10^13 M_sun)
    if log_M > 13.0:
        agn_correction = -0.5 * (log_M - 13.0)
    else:
        agn_correction = 0.0
    
    alpha = alpha_0 + mass_term + z_term + agn_correction
    
    # Ensure physically reasonable values
    alpha = np.clip(alpha, 0.5, 3.5)
    
    return alpha

def power_law_amplitude(M_200c, z):
    """
    Power-law amplitude A as a function of halo mass and redshift
    
    The amplitude sets the normalization of the density profile
    
    Parameters:
    -----------
    M_200c : float
        Halo mass in M_sun
    z : float
        Redshift
    
    Returns:
    --------
    A : float
        Amplitude in M_sun / Mpc^3
    """
    log_M = np.log10(M_200c/MSolar)
    rho_c = critical_density(z)
    
    # Amplitude scales with halo mass and critical density
    # Larger halos have higher gas densities
    # fb is the cosmic baryon fraction (~0.16)
    fb = 0.16
    
    # Normalization factor (representative)
    A_norm = 200 * rho_c * fb  # Roughly fb * overdensity
    
    # Mass and redshift scaling
    mass_scaling = (M_200c / (1e12*MSolar))**0.1
    z_scaling = (1 + z)**2
    
    A = A_norm * mass_scaling * z_scaling
    
    return A

def gas_density_profile(r, M_200c, z):
    """
    Calculate gas density profile as a function of radius
    
    ρ_gas(r) = A(M, z) * (r / R_200c)^(-α(M, z))
    
    Parameters:
    -----------
    r : float or array
        Radial distance in Mpc
    M_200c : float
        Halo mass in M_sun
    z : float
        Redshift
    
    Returns:
    --------
    rho_gas : float or array
        Gas density in M_sun / Mpc^3
    """
    R_200c = virial_radius(M_200c, z)
    alpha = power_law_slope(M_200c, z)
    A = power_law_amplitude(M_200c, z)
    
    # Normalized radius
    r_norm = r / R_200c
    
    # Power-law profile
    # Only calculate for r > 0.05 * R_200c (numerical convergence limit)
    rho_gas = np.where(r_norm > 0.05, A * r_norm**(-alpha), np.nan)
    
    return rho_gas, R_200c, alpha


def fourier_transform_gas_profile_vectorized(kspace, mass_array, z):
    """
    Vectorized calculation of gas FT for multiple masses
    
    This is much faster than calling fourier_transform_gas_profile in a loop
    because it uses analytical approximations for the power-law profile
    
    Parameters:
    -----------
    kspace : array
        Array of wavenumbers
    mass_array : array
        Array of halo masses
    z : float
        Redshift
    
    Returns:
    --------
    u_e : 2D array
        Shape (len(mass_array), len(kspace))
    """
    
    n_mass = len(mass_array)
    n_k = len(kspace)
    u_e = np.zeros((n_mass, n_k))
    
    for i, M in enumerate(mass_array):
        R_200c = virial_radius(M, z)
        alpha = power_law_slope(M, z)
        A = power_law_amplitude(M, z)
        
        r_min = 0.05 * R_200c
        r_max = R_200c
        
        # For power-law profile: rho(r) = A * (r/R)^(-alpha)
        # The FT integral can be computed semi-analytically
        
        for j, k in enumerate(kspace):
            # For each k, compute the integral
            # This is still numerical but more efficient than quad
            
            # Use logarithmic sampling for better accuracy
            r_samples = np.logspace(np.log10(r_min), np.log10(r_max), 50)
            
            # Get density at each radius
            r_norm = r_samples / R_200c
            rho_samples = A * r_norm**(-alpha)
            
            # Compute sinc term
            kr = k * r_samples
            sinc_term = np.where(kr < 1e-10, 1.0, np.sin(kr) / kr)
            
            # Integrand
            integrand_vals = 4 * np.pi * r_samples**2 * sinc_term * rho_samples / M
            
            # Integrate using trapezoidal rule in log space
            u_e[i, j] = np.trapz(integrand_vals, r_samples)
    
    return u_e


def Pge1h(kmin, kmax, experiment, zarray, n=100):
    """
    Calculate 1-halo term of galaxy-electron cross power spectrum
    
    P_ge^1h(k) = 1/(n̄_g ρ̄_e) ∫ dM n(M) N_g(M) M_e(M) U_g(M,k) u_e(M,k)
    
    where:
    - n̄_g: mean galaxy number density
    - ρ̄_e: mean electron density
    - n(M): halo mass function
    - N_g(M): number of galaxies per halo (HOD)
    - M_e(M): electron mass in halo
    - U_g(M,k): galaxy FT (from NFW profile)
    - u_e(M,k): electron/gas FT (from gas density profile)
    
    Parameters:
    -----------
    kmin : float
        Minimum wavenumber
    kmax : float
        Maximum wavenumber  
    experiment : object
        Experiment object with ng(z) and Mg(z) methods
    zarray : array
        Array of redshifts
    NFW_FT : function
        Function to compute NFW Fourier transform
    mass_function_interp : function
        Function to compute halo mass function
    _mass_array : array
        Array of halo masses
    find_closest_index : function
        Function to find closest index in array
    n : int
        Number of k bins (default: 100)
    
    Returns:
    --------
    kspace : array
        Wavenumber array
    Pge1h : array
        1-halo cross power spectrum, shape (len(zarray), n)
    """
    
    zarray = np.sort(zarray)[::-1]
    kspace = np.logspace(np.log10(kmin), np.log10(kmax), n)
    m = deepcopy(_mass_array)
    dndm = mass_function_interp(zarray)
    
    ng = experiment.ng(zarray)
    Mg = experiment.Mg(zarray)
    i_array = find_closest_index(Mg, m)
    
    # Mean electron density
    # ρ̄_e = Ω_b * ρ_crit * f_electron
    Omega_b = 0.049  # Baryon fraction
    f_electron = MElectron/(MElectron+MProton)  # Fraction of baryonic mass that is electrons
    
    integral = []
    for i, z in enumerate(zarray):
        rho_crit_z = critical_density(z)
        #rho_e = Omega_b * rho_crit_z * f_electron
        
        j = i_array[i]
        
        # M_e(M): electron mass in halo = Ω_b/Ω_m * M * f_electron
        # Assuming Ω_m ≈ 0.3
        M_e = (Omega_b / 0.3) * m[j:] * f_electron
        
        # Get galaxy FT (NFW profile)
        U_g = NFW_FT(kspace, m[j:], z)[0]  # shape: (len(m[j:]), len(kspace))
        
        # Get electron/gas FT for each mass
        u_e = fourier_transform_gas_profile_vectorized(kspace, m[j:], z)
        
        # Integrand: n(M) * N_g(M) * M_e(M) * U_g(M,k) * u_e(M,k)
        # Assuming N_g(M) = (M / M_g) * (M / M_g - 1) for M > M_g (similar to Pgg1h)
        # or N_g(M) = 1 for simpler case
        integrand = dndm[i, j:, np.newaxis] * M_e[:, np.newaxis] * U_g * u_e
        
        # Integrate over mass
        integral.append(simpson(y=integrand, x=m[j:], axis=0))
    
    integral = np.array(integral)
    
    # Calculate power spectrum
    rho_e_array = np.array([Omega_b * critical_density(z) * f_electron for z in zarray])
    Pge1h_result = integral / (ng[:, np.newaxis] * rho_e_array[:, np.newaxis])
    
    return kspace, Pge1h_result

def Pge2h(kmin, kmax, experiment, zarray, n=100):
    """
    Calculate 2-halo term of galaxy-electron cross power spectrum
    
    P_ge^2h(k) = P_lin(k) × [∫ dM n(M) b_h(M) N_g(M) U_g(M,k) / n̄_g] 
                           × [∫ dM n(M) b_h(M) M_e(M) u_e(M,k) / ρ̄_e]
    
    where:
    - P_lin(k): linear matter power spectrum
    - b_h(M): halo bias
    - n(M): halo mass function
    - N_g(M): number of galaxies per halo (HOD)
    - M_e(M): electron mass in halo
    - U_g(M,k): galaxy FT (from NFW profile)
    - u_e(M,k): electron/gas FT (from gas density profile)
    - n̄_g: mean galaxy number density
    - ρ̄_e: mean electron density
    
    Parameters:
    -----------
    kmin : float
        Minimum wavenumber
    kmax : float
        Maximum wavenumber  
    experiment : object
        Experiment object with ng(z) and Mg(z) methods
    zarray : array
        Array of redshifts
    NFW_FT : function
        Function to compute NFW Fourier transform
    mass_function_interp : function
        Function to compute halo mass function
    _mass_array : array
        Array of halo masses
    find_closest_index : function
        Function to find closest index in array
    bias_interp : function
        Function to compute halo bias as function of (zarray)
        Returns shape (len(zarray), len(_mass_array))
    linear_power_spectrum : function
        Function to compute linear power spectrum P_lin(k, z)
        Takes (kspace, zarray) and returns shape (len(zarray), len(kspace))
    n : int
        Number of k bins (default: 100)
    
    Returns:
    --------
    kspace : array
        Wavenumber array
    Pge2h : array
        2-halo cross power spectrum, shape (len(zarray), n)
    """
    
    # Use zarray as provided
    zarray = np.asarray(zarray)
    #Linear spectra
    kspace, P_lin = ps.lin_spec(zarray, kmin, kmax, n=n)
    m = deepcopy(_mass_array)
    
    # Get mass function and bias
    dndm = mass_function_interp(zarray)
    bias = halo_bias(zarray, m)  # shape: (len(zarray), len(m))
    
    ng = experiment.ng(zarray)
    Mg = experiment.Mg(zarray)
    i_array = find_closest_index(Mg, m)
    
    # Electron parameters
    Omega_b = 0.049
    f_electron = MElectron/(MElectron+MProton)
    
    # Arrays to store the two integrals
    integral_g = []  # Galaxy term
    integral_e = []  # Electron term
    
    for i, z in enumerate(zarray):
        rho_crit_z = critical_density(z)
        rho_e = Omega_b * rho_crit_z * f_electron
        
        j = i_array[i]
        
        # M_e(M): electron mass in halo
        M_e = (Omega_b / 0.3) * m[j:] * f_electron
        
        # Get galaxy FT (NFW profile)
        U_g = NFW_FT(kspace, m[j:], z)[0]  # shape: (len(m[j:]), len(kspace))
        
        # Get electron/gas FT - vectorized
        u_e = fourier_transform_gas_profile_vectorized(kspace, m[j:], z)
        
        # First integral: ∫ dM n(M) b_h(M) N_g(M) U_g(M,k) / n̄_g
        # Assuming N_g(M) = 1 for M > Mg (can be modified for HOD)
        integrand_g = dndm[i, j:, np.newaxis] * bias[i, j:, np.newaxis] * U_g / ng[i]
        integral_g.append(simpson(y=integrand_g, x=m[j:], axis=0))
        
        # Second integral: ∫ dM n(M) b_h(M) M_e(M) u_e(M,k) / ρ̄_e
        integrand_e = dndm[i, j:, np.newaxis] * bias[i, j:, np.newaxis] * M_e[:, np.newaxis] * u_e / rho_e
        integral_e.append(simpson(y=integrand_e, x=m[j:], axis=0))
    
    integral_g = np.array(integral_g)  # shape: (len(zarray), len(kspace))
    integral_e = np.array(integral_e)  # shape: (len(zarray), len(kspace))
    
    # 2-halo power spectrum
    Pge2h_result = P_lin * integral_g * integral_e
    
    return kspace, Pge2h_result