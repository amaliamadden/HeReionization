import sys
import os

#parent directory
sys.path.insert(0, os.path.abspath('..'))

from core.preamble import *
from core.my_units import *
from scipy.interpolate import RegularGridInterpolator
from core.camb_wrapper import *
from core. hmf_wrapper import *
from core.hmf_wrapper import _mass_array
from scipy.special import erfc
from core.redshift_ordering import (
    redshift_axis_signature,
    redshift_axis_signatures,
)

_mass_array = deepcopy(_mass_array)

_BETA_G_CACHE = {}
_PGG1H_CACHE = {}
_PGG2H_CACHE = {}
_PGV2H_CACHE = {}


def _check_project_redshift_axes(zarray, **named_values):
    return redshift_axis_signatures(
        zarray,
        convention="earliest_first",
        **named_values,
    )


def _array_cache_key(values):
    arr = np.ascontiguousarray(np.atleast_1d(np.asarray(values, dtype=float)))
    return (arr.shape, arr.dtype.str, arr.tobytes())


def _survey_cache_key(experiment):
    key = [type(experiment).__name__, float(getattr(experiment, "fsky", np.nan))]
    # Forecast support changes which redshift rows a cached spectrum fills.
    key.append(("forecast_range", float(getattr(experiment, "forecast_z_min", np.nan)),
                float(getattr(experiment, "forecast_z_max", np.nan))))
    for attr in ("zarray", "ngarray", "bgarray", "mginterplist"):
        if hasattr(experiment, attr):
            arr = np.ascontiguousarray(np.atleast_1d(np.asarray(getattr(experiment, attr), dtype=float)))
            key.append((attr, arr.shape, arr.dtype.str, arr.tobytes()))
    return tuple(key)
    
#### NFW PROFILE ####

def _spherical_sinc(x):
    """Return sin(x) / x, including its continuous value at x = 0."""
    return np.sinc(np.asarray(x) / np.pi)

def virial_overdensity_crit(z):
    """Bryan & Norman (1998) virial overdensity relative to the critical density.

    The hmf ``SMT`` mass function uses this ``SOVirial`` definition, so the
    halo masses throughout the halo model are virial masses.  The default
    NFW concentration parameters below are the Duffy et al. (2008) values for
    that same virial definition.
    """
    z = np.asarray(z, dtype=float)
    omega_m_z = OmegaM * (1 + z)**3 / (OmegaM * (1 + z)**3 + OmegaLambda)
    x = omega_m_z - 1
    return 18 * np.pi**2 + 82 * x - 39 * x**2


#position space NFW density profile
def NFW_rho_r(r, m, z, A=7.85, alpha = -0.081, beta = -0.71, Delta_c=None):
    """Navarro–Frenk–White (NFW) density profile in real/position space.


    Parameters
    ----------
    r : array_like
    Physical radius
    m : float or array_like
    Halo mass
    z : float
    Redshift at which to evaluate the profile.
    A, alpha, beta : floats
    Concentration–mass relation parameters c(m, z) = A * (m/M0)^alpha * (1+z)^beta.
    Delta_c : float, optional
    Halo overdensity relative to the critical density.  The default is the
    virial overdensity matching the mass function and concentration relation.


Returns
-------
rho(r) : array_like
NFW density at radius r.
"""
    Delta = virial_overdensity_crit(z) if Delta_c is None else Delta_c
    rho_c =  3 * H(z)**2 / (8 * np.pi * GN)
    r_vir = (m / (Delta * rho_c * 4/3 * np.pi))**(1/3)
    c_m = A * (m / (2*10**(12)*h**(-1)*MSolar))**alpha * (1+z)**beta
    rs = r_vir / c_m
    delta_c = Delta / 3 * c_m**3 / (np.log(1+c_m)-c_m/(1+c_m))
    rho_s = delta_c * rho_c
    return rho_s / ((r/rs)*(1+r/rs)**2)


#fourier transform of NFW profile
def NFW_FT(k_vals, m, z, A=7.85, alpha = -0.081, beta = -0.71, Delta_c=None):
    """Spherical Fourier transform of the NFW profile.


    Computes u(k|m,z) = (1/M) ∫ d^3r e^{i k·r} rho_NFW(r|m,z),
    using the spherical (angle-averaged) transform with sinc(kr) = sin(kr)/(kr),
    and Simpson integration over radius for each (m, z, k).


    Shape conventions
    -----------------
    - k_vals : (Nk,), comoving wavenumbers in project inverse-length units
      (for example, 0.1/Mpc).
    - m : (Nm,), physical halo masses in project mass units
      (for example, 1e12*MSolar), broadcast to (1, Nm) internally.
    - z : (Nz,) (at least 1D)


    Returns
    -------
    u_k : ndarray of shape (Nz, Nm, Nk)
        Dimensionless transform indexed by redshift, halo mass and wavenumber.

    """
    z = np.atleast_1d(np.asarray(z, dtype=float))
    k_vals = np.atleast_1d(np.asarray(k_vals, dtype=float))
    # Bound the (redshift, mass, radius, k) temporary arrays. Publication
    # forecasts otherwise allocate many gigabytes for this same quadrature.
    if len(z) > 1:
        return np.concatenate([
            NFW_FT(k_vals, m, zi, A, alpha, beta, Delta_c) for zi in z
        ], axis=0)
    if len(k_vals) > 64:
        return np.concatenate([
            NFW_FT(k_vals[start:start+64], m, z, A, alpha, beta, Delta_c)
            for start in range(0, len(k_vals), 64)
        ], axis=2)
    m = m[np.newaxis,:]
    Delta = (virial_overdensity_crit(z) if Delta_c is None else np.full_like(z, Delta_c))[:, np.newaxis]
    rho_c = (3 * H(z)**2 / (8 * np.pi * GN))[:, np.newaxis]
    r_vir = (m / (Delta * rho_c * 4/3 * np.pi))**(1/3)
    c_m = A * (m / (2*10**(12)*h**(-1)*MSolar))**alpha * (1+z[:,np.newaxis])**beta
    rs = (r_vir / c_m)[:, :, np.newaxis, np.newaxis]
    delta_c = Delta / 3 * c_m**3 / (np.log(1+c_m)-c_m/(1+c_m))
    rho_s = (delta_c * rho_c)[:, :, np.newaxis, np.newaxis]
    redshift_axis_signatures(
        z,
        critical_density=rho_c,
        virial_radius=r_vir,
        concentration=c_m,
        scale_radius=rs,
        characteristic_overdensity=delta_c,
        characteristic_density=rho_s,
    )

    def rho_r(r):
        return rho_s / ((r/rs)*(1+r/rs)**2)
    
    r_vals = np.logspace(-5, np.log10(r_vir), 500)[:,:,:, np.newaxis]
    k_vals = k_vals[np.newaxis, np.newaxis, np.newaxis, :] 
    m = m[:,  np.newaxis, np.newaxis]
    #now ensure everything has the right shape
    m = np.transpose(m, (0,3,2,1))
    r_vals = np.transpose(r_vals, (1,2,0,3))

    # r_vals and rho_r are physical; the spectra use comoving k.  The
    # Fourier phase therefore uses r_comoving = (1 + z) * r_physical.
    kr = k_vals * r_vals * (1 + z[:, None, None, None])
    integrand = 4 * np.pi * r_vals**2 * _spherical_sinc(kr) * rho_r(r_vals) / m
    redshift_axis_signatures(
        z,
        radial_grid=r_vals,
        fourier_integrand=integrand,
    )
 
    ft = simpson(y=integrand, x=r_vals, axis=2)
    redshift_axis_signature(ft, z, name="NFW_FT output")

    return ft



ps = Power_Spectra()


#-------------------------------------#
    
#### BIAS PARAMETERS ####

DELTA_COLLAPSE = 1.686
# Same a and p as the hmf "SMT" mass function, so the bias is its
# peak-background-split counterpart.
SHETH_TORMEN_A = 0.707
SHETH_TORMEN_P = 0.3

def sigma_2(zarray, marray):
    """Return the linear density variance for physical halo masses.

    ``Power_Spectra.lin_spec`` returns the evolved linear spectrum at every
    requested redshift.  Its wavenumbers are comoving, so the top-hat radius
    must be the redshift-independent comoving Lagrangian radius defined by the
    present-day mean matter density.  Using ``rho_m(z)`` here would mix a
    physical radius with a comoving power spectrum.
    """

    zarray = np.atleast_1d(np.asarray(zarray, dtype=float))
    _check_project_redshift_axes(zarray, requested_redshifts=np.empty(zarray.size))
    marray = np.atleast_1d(np.asarray(marray, dtype=float))
    if not np.all(np.isfinite(marray)) or np.any(marray <= 0):
        raise ValueError("halo masses must be finite and strictly positive")

    rho_m0 = OmegaM * RhoCrit
    kmin = 10**(-3)*Mpc**-1
    kmax = 10**2*Mpc**-1
    karray, parray = ps.lin_spec(zarray, kmin, kmax)
    lagrangian_radius = (3 * marray / (4 * np.pi * rho_m0))**(1/3)
    window = W(karray[:, np.newaxis], lagrangian_radius[np.newaxis, :])
    integrand = (
        karray[np.newaxis, :, np.newaxis]**2
        * parray[:, :, np.newaxis]
        * window[np.newaxis, :, :]**2
    )
    integrated_values = 1/(2*np.pi**2)*simpson(y=integrand, x=karray, axis=1) 
    _check_project_redshift_axes(
        zarray,
        linear_power=parray,
        sigma_integrand=integrand,
        sigma2=integrated_values,
    )
    
    return integrated_values



# Sheth-Tormen halo bias evaluated from the evolved linear spectrum.
def halo_bias(zarray, marray):
    """Return Sheth--Tormen Eulerian halo bias on ``(redshift, mass)``.

    Since :func:`sigma_2` uses ``P(k, z)``, the collapse threshold is the
    constant spherical-collapse value.  Dividing it by the growth factor here
    would count linear growth a second time.
    """

    zarray = np.atleast_1d(np.asarray(zarray, dtype=float))
    _check_project_redshift_axes(zarray, requested_redshifts=np.empty(zarray.size))
    marray = np.atleast_1d(np.asarray(marray, dtype=float))
    sigma2 = sigma_2(zarray, marray)
    peak_height_squared = DELTA_COLLAPSE**2 / sigma2
    scaled_peak_height = SHETH_TORMEN_A * peak_height_squared
    result = (
        1
        + (scaled_peak_height - 1) / DELTA_COLLAPSE
        + 2 * SHETH_TORMEN_P
        / (DELTA_COLLAPSE * (1 + scaled_peak_height**SHETH_TORMEN_P))
    )
    _check_project_redshift_axes(
        zarray,
        sigma2=sigma2,
        peak_height_squared=peak_height_squared,
        halo_bias=result,
    )
    return result

#### GALAXY HOD ####
# The Leauthaud et al. (2011) HOD used by Smith et al. (2018), with the
# parameters that Shuntov et al. (2022) fitted to COSMOS2020 clustering and
# stellar mass functions in ten redshift bins up to z = 5.5.  Like this code,
# they use virial (Bryan & Norman) halo masses and Duffy et al. concentrations.
# Centrals sit at the halo centre, satellites follow the NFW profile, and the
# two are maximally correlated (a satellite requires a central).  Each survey
# fixes the stellar-mass threshold m_*^thr(z) by matching its number density.
#
# Shuntov et al. (2022) Table F.1 posterior medians, one row per redshift bin:
# the stellar-to-halo mass relation (log10 M_1, log10 M_*0, beta, delta, gamma),
# the satellite parameters (alpha_sat, B_sat, beta_sat, B_cut, beta_cut), where
# M_sat = 1e12 Msun B_sat (M_thr/1e12 Msun)^beta_sat and likewise for M_cut,
# with M_thr the halo mass whose mean stellar mass equals m_*^thr, and the
# scatter sigma_log m_*.
_SHUNTOV22_Z_EDGES = np.array([0.2, 0.5, 0.8, 1.1, 1.5, 2.0, 2.5, 3.0, 3.5, 4.5, 5.5])
_SHUNTOV22 = np.array([
    [12.629, 10.855, 0.487, 0.935, 1.939, 1.056, 15.467, 0.845, 2.045, 0.745, 0.268],
    [12.793, 10.927, 0.502, 0.802, 3.132, 0.905, 12.221, 0.985, 0.277, 0.076, 0.293],
    [12.730, 11.013, 0.454, 1.109, 1.925, 1.065, 5.416, 0.612, 8.845, 1.098, 0.250],
    [12.673, 10.967, 0.393, 0.746, 0.335, 1.078, 15.015, 0.906, 0.101, 4.197, 0.167],
    [12.787, 11.040, 0.410, 0.716, 1.312, 1.213, 14.168, 0.951, 0.099, 1.848, 0.211],
    [13.097, 11.254, 0.495, 0.668, 1.077, 0.793, 14.156, 0.751, 2.501, 1.968, 0.050],
    [12.627, 10.920, 0.393, 0.274, 0.446, 1.246, 6.539, 0.772, 1.763, 0.686, 0.083],
    [12.820, 11.067, 0.465, 0.354, 0.741, 1.251, 2.592, 0.067, 13.122, 2.075, 0.013],
    [13.638, 12.222, 0.551, 1.557, 3.149, 0.930, 9.930, 1.838, 7.588, 1.017, 0.085],
    [13.547, 12.105, 0.567, 1.427, 3.225, 1.031, 2.630, 3.108, 7.020, -0.621, 0.226],
])
_HOD_PARAMETER_NAMES = ("log10_m1", "log10_mstar0", "beta", "delta", "gamma", "alpha_sat",
                        "log10_b_sat", "beta_sat", "log10_b_cut", "beta_cut", "sigma_log_mstellar")
# Interpolate linearly in z between bin centres, taking B_sat and B_cut in log
# so that log10 M_sat and log10 M_cut are linear at fixed M_thr.
_SHUNTOV22_Z = 0.5 * (_SHUNTOV22_Z_EDGES[:-1] + _SHUNTOV22_Z_EDGES[1:])
_SHUNTOV22_INTERP = _SHUNTOV22.copy()
_SHUNTOV22_INTERP[:, [6, 8]] = np.log10(_SHUNTOV22[:, [6, 8]])
_LOG10_MSTELLAR_GRID = np.linspace(-18.0, 18.0, 8001)


def hod_parameters(z):
    """Shuntov et al. (2022) HOD parameters at redshift z, linear between bin centres."""
    return {name: float(np.interp(z, _SHUNTOV22_Z, column))
            for name, column in zip(_HOD_PARAMETER_NAMES, _SHUNTOV22_INTERP.T)}


def log10_halo_mass_from_stellar(z, log10_mstellar):
    """log10(M_vir/Msun) of halos hosting stellar mass m_* (Behroozi et al. 2010 form)."""
    p = hod_parameters(z)
    x = np.asarray(log10_mstellar, dtype=float) - p["log10_mstar0"]
    return (p["log10_m1"] + p["beta"] * x
            + 10**(p["delta"] * x) / (1 + 10**(-p["gamma"] * x)) - 0.5)


def log10_stellar_mass(z, mass):
    """Mean log10(m_*/Msun) of halos of virial mass ``mass``, inverting the relation above."""
    log10_halo = log10_halo_mass_from_stellar(z, _LOG10_MSTELLAR_GRID)
    return np.interp(np.log10(np.asarray(mass, dtype=float) / MSolar), log10_halo, _LOG10_MSTELLAR_GRID)


def central_occupation(mass, z, log10_mstellar_thr):
    """<N_c>: probability that the central's stellar mass exceeds the threshold."""
    offset = log10_mstellar_thr - log10_stellar_mass(z, mass)
    return 0.5 * erfc(offset / (np.sqrt(2) * hod_parameters(z)["sigma_log_mstellar"]))


def _satellites_per_central(mass, z, log10_mstellar_thr):
    """<N_s>/<N_c> = (M/M_sat)^alpha_sat exp(-M_cut/M)."""
    p = hod_parameters(z)
    log10_mthr = log10_halo_mass_from_stellar(z, log10_mstellar_thr)
    log10_msat = 12 + p["log10_b_sat"] + p["beta_sat"] * (log10_mthr - 12)
    log10_mcut = 12 + p["log10_b_cut"] + p["beta_cut"] * (log10_mthr - 12)
    log10_mass = np.log10(np.asarray(mass, dtype=float) / MSolar)
    # M_cut overflows only for the far trial thresholds of the density match,
    # where the cutoff factor is exactly zero.
    with np.errstate(over="ignore"):
        cutoff = np.exp(-10**(log10_mcut - log10_mass))
    return 10**(p["alpha_sat"] * (log10_mass - log10_msat)) * cutoff


def satellite_occupation(mass, z, log10_mstellar_thr):
    """<N_s> = <N_c> (M/M_sat)^alpha_sat exp(-M_cut/M)."""
    return central_occupation(mass, z, log10_mstellar_thr) * _satellites_per_central(mass, z, log10_mstellar_thr)


def galaxy_occupation(mass, z, log10_mstellar_thr, profile=None):
    """<N_c> + <N_s> u(k); ``profile`` is u[mass, k] (u=1 if None).

    Centrals sit at the halo centre, so only the satellite term carries the
    galaxy profile.
    """
    centrals = central_occupation(mass, z, log10_mstellar_thr)
    satellites = centrals * _satellites_per_central(mass, z, log10_mstellar_thr)
    if profile is None:
        return centrals + satellites
    return centrals[:, np.newaxis] + satellites[:, np.newaxis] * profile


def galaxy_pair_occupation(mass, z, log10_mstellar_thr, profile):
    """Profile-weighted pairs 2<N_c N_s> u + <N_s(N_s-1)> u^2, maximally correlated.

    A satellite requires a central, so <N_c N_s> = <N_s> and, for Poisson
    satellites given a central, <N_s(N_s-1)> = <N_s>^2/<N_c>.
    """
    centrals = central_occupation(mass, z, log10_mstellar_thr)
    per_central = _satellites_per_central(mass, z, log10_mstellar_thr)
    satellites = (centrals * per_central)[:, np.newaxis]
    satellite_pairs = (centrals * per_central**2)[:, np.newaxis]
    return 2.0 * satellites * profile + satellite_pairs * profile**2


def _occupied_mass_start(mass, z, log10_mstellar_thr, tolerance=1e-12):
    """First grid index of the integration range; below it <N_c> < ``tolerance``."""
    occupied = np.flatnonzero(central_occupation(mass, z, log10_mstellar_thr) > tolerance)
    return max(int(occupied[0]) - 1, 0) if occupied.size else 0


def hod_number_density(zarray, experiment):
    """Return n_g^HOD = int dn/dM (<N_c> + <N_s>) dM."""
    zarray = np.atleast_1d(np.asarray(zarray, dtype=float))
    thresholds = np.atleast_1d(experiment.log10_mstellar_thr(zarray))
    dndm = mass_function_interp(zarray)
    m = _mass_array
    densities = []
    for i, z in enumerate(zarray):
        start = _occupied_mass_start(m, z, thresholds[i])
        densities.append(simpson(dndm[i, start:] * galaxy_occupation(m[start:], z, thresholds[i]), x=m[start:]))
    return np.array(densities)


#beta_galaxy, becomes the HOD galaxy bias as k->0
def beta_g(zarray, kspace, experiment):
    """Halo-model galaxy kernel beta_g(k) on (redshift, k).

    (1/n_g) int dM n(M) b(M) [<N_c> + <N_s> u_g(M, k)] for the HOD above, whose
    stellar-mass threshold reproduces the survey density. Following Smith et
    al. (2018), small-scale forecast spectra use this kernel. Long-mode P_gg
    and P_gv follow ``experiment.long_mode_halo_model_bias`` unless explicitly
    overridden, falling back to the external survey bias when that attribute
    is absent.
    The current VRO factory enables the HOD kernel; MegaMapper uses the
    external survey bias. Set ``long_mode_halo_model_bias=True`` in a forecast
    to use this kernel in both long-mode spectra.
    """
    zarray = np.atleast_1d(np.asarray(zarray, dtype=float))
    _check_project_redshift_axes(zarray, requested_redshifts=np.empty(zarray.size))
    kspace = np.atleast_1d(np.asarray(kspace, dtype=float))
    cache_key = (_array_cache_key(zarray), _array_cache_key(kspace), _survey_cache_key(experiment))
    if cache_key in _BETA_G_CACHE:
        return _BETA_G_CACHE[cache_key].copy()

    thresholds = np.atleast_1d(experiment.log10_mstellar_thr(zarray))
    m = _mass_array
    dndm = mass_function_interp(zarray)
    b = halo_bias(zarray, m)

    result = np.empty((len(zarray), len(kspace)))
    for i, z in enumerate(zarray):
        start = _occupied_mass_start(m, z, thresholds[i])
        mass = m[start:]
        galaxy_profile = NFW_FT(kspace, mass, z)[0]
        ng_hod = simpson(dndm[i, start:] * galaxy_occupation(mass, z, thresholds[i]), x=mass)
        result[i] = simpson(
            (dndm[i, start:] * b[i, start:])[:, np.newaxis]
            * galaxy_occupation(mass, z, thresholds[i], galaxy_profile),
            x=mass, axis=0,
        ) / ng_hod
    _check_project_redshift_axes(
        zarray,
        stellar_mass_threshold=thresholds,
        galaxy_bias_kernel=result,
    )

    _BETA_G_CACHE[cache_key] = result
    return result.copy()



#-------------------------------------#
    
#### HALO MODEL POWER SPECTRA ####

#Pgg 1-halo:
def Pgg1h(kmin, kmax, experiment, zarray, n=100):
    zarray = np.sort(np.atleast_1d(np.asarray(zarray, dtype=float)))[::-1]
    _check_project_redshift_axes(zarray, requested_redshifts=np.empty(zarray.size))
    kspace = np.logspace(np.log10(kmin), np.log10(kmax), n)
    cache_key = (
        float(kmin),
        float(kmax),
        int(n),
        _array_cache_key(zarray),
        _survey_cache_key(experiment),
    )
    if cache_key in _PGG1H_CACHE:
        cached_kspace, cached_pgg = _PGG1H_CACHE[cache_key]
        return cached_kspace.copy(), cached_pgg.copy()

    m =deepcopy(_mass_array)
    dndm = mass_function_interp(zarray)

    ng = experiment.ng(zarray)
    thresholds = experiment.log10_mstellar_thr(zarray)

    integral = []
    for i,z in enumerate(zarray):
        start = _occupied_mass_start(m, z, thresholds[i])
        mass = m[start:]
        galaxy_profile = NFW_FT(kspace, mass, z)[0]
        integral.append(simpson(
            dndm[i, start:, np.newaxis] * galaxy_pair_occupation(mass, z, thresholds[i], galaxy_profile),
            x=mass, axis=0,
        ))

    integral = np.array(integral)
    Pgg1h = ((ng[:,np.newaxis]**-2 * integral+1/ng[:,np.newaxis]))
    _check_project_redshift_axes(
        zarray,
        mass_function=dndm,
        galaxy_density=ng,
        stellar_mass_threshold=thresholds,
        mass_integral=integral,
        Pgg1h=Pgg1h,
    )

    _PGG1H_CACHE[cache_key] = (kspace, Pgg1h)
    return kspace.copy(), Pgg1h.copy()


#Pgg 2-halo:
def Pgg2h(kmin, kmax, experiment, zarray, bv=1, n=100, halo_model_bias=None):
    """Two-halo galaxy power with the survey bias or the HOD kernel beta_g(k).

    ``halo_model_bias=True`` selects the HOD kernel; False selects the
    external survey bias. None follows ``experiment.long_mode_halo_model_bias``,
    defaulting to False when the attribute is absent. The current VRO factory
    enables the HOD kernel, while MegaMapper uses the external survey bias.
    """

    if halo_model_bias is None:
        halo_model_bias = getattr(experiment, "long_mode_halo_model_bias", False)
    zarray = np.sort(np.atleast_1d(np.asarray(zarray, dtype=float)))[::-1]
    _check_project_redshift_axes(zarray, requested_redshifts=np.empty(zarray.size))
    cache_key = (
        float(kmin),
        float(kmax),
        float(bv),
        int(n),
        bool(halo_model_bias),
        _array_cache_key(zarray),
        _survey_cache_key(experiment),
    )
    if cache_key in _PGG2H_CACHE:
        cached_karray, cached_pgg = _PGG2H_CACHE[cache_key]
        return cached_karray.copy(), cached_pgg.copy()

    #Linear spectra
    karray, parray = ps.lin_spec(zarray, kmin, kmax, n=n)

    if halo_model_bias:
        bg = beta_g(zarray, karray, experiment)
    else:
        bg = np.asarray(experiment.bg(zarray))[:, np.newaxis]

    Pgg2h = bg**2 * parray
    _check_project_redshift_axes(
        zarray,
        linear_power=parray,
        galaxy_bias=bg,
        Pgg2h=Pgg2h,
    )

    _PGG2H_CACHE[cache_key] = (karray, Pgg2h)
    return karray.copy(), Pgg2h.copy()


#Pgv
def Pgv2h(kmin, kmax, experiment, zarray, bv=1, n=100, halo_model_bias=None):
    """Galaxy--velocity power using the survey bias or the HOD kernel.

    ``halo_model_bias=True`` uses beta_g(k), consistently with the same
    option in Pgg2h. None follows the survey default (external if unspecified).
    """

    if halo_model_bias is None:
        halo_model_bias = getattr(experiment, "long_mode_halo_model_bias", False)
    zarray = np.sort(np.atleast_1d(np.asarray(zarray, dtype=float)))[::-1]
    _check_project_redshift_axes(zarray, requested_redshifts=np.empty(zarray.size))
    cache_key = (
        float(kmin),
        float(kmax),
        float(bv),
        int(n),
        bool(halo_model_bias),
        _array_cache_key(zarray),
        _survey_cache_key(experiment),
    )
    if cache_key in _PGV2H_CACHE:
        cached_karray, cached_pgv = _PGV2H_CACHE[cache_key]
        return cached_karray.copy(), cached_pgv.copy()

    karray, parray = ps.lin_spec(zarray, kmin, kmax, n=n)
    f = ps.f(zarray, kmin, kmax)
    Hubble = H(zarray)
    if halo_model_bias:
        bg = beta_g(zarray, karray, experiment)
    else:
        bg = np.asarray(experiment.bg(zarray))[:, np.newaxis]
    # Simplified real-space forecast: angular RSD and photo-z effects are
    # intentionally omitted, consistently with the isotropic Fisher integral.
    Pgv = (
        bv
        * (
            1 / (1 + zarray[:, np.newaxis])
            * (f[:, np.newaxis] * Hubble[:, np.newaxis])
            / karray[np.newaxis, :]
        )
        * bg
        * parray
    )
    _check_project_redshift_axes(
        zarray,
        linear_power=parray,
        growth_rate=f,
        hubble_rate=Hubble,
        galaxy_bias=bg,
        Pgv2h=Pgv,
    )

    _PGV2H_CACHE[cache_key] = (karray, Pgv)
    return karray.copy(), Pgv.copy()


#-------------------------------------#
    
#### SNR ####

def _model_x_HeIII(bubble_model):
    """Return the model's HeIII fraction, accepting the legacy ``xe`` name."""

    if hasattr(bubble_model, "x_HeIII"):
        return np.asarray(bubble_model.x_HeIII, dtype=float)
    return np.asarray(bubble_model.xe, dtype=float)


def optical_depth_to_redshift(bubble_model):
    """Return Thomson optical depth from today to every model redshift.

    Hydrogen is HII throughout the model range.  Below the model's lowest
    redshift helium is continued smoothly to fully ionized HeIII at ``z=0``;
    within the model range its tabulated ``x_HeIII(z)`` is used directly.
    """

    z = np.asarray(bubble_model.z, dtype=float)
    x_HeIII = _model_x_HeIII(bubble_model)
    if z.ndim != 1 or x_HeIII.shape != z.shape:
        raise ValueError("bubble-model z and x_HeIII must be matching 1-D arrays")
    if (
        not np.all(np.isfinite(z))
        or not np.all(np.isfinite(x_HeIII))
        or np.any(z < 0)
        or np.any((x_HeIII < 0) | (x_HeIII > 1))
    ):
        raise ValueError("bubble-model redshifts and x_HeIII must be finite and physical")
    _require_descending_redshifts(z, "bubble-model optical-depth redshifts")

    z_increasing = z[::-1]
    x_increasing = x_HeIII[::-1]
    if z_increasing[0] > 0:
        z_history = np.concatenate(([0.0], z_increasing))
        x_history = np.concatenate(([1.0], x_increasing))
    else:
        z_history = z_increasing
        x_history = x_increasing

    def integrand(z_prime):
        x_prime = np.interp(z_prime, z_history, x_history)
        density_today = mean_free_electron_density_today(x_prime)
        return SigmaThompson * density_today * (1 + z_prime)**2 / H(z_prime)

    # Integrate one smooth interpolation segment at a time.  Asking adaptive
    # quadrature to discover all history knots itself is slower and can emit
    # roundoff/subdivision warnings at the derivative discontinuities.
    tau_history = np.zeros_like(z_history)
    for index, (z_low, z_high) in enumerate(
        zip(z_history[:-1], z_history[1:]), start=1
    ):
        tau_history[index] = (
            tau_history[index - 1] + quad(integrand, z_low, z_high)[0]
        )
    tau_increasing = tau_history[1:] if z_increasing[0] > 0 else tau_history
    tau = tau_increasing[::-1]
    _check_project_redshift_axes(z, x_HeIII=x_HeIII, optical_depth=tau)
    return tau


def KSZ_coeff(bubble_model):
    x_HeIII = _model_x_HeIII(bubble_model)
    z = np.asarray(bubble_model.z, dtype=float)
    tau = optical_depth_to_redshift(bubble_model)
    mean_electron_density = mean_free_electron_density_today(x_HeIII)
    result = (
        -TCMB0 * SigmaThompson * mean_electron_density
        * np.exp(-tau) * (1 + z)**2
    )
    _check_project_redshift_axes(
        z,
        x_HeIII=x_HeIII,
        mean_electron_density=mean_electron_density,
        optical_depth=tau,
        ksz_coefficient=result,
    )
    return result


def _require_descending_redshifts(zarray, name="forecast redshifts"):
    zarray = np.atleast_1d(np.asarray(zarray, dtype=float))
    if zarray.ndim != 1 or len(zarray) < 2 or not np.all(np.isfinite(zarray)):
        raise ValueError(f"{name} must contain at least two finite values")
    if not np.all(np.diff(zarray) < 0):
        raise ValueError(f"{name} must be strictly descending (earliest redshift first)")
    return zarray


def _build_short_mode_grid(kmin, kmax, nbins, points_per_bin, logbins=True):
    """Return contiguous short-mode bins with shared, explicit edges."""
    kmin = float(kmin)
    kmax = float(kmax)
    nbins = int(nbins)
    points_per_bin = int(points_per_bin)
    if not np.isfinite(kmin) or not np.isfinite(kmax) or not 0 < kmin < kmax:
        raise ValueError("short-mode bounds must be finite, positive, and increasing")
    if nbins < 1 or points_per_bin < 2:
        raise ValueError("short-mode grid requires at least one bin and two points per bin")
    if not logbins:
        raise ValueError("linear forecast bins are unsupported by the logarithmic Pgg/Pgv grids")

    edges = np.geomspace(kmin, kmax, nbins + 1)
    bins = np.vstack([
        np.geomspace(edges[index], edges[index + 1], points_per_bin)
        for index in range(nbins)
    ])
    # Adjacent rows deliberately share their boundary.  Halo spectra need
    # evaluate each physical k only once.
    vector = np.unique(bins.reshape(-1))
    if not np.array_equal(bins[:-1, -1], bins[1:, 0]):
        raise RuntimeError("short-mode bins do not share exact boundaries")
    return vector, bins, edges


def _integrate_supported_short_modes(ksmatrix, zarray, pgg, cmb_experiment):
    """Integrate short modes only on the common digitized-CMB support.

    The supported k interval depends on redshift through ell=chi(z)k.  Exact
    support boundaries are inserted into every partially covered bin, so a
    boundary between sampled k values is integrated rather than rounded away.
    Physically empty intersections return exactly zero information.
    """
    ksmatrix = np.asarray(ksmatrix, dtype=float)
    zarray = np.asarray(zarray, dtype=float)
    pgg = np.asarray(pgg, dtype=float)
    if ksmatrix.ndim != 2 or not np.all(np.isfinite(ksmatrix)) or np.any(ksmatrix <= 0):
        raise ValueError("short-mode bins must be a finite, positive 2-D array")
    if not np.all(np.diff(ksmatrix, axis=1) > 0):
        raise ValueError("short-mode samples must increase within every bin")
    kvector = np.unique(ksmatrix.reshape(-1))
    if pgg.shape != (len(zarray), len(kvector)):
        raise ValueError("Pgg must have shape (redshift, unique short-mode samples)")
    if not np.all(np.isfinite(pgg)) or np.any(pgg <= 0):
        raise ValueError("Pgg must be finite and strictly positive")
    if not hasattr(cmb_experiment, "inverse_ClTT"):
        raise TypeError("CMB experiment must provide the support-aware inverse_ClTT method")
    ell_min = float(cmb_experiment.ell_min)
    ell_max = float(cmb_experiment.ell_max)
    if not np.isfinite(ell_min) or not np.isfinite(ell_max) or not 0 < ell_min < ell_max:
        raise ValueError("invalid CMB multipole support")

    distances = np.asarray(chi(zarray), dtype=float)
    if not np.all(np.isfinite(distances)) or np.any(distances <= 0):
        raise ValueError("comoving distances must be finite and positive")

    integrated = np.zeros((len(zarray), len(ksmatrix)), dtype=float)
    supported = np.zeros_like(integrated, dtype=bool)
    for iz, distance in enumerate(distances):
        supported_k_min = ell_min / distance
        supported_k_max = ell_max / distance
        for ibin, bin_samples in enumerate(ksmatrix):
            lower = max(float(bin_samples[0]), supported_k_min)
            upper = min(float(bin_samples[-1]), supported_k_max)
            if not lower < upper:
                continue

            interior = bin_samples[(bin_samples > lower) & (bin_samples < upper)]
            k_eval = np.concatenate(([lower], interior, [upper]))
            pgg_eval = np.interp(k_eval, kvector, pgg[iz])
            if not np.all(np.isfinite(pgg_eval)) or np.any(pgg_eval <= 0):
                raise ValueError("interpolated Pgg is non-finite or non-positive within support")
            ell_eval = distance * k_eval
            # Multiplication after ell/distance can differ from the exact
            # endpoint by one floating-point ulp.  Snap only endpoints that we
            # inserted from the support itself; no physical mode is clipped.
            if lower == supported_k_min:
                ell_eval[0] = ell_min
            if upper == supported_k_max:
                ell_eval[-1] = ell_max
            inverse_cltt = np.asarray(cmb_experiment.inverse_ClTT(ell_eval), dtype=float)
            if not np.all(np.isfinite(inverse_cltt)) or np.any(inverse_cltt <= 0):
                raise ValueError("inverse CMB TT power is invalid within support")
            value = simpson(y=k_eval * inverse_cltt / pgg_eval, x=k_eval)
            if not np.isfinite(value) or value <= 0:
                raise ValueError("supported short-mode Fisher integral must be finite and positive")
            integrated[iz, ibin] = value
            supported[iz, ibin] = True

    return integrated, supported


def SNR(galaxy_survey, cmb_experiment, bubble_model, nbins=56,
        kSmin=10**(-2)*Mpc**(-1), kSmax=3*Mpc**(-1), logbins=True,
        long_mode_halo_model_bias=None):
    """
    Compute the signal-to-noise ratio (SNR) for kSZ-type measurements 
    from a galaxy survey, CMB experiment, and bubble model.

    Parameters
    ----------
    galaxy_survey : object
        Provides galaxy number density, power spectra, survey sky fraction, etc.
    cmb_experiment : object
        Provides CMB ClTT power spectrum for given multipoles.
    bubble_model : object
        Provides bubble halo model information.
    nbins : int, optional
        Number of logarithmic kS bins (short modes). P_ge is evaluated at a
        single k in each bin, so bins must be narrow compared with its
        variation; 56 bins over 0.01-3/Mpc converge the total to ~1%
        (7 bins overestimated the fiducial SNR by ~1.9x).
    kSmin : float, optional
        Minimum short mode wavenumber. Default is 1e-2 Mpc^-1.
    kSmax : float, optional
        Maximum short mode wavenumber. Default is 3 Mpc^-1.
    logbins : bool, optional
        Must be True: the current halo-spectrum helpers return logarithmic k grids.
    long_mode_halo_model_bias : bool, optional
        If True, use the HOD beta_g(k) in both long-mode P_gg and P_gv.
        If False, retain the tabulated survey bias there.
        None (default) follows the survey: Rubin uses HOD; MegaMapper external bias.
        Short-mode spectra always use the HOD.

    Returns
    -------
    SNR2_bin : array
        Binned squared signal-to-noise ratio values.
    """

    if not logbins:
        raise ValueError("linear forecast bins are unsupported by the logarithmic Pgg/Pgv grids")

    # Select the intersection with the tabulated survey support before asking
    # the survey for any quantity.  The bubble model may legitimately cover a
    # wider redshift interval than a particular survey.
    model_z = _require_descending_redshifts(bubble_model.z, "bubble-model redshifts")
    if not hasattr(galaxy_survey, "valid_redshift_mask"):
        raise TypeError("galaxy survey must expose tabulated redshift support")
    mask = galaxy_survey.valid_redshift_mask(model_z)
    zarray = model_z[mask]
    _require_descending_redshifts(zarray, "survey/bubble redshift intersection")
    ng = galaxy_survey.ng(zarray)
    if not np.all(np.isfinite(ng)) or np.any(ng <= 0):
        raise ValueError("galaxy number density is invalid within survey support")
    _check_project_redshift_axes(
        model_z,
        survey_selection_mask=mask,
    )
    _check_project_redshift_axes(zarray, galaxy_density=ng)

    ##### Short modes (kS) part #####

    nkpoints = 30               # number of k samples per bin
    ksvector, ksmatrix, ks_edges = _build_short_mode_grid(
        kSmin, kSmax, nbins, nkpoints, logbins=logbins
    )
    kvecsize = len(ksvector)

    # Preserve the established SNR signal convention: arithmetic mean of the
    # log-spaced samples.  Auditing the Pge representative-k choice is separate
    # from correcting mode coverage at shared bin edges.
    ksav = np.mean(ksmatrix, axis=1)

    # Long mode cutoff for each bin
    kLmax = ks_edges[:-1] / 3
    kLmin = 10**(-3) * Mpc**(-1)

    # Galaxy-galaxy power spectrum (1h + 2h contributions)
    pgg1h = Pgg1h(kSmin, kSmax, galaxy_survey, zarray, n=kvecsize)
    # Small-scale P_gg from the halo model, as in Smith et al. (2018).
    pgg2h = Pgg2h(kSmin, kSmax, galaxy_survey, zarray, n=kvecsize, halo_model_bias=True)
    npt.assert_allclose(ksvector, pgg1h[0])
    npt.assert_allclose(ksvector, pgg2h[0])
    Pgg_tot = pgg1h[1] + pgg2h[1]
    _check_project_redshift_axes(zarray, short_mode_Pgg=Pgg_tot)

    # Cross-power between galaxies and free electrons from bubble model
    PgeHe = bubble_model.Pge1h(ksav, galaxy_survey) + bubble_model.Pge2h(ksav, galaxy_survey)
    _check_project_redshift_axes(model_z, bubble_Pge=PgeHe)
    PgeHe = PgeHe[mask]  # Apply redshift mask
    if not np.all(np.isfinite(PgeHe)):
        raise ValueError("Pge is non-finite within the supported survey redshift range")
    _check_project_redshift_axes(zarray, bubble_Pge=PgeHe)

    integrated_yvalues, short_mode_supported = _integrate_supported_short_modes(
        ksmatrix, zarray, Pgg_tot, cmb_experiment
    )

    # Combine with galaxy–electron cross-power
    ks_z_array = (PgeHe**2 * integrated_yvalues)
    _check_project_redshift_axes(
        zarray,
        short_mode_integral=integrated_yvalues,
        short_mode_support=short_mode_supported,
        short_mode_signal=ks_z_array,
    )

    ##### Long modes (kL) part #####

    kLmaxmax = np.max(kLmax)  # global maximum cutoff
    kl_space = np.logspace(np.log10(kLmin), np.log10(kLmaxmax), 50)  # kL sampling

    # Galaxy-galaxy and galaxy-velocity power spectra
    pgg1h_kl = Pgg1h(kLmin, kLmaxmax, galaxy_survey, zarray, n=50)
    pgg2h_kl = Pgg2h(kLmin, kLmaxmax, galaxy_survey, zarray, n=50,
                    halo_model_bias=long_mode_halo_model_bias)
    pgv_kl = Pgv2h(kLmin, kLmaxmax, galaxy_survey, zarray, n=50,
                  halo_model_bias=long_mode_halo_model_bias)
    npt.assert_allclose(kl_space, pgg1h_kl[0])
    npt.assert_allclose(kl_space, pgg2h_kl[0])
    npt.assert_allclose(kl_space, pgv_kl[0])
    Pgg_totkl = pgg1h_kl[1] + pgg2h_kl[1]
    Pgv = pgv_kl[1]
    if not np.all(np.isfinite(Pgg_totkl)) or np.any(Pgg_totkl <= 0):
        raise ValueError("long-mode Pgg must be finite and strictly positive")
    if not np.all(np.isfinite(Pgv)):
        raise ValueError("long-mode Pgv must be finite")
    _check_project_redshift_axes(zarray, long_mode_Pgg=Pgg_totkl, long_mode_Pgv=Pgv)

    # Build integrand for long modes
    kl_integrand = kl_space[np.newaxis, :]**2 * Pgv**2 / Pgg_totkl

    # Repeat shape to align with nbins
    kl_integrand_repeated = np.tile(kl_integrand[:, np.newaxis, :], (1, nbins, 1))

    # Apply mask to enforce kL < kLmax per bin
    mask2 = kl_space < kLmax[:, np.newaxis]
    masked_array = kl_integrand_repeated * mask2[np.newaxis, :, :]

    # Integrate over long modes
    kl_int = simpson(y=masked_array, x=kl_space, axis=2)
    if not np.all(np.isfinite(kl_int)) or np.any(kl_int < 0):
        raise ValueError("long-mode Fisher integral must be finite and non-negative")
    _check_project_redshift_axes(
        zarray,
        long_mode_integrand=kl_integrand,
        repeated_long_mode_integrand=kl_integrand_repeated,
        masked_long_mode_integrand=masked_array,
        long_mode_integral=kl_int,
    )

    # KSZ coefficient (redshift-dependent)
    coeff = KSZ_coeff(bubble_model=bubble_model)
    coeff = coeff[mask]
    if not np.all(np.isfinite(coeff)):
        raise ValueError("kSZ coefficient is non-finite within forecast support")
    _check_project_redshift_axes(zarray, ksz_coefficient=coeff)


    # Multiply with cosmological prefactors
    outer_zarray = (coeff**2 * 1/H(zarray))[:, np.newaxis] * kl_int
    if not np.all(np.isfinite(outer_zarray)) or np.any(outer_zarray < 0):
        raise ValueError("redshift/long-mode forecast weight must be finite and non-negative")

    ##### Final integration #####

    # Combine long and short contributions
    integrand = outer_zarray * ks_z_array
    _check_project_redshift_axes(
        zarray,
        redshift_prefactor=outer_zarray,
        forecast_integrand=integrand,
    )

    # Integrate over redshift
    ks_bins_integrated = np.trapz(integrand, zarray, axis=0)

    # Compute squared SNR per bin
    SNR2_bin = galaxy_survey.fsky / (3 * np.pi**2) * -ks_bins_integrated
    if not np.all(np.isfinite(SNR2_bin)) or np.any(SNR2_bin < 0):
        raise ValueError("SNR^2 must be finite and non-negative")

    return SNR2_bin



#### DELTA PGE #####

def Delta_Pge(galaxy_survey, cmb_experiment, bubble_model, zmin, zmax, nzbins = 20, 
              kSmin=10**(-2)*Mpc**(-1), kSmax=3*Mpc**(-1), nkbins=7, logbins=True,
              compute_pge=True, long_mode_halo_model_bias=None):
    """
    Compute the forecasted error (ΔP_ge) on the galaxy–electron cross power spectrum 
    for a given galaxy survey, CMB experiment, and bubble model. 

    Parameters
    ----------
    galaxy_survey : object
        Provides galaxy number density, power spectra, survey sky fraction, etc.
    cmb_experiment : object
        Provides CMB ClTT power spectrum for given multipoles.
    bubble_model : object
        Model for bubble physics, providing cross-spectra and coefficients.
    zmin, zmax : float
        Lower and upper redshift bounds, with zmin < zmax, within both the
        galaxy survey and bubble-model support.
    nzbins : int, optional
        Number of redshift samples, including both bounds. Default is 20;
        at least two samples are required.
    kSmin : float, optional
        Minimum short mode wavenumber. Default is 1e-2 Mpc^-1.
    kSmax : float, optional
        Maximum short mode wavenumber. Default is 3 Mpc^-1.
    nkbins : int, optional
        Number of kS bins (short modes). Default is 7.
    logbins : bool, optional
        Must be True: the current halo-spectrum helpers return logarithmic k grids.
    compute_pge : bool, optional
        If False, skip the expensive P_ge signal calculation and return None
        for the 1-halo and 2-halo P_ge arrays. The error bars are still computed.
    long_mode_halo_model_bias : bool, optional
        If True, use the HOD beta_g(k) in both long-mode P_gg and P_gv.
        If False, retain the tabulated survey bias there.
        None (default) follows the survey: Rubin uses HOD; MegaMapper external bias.
        Short-mode spectra always use the HOD.

    Returns
    -------
    ksav : array, shape (nkbins,)
        Geometric mean of the sampled kS values in each bin.
    PgeHe1h_plot : array, shape (nkbins,), or None
        One-halo galaxy–electron cross power at (zmin + zmax)/2.
        None when compute_pge=False.
    PgeHe2h_plot : array, shape (nkbins,), or None
        Two-halo galaxy–electron cross power at (zmin + zmax)/2.
        None when compute_pge=False.
    delta : array, shape (nkbins,)
        Forecasted error bars ΔP_ge from information integrated over the
        redshift interval. Bins with zero information have infinite error bars.
    """

    if not logbins:
        raise ValueError("linear forecast bins are unsupported by the logarithmic Pgg/Pgv grids")

    zmin = float(zmin)
    zmax = float(zmax)
    if not np.isfinite(zmin) or not np.isfinite(zmax) or not zmin < zmax:
        raise ValueError("Delta_Pge requires finite redshift bounds with zmin < zmax")
    if int(nzbins) < 2:
        raise ValueError("Delta_Pge requires at least two redshift samples")
    if not hasattr(galaxy_survey, "validate_redshifts"):
        raise TypeError("galaxy survey must expose tabulated redshift support")
    galaxy_survey.validate_redshifts(np.array([zmin, zmax]))
    model_z = _require_descending_redshifts(bubble_model.z, "bubble-model redshifts")
    if zmin < np.min(model_z) or zmax > np.max(model_z):
        raise ValueError(
            f"forecast interval [{zmin}, {zmax}] lies outside bubble-model support "
            f"[{np.min(model_z)}, {np.max(model_z)}]"
        )

    # Redshift array uses the package convention: earliest/highest z first.
    zarray = np.linspace(zmax, zmin, nzbins)
    _require_descending_redshifts(zarray)
    _check_project_redshift_axes(zarray, forecast_redshift_grid=np.empty(nzbins))
    z_plot = 0.5 * (zmin + zmax)

    #### Short modes (kS) part #####

    nkpoints = 30               # number of k samples per bin
    ksvector, ksmatrix, ks_edges = _build_short_mode_grid(
        kSmin, kSmax, nkbins, nkpoints, logbins=logbins
    )
    kvecsize = len(ksvector)

    # Preserve the established Delta_Pge plotting convention: geometric mean.
    ksav = np.exp(np.mean(np.log(ksmatrix), axis=1))
    
    if compute_pge:
        # Galaxy–electron cross power spectrum from bubble model with original z bins
        PgeHe_original1h = bubble_model.Pge1h(ksav, galaxy_survey)
        PgeHe_original2h = bubble_model.Pge2h(ksav, galaxy_survey)
        _check_project_redshift_axes(
            model_z,
            Pge1h=PgeHe_original1h,
            Pge2h=PgeHe_original2h,
        )

        if PgeHe_original1h.shape != (len(model_z), len(ksav)) or PgeHe_original2h.shape != (len(model_z), len(ksav)):
            raise ValueError("bubble Pge arrays must have shape (model redshift, short-mode bin)")
        source_mask = galaxy_survey.valid_redshift_mask(model_z)
        if (
            not np.all(np.isfinite(PgeHe_original1h[source_mask]))
            or not np.all(np.isfinite(PgeHe_original2h[source_mask]))
        ):
            raise ValueError("bubble Pge is non-finite within supported survey redshifts")
        source_z = model_z[source_mask]
        _require_descending_redshifts(source_z, "supported bubble Pge redshifts")
        if z_plot < np.min(source_z) or z_plot > np.max(source_z):
            raise ValueError("plotting redshift lies outside supported bubble/survey Pge rows")

        # Interpolate to obtain PgeHe at the plotting redshift.
        PgeHe1h_interp = RegularGridInterpolator(
            (source_z, ksav), PgeHe_original1h[source_mask], bounds_error=True
        )
        PgeHe2h_interp = RegularGridInterpolator(
            (source_z, ksav), PgeHe_original2h[source_mask], bounds_error=True
        )

        z_plot_pts = np.column_stack([
            np.full_like(ksav, z_plot, dtype=float),
            ksav,
        ])
        PgeHe1h_plot = PgeHe1h_interp(z_plot_pts)
        PgeHe2h_plot = PgeHe2h_interp(z_plot_pts)
        if not np.all(np.isfinite(PgeHe1h_plot)) or not np.all(np.isfinite(PgeHe2h_plot)):
            raise ValueError("interpolated Pge is non-finite within forecast support")
    else:
        PgeHe1h_plot = None
        PgeHe2h_plot = None

    # Long mode cutoff per bin
    kLmax = ks_edges[:-1] / 3
    kLmin = 10**(-3) * Mpc**(-1)

    # Compute galaxy–galaxy power spectrum (1h + 2h terms)
    pgg1h = Pgg1h(kSmin, kSmax, galaxy_survey, zarray, n=kvecsize)
    # Small-scale P_gg from the halo model, as in Smith et al. (2018).
    pgg2h = Pgg2h(kSmin, kSmax, galaxy_survey, zarray, n=kvecsize, halo_model_bias=True)

    # Check consistency of k-vectors returned by Pgg1h and Pgg2h
    npt.assert_allclose(ksvector, pgg1h[0])
    npt.assert_allclose(ksvector, pgg2h[0])

    # Total galaxy power spectrum
    Pgg_tot = pgg1h[1] + pgg2h[1]
    _check_project_redshift_axes(
        zarray,
        Pgg1h=pgg1h[1],
        Pgg2h=pgg2h[1],
        total_Pgg=Pgg_tot,
    )

    ks_z_array, short_mode_supported = _integrate_supported_short_modes(
        ksmatrix, zarray, Pgg_tot, cmb_experiment
    )
    _check_project_redshift_axes(
        zarray,
        short_mode_integral=ks_z_array,
        short_mode_support=short_mode_supported,
    )

    ##### Long modes (kL) part #####

    kLmaxmax = np.max(kLmax)  # global cutoff
    kl_space = np.logspace(np.log10(kLmin), np.log10(kLmaxmax), 50)  # kL sampling

    # Galaxy-galaxy and galaxy-velocity power spectra
    pgg1h_kl = Pgg1h(kLmin, kLmaxmax, galaxy_survey, zarray, n=50)
    pgg2h_kl = Pgg2h(kLmin, kLmaxmax, galaxy_survey, zarray, n=50,
                    halo_model_bias=long_mode_halo_model_bias)
    pgv_kl = Pgv2h(kLmin, kLmaxmax, galaxy_survey, zarray, n=50,
                  halo_model_bias=long_mode_halo_model_bias)
    npt.assert_allclose(kl_space, pgg1h_kl[0])
    npt.assert_allclose(kl_space, pgg2h_kl[0])
    npt.assert_allclose(kl_space, pgv_kl[0])
    Pgg_totkl = pgg1h_kl[1] + pgg2h_kl[1]
    Pgv = pgv_kl[1]
    if not np.all(np.isfinite(Pgg_totkl)) or np.any(Pgg_totkl <= 0):
        raise ValueError("long-mode Pgg must be finite and strictly positive")
    if not np.all(np.isfinite(Pgv)):
        raise ValueError("long-mode Pgv must be finite")
    _check_project_redshift_axes(zarray, long_mode_Pgg=Pgg_totkl, long_mode_Pgv=Pgv)

    # Build integrand for long modes
    kl_integrand = kl_space[np.newaxis, :]**2 * Pgv**2 / Pgg_totkl

    # Repeat shape to align with nbins
    kl_integrand_repeated = np.tile(kl_integrand[:, np.newaxis, :], (1, nkbins, 1))

    # Apply cutoff mask for each bin
    mask = kl_space < kLmax[:, np.newaxis]
    masked_array = kl_integrand_repeated * mask[np.newaxis, :, :]

    # Integrate over long modes
    kl_int = simpson(y=masked_array, x=kl_space, axis=2)
    if not np.all(np.isfinite(kl_int)) or np.any(kl_int < 0):
        raise ValueError("long-mode Fisher integral must be finite and non-negative")
    _check_project_redshift_axes(
        zarray,
        long_mode_integrand=kl_integrand,
        repeated_long_mode_integrand=kl_integrand_repeated,
        masked_long_mode_integrand=masked_array,
        long_mode_integral=kl_int,
    )

    #KSZ coefficient
    coeff = KSZ_coeff(bubble_model=bubble_model)
    _check_project_redshift_axes(model_z, ksz_coefficient=coeff)
    if not np.all(np.isfinite(coeff)):
        raise ValueError("bubble-model kSZ coefficient must be finite")
    KSZ_interp = interp1d(model_z, coeff, bounds_error=True)
    KSZ_z = KSZ_interp(zarray)
    _check_project_redshift_axes(zarray, interpolated_ksz_coefficient=KSZ_z)

    # Multiply by KSZ coefficient and cosmological prefactors
    outer_zarray = (KSZ_z**2 * 1/H(zarray))[:, np.newaxis] * kl_int

    ##### Final assembly #####

    # Combine long- and short-mode contributions
    integrand = outer_zarray * ks_z_array
    _check_project_redshift_axes(
        zarray,
        redshift_prefactor=outer_zarray,
        forecast_integrand=integrand,
    )

    # Integrate over redshift
    ks_bins_integrated = np.trapz(integrand, zarray, axis=0)

    # Forecasted error ΔP_ge
    information = galaxy_survey.fsky / (3 * np.pi**2) * -ks_bins_integrated
    if not np.all(np.isfinite(information)) or np.any(information < 0):
        raise ValueError("Delta_Pge Fisher information must be finite and non-negative")
    delta = np.full_like(information, np.inf)
    has_information = information > 0
    delta[has_information] = information[has_information]**(-1/2)

    return ksav, PgeHe1h_plot, PgeHe2h_plot, delta


def coadd_bandpowers(values, errors, axis=None):
    """Return the inverse-variance mean and error, ignoring unsupported modes."""
    values, errors = np.broadcast_arrays(
        np.asarray(values, dtype=float), np.asarray(errors, dtype=float)
    )
    if np.any(np.isnan(errors)) or np.any(errors <= 0):
        raise ValueError("errors must be positive or infinite for unsupported modes")
    supported = np.isfinite(errors)
    if not np.all(np.isfinite(values[supported])):
        raise ValueError("supported bandpowers must be finite")
    weights = np.zeros_like(errors)
    weights[supported] = errors[supported]**-2
    information = np.sum(weights, axis=axis)
    numerator = np.sum(np.where(supported, values, 0.0)*weights, axis=axis)
    mean = np.divide(numerator, information, out=np.full_like(information, np.nan),
                     where=information > 0)
    error = np.divide(1.0, np.sqrt(information), out=np.full_like(information, np.inf),
                      where=information > 0)
    return mean, error


def forecast_bandpowers(survey, cmb, model, zmin, zmax, *, kmin, kmax,
                        nkbins, z_subbins=6, k_subbins=4, nz_samples=9,
                        return_fine=False):
    """Return (k centers, mean 1h, mean 2h, error) in broad k/z bands.

    Signals are evaluated at narrow-bin centers using Delta_Pge; broad bands
    average those signals rather than evaluating only at the broad-bin center.
    Each narrow k bin keeps its own squeezed-limit long-mode cutoff. Increase
    z_subbins and k_subbins to check the numerical convergence of this average.
    """
    if int(z_subbins) != z_subbins or z_subbins < 1:
        raise ValueError("z_subbins must be a positive integer")
    if int(k_subbins) != k_subbins or k_subbins < 1:
        raise ValueError("k_subbins must be a positive integer")
    edges = np.linspace(zmin, zmax, int(z_subbins)+1)
    rows = [Delta_Pge(survey, cmb, model, lo, hi, nzbins=nz_samples,
                     kSmin=kmin, kSmax=kmax, nkbins=nkbins*k_subbins)
            for lo, hi in zip(edges[:-1], edges[1:])]
    one, two, errors = [np.stack([row[i] for row in rows]).reshape(
        z_subbins, nkbins, k_subbins) for i in (1, 2, 3)]
    mean_one, error = coadd_bandpowers(one, errors, axis=(0, 2))
    mean_two, _ = coadd_bandpowers(two, errors, axis=(0, 2))
    k_edges = np.geomspace(kmin, kmax, nkbins+1)
    result = (np.sqrt(k_edges[:-1]*k_edges[1:]), mean_one, mean_two, error)
    if return_fine:
        return result, dict(k=rows[0][0], z=(edges[:-1]+edges[1:])/2,
                            one=one.reshape(z_subbins, -1),
                            two=two.reshape(z_subbins, -1),
                            error=errors.reshape(z_subbins, -1))
    return result
