import sys
import os

#parent directory
sys.path.insert(0, os.path.abspath('..'))

from core.preamble import *
from core.my_units import *
from scipy.interpolate import RegularGridInterpolator
from core.camb_wrapper import *
from core. hmf_wrapper import *
from core.hmf_wrapper import _mass_array, _dndlog10m_arrays
from core.redshift_ordering import (
    redshift_axis_signature,
    redshift_axis_signatures,
)

_mass_array = deepcopy(_mass_array)
_dndlog10m_arrays = deepcopy(_dndlog10m_arrays)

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
    for attr in ("zarray", "ngarray", "bgarray", "mginterplist"):
        if hasattr(experiment, attr):
            arr = np.ascontiguousarray(np.atleast_1d(np.asarray(getattr(experiment, attr), dtype=float)))
            key.append((attr, arr.shape, arr.dtype.str, arr.tobytes()))
    return tuple(key)
    
#### NFW PROFILE ####

def _spherical_sinc(x):
    """Return sin(x) / x, including its continuous value at x = 0."""
    return np.sinc(np.asarray(x) / np.pi)

#position space NFW density profile
def NFW_rho_r(r, m, z, A=7.85, alpha = -0.081, beta = -0.71, Delta_c=200):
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
    Delta_c : float
    Overdensity definition for virial mass (usually 200).


Returns
-------
rho(r) : array_like
NFW density at radius r.
"""
    rho_c =  3 * H(z)**2 / (8 * np.pi * GN)
    r_vir = (m / (200 * rho_c * 4/3 * np.pi))**(1/3)
    c_m = A * (m / (2*10**(12)*h**(-1)*MSolar))**alpha * (1+z)**beta
    rs = r_vir / c_m
    delta_c = Delta_c / 3 * c_m**3 / (np.log(1+c_m)-c_m/(1+c_m))
    rho_s = delta_c * rho_c
    return rho_s / ((r/rs)*(1+r/rs)**2)


#fourier transform of NFW profile
def NFW_FT(k_vals, m, z, A=7.85, alpha = -0.081, beta = -0.71, Delta_c=200):
    """Spherical Fourier transform of the NFW profile.


    Computes u(k|m,z) = (1/M) ∫ d^3r e^{i k·r} rho_NFW(r|m,z),
    using the spherical (angle-averaged) transform with sinc(kr) = sin(kr)/(kr),
    and Simpson integration over radius for each (m, z, k).


    Shape conventions
    -----------------
    - k_vals : (Nk,), comoving wavenumbers
    - m : (Nm,) (will be broadcast to (1, Nm) internally)
    - z : (Nz,) (at least 1D)


    Returns
    -------
    u_k : ndarray of shape (Nz, 1, Nm, Nk) collapsed along integration axis ->
    effectively (Nz, Nm, Nk) after broadcasting. Here we return
    with the axes consistent with the construction below.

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
    rho_c = (3 * H(z)**2 / (8 * np.pi * GN))[:, np.newaxis]
    r_vir = (m / (200 * rho_c * 4/3 * np.pi))**(1/3)
    c_m = A * (m / (2*10**(12)*h**(-1)*MSolar))**alpha * (1+z[:,np.newaxis])**beta
    rs = (r_vir / c_m)[:, :, np.newaxis, np.newaxis]
    delta_c = Delta_c / 3 * c_m**3 / (np.log(1+c_m)-c_m/(1+c_m))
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
SHETH_TORMEN_A = 0.75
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

#beta_galaxy, becomes galaxy bias as k->0
#axes are (z,m,k)
def beta_g(zarray, kspace, experiment):
    zarray = np.atleast_1d(np.asarray(zarray, dtype=float))
    _check_project_redshift_axes(zarray, requested_redshifts=np.empty(zarray.size))
    kspace = np.atleast_1d(np.asarray(kspace, dtype=float))
    cache_key = (_array_cache_key(zarray), _array_cache_key(kspace), _survey_cache_key(experiment))
    if cache_key in _BETA_G_CACHE:
        return _BETA_G_CACHE[cache_key].copy()

    Mg = experiment.Mg(zarray)
    m = _mass_array
    i_array = find_closest_index(Mg, m)
    dndm = mass_function_interp(zarray)
    
    num_redshifts = len(zarray)

    for z_index in range(num_redshifts):
        i_value = i_array[z_index]
        # Set the first i entries of dndm_matrix and marray to 0
        dndm[z_index,:i_value-1] = 0
    
    b = halo_bias(zarray, m)
    NFW = NFW_FT(kspace, m, zarray)

    b = b[:,:,np.newaxis]
    dndm = dndm[:,:,np.newaxis]
    Mg = Mg[:,np.newaxis,np.newaxis]

    integral2 = simpson(y=dndm*m[np.newaxis,:,np.newaxis]/Mg, x=m, axis=1)
    integral1 = simpson(y=dndm*m[np.newaxis,:,np.newaxis]/Mg * b * NFW, x=m, axis=1)
    result = (integral1/integral2)
    _check_project_redshift_axes(
        zarray,
        mass_threshold_index=i_array,
        characteristic_mass=Mg,
        mass_function=dndm,
        halo_bias=b,
        nfw_transform=NFW,
        unbiased_mass_integral=integral2,
        biased_mass_integral=integral1,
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
    Mg = experiment.Mg(zarray)
    i_array = find_closest_index(Mg, m)

    integral = []
    for i,z in enumerate(zarray):
        j = i_array[i]
        # The continuous HOD specifies the Poisson mean occupation.  Its
        # second factorial moment is <N_g(N_g-1)> = <N_g>^2.
        integrand1 = dndm[i,j:] * (m[j:] / m[j])**2
        integrand2 = NFW_FT(kspace, m[j:], z)[0]
        integral.append(simpson(y=integrand1[:, np.newaxis]*integrand2**2, x=m[j:], axis=0))
        
    integral = np.array(integral)
    Pgg1h = ((ng[:,np.newaxis]**-2 * integral+1/ng[:,np.newaxis]))
    _check_project_redshift_axes(
        zarray,
        mass_function=dndm,
        galaxy_density=ng,
        characteristic_mass=Mg,
        mass_threshold_index=i_array,
        mass_integral=integral,
        Pgg1h=Pgg1h,
    )

    _PGG1H_CACHE[cache_key] = (kspace, Pgg1h)
    return kspace.copy(), Pgg1h.copy()


#Pgg 2-halo:
def Pgg2h(kmin, kmax, experiment, zarray, bv=1, n=100):

    zarray = np.sort(np.atleast_1d(np.asarray(zarray, dtype=float)))[::-1]
    _check_project_redshift_axes(zarray, requested_redshifts=np.empty(zarray.size))
    cache_key = (
        float(kmin),
        float(kmax),
        float(bv),
        int(n),
        _array_cache_key(zarray),
        _survey_cache_key(experiment),
    )
    if cache_key in _PGG2H_CACHE:
        cached_karray, cached_pgg = _PGG2H_CACHE[cache_key]
        return cached_karray.copy(), cached_pgg.copy()

    #Linear spectra
    karray, parray = ps.lin_spec(zarray, kmin, kmax, n=n)

    bg = experiment.bg(zarray)

    Pgg2h = (bg**2)[:, np.newaxis] * parray
    _check_project_redshift_axes(
        zarray,
        linear_power=parray,
        galaxy_bias=bg,
        Pgg2h=Pgg2h,
    )

    _PGG2H_CACHE[cache_key] = (karray, Pgg2h)
    return karray.copy(), Pgg2h.copy()


#Pgv
def Pgv2h(kmin, kmax, experiment, zarray, bv=1, n=100):

    zarray = np.sort(np.atleast_1d(np.asarray(zarray, dtype=float)))[::-1]
    _check_project_redshift_axes(zarray, requested_redshifts=np.empty(zarray.size))
    cache_key = (
        float(kmin),
        float(kmax),
        float(bv),
        int(n),
        _array_cache_key(zarray),
        _survey_cache_key(experiment),
    )
    if cache_key in _PGV2H_CACHE:
        cached_karray, cached_pgv = _PGV2H_CACHE[cache_key]
        return cached_karray.copy(), cached_pgv.copy()

    karray, parray = ps.lin_spec(zarray, kmin, kmax, n=n)
    f = ps.f(zarray, kmin, kmax)
    Hubble = H(zarray)
    bg = experiment.bg(zarray)
    # Simplified real-space forecast: angular RSD and photo-z effects are
    # intentionally omitted, consistently with the isotropic Fisher integral.
    Pgv = (
        bv
        * (
            1 / (1 + zarray[:, np.newaxis])
            * (f[:, np.newaxis] * Hubble[:, np.newaxis])
            / karray[np.newaxis, :]
        )
        * bg[:, np.newaxis]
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


def SNR(galaxy_survey, cmb_experiment, bubble_model, nbins=7, 
        kSmin=10**(-2)*Mpc**(-1), kSmax=3*Mpc**(-1), logbins=True):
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
        Number of kS bins (short modes). Default is 7.
    kSmin : float, optional
        Minimum short mode wavenumber. Default is 1e-2 Mpc^-1.
    kSmax : float, optional
        Maximum short mode wavenumber. Default is 3 Mpc^-1.
    logbins : bool, optional
        Must be True: the current halo-spectrum helpers return logarithmic k grids.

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
    nz = len(zarray)  # number of valid redshifts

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
    pgg2h = Pgg2h(kSmin, kSmax, galaxy_survey, zarray, n=kvecsize)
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
    pgg2h_kl = Pgg2h(kLmin, kLmaxmax, galaxy_survey, zarray, n=50)
    pgv_kl = Pgv2h(kLmin, kLmaxmax, galaxy_survey, zarray, n=50)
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
              compute_pge=True):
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
    nbins : int, optional
        Number of kS bins (short modes). Default is 7.
    kSmin : float, optional
        Minimum short mode wavenumber. Default is 1e-2 Mpc^-1.
    kSmax : float, optional
        Maximum short mode wavenumber. Default is 3 Mpc^-1.
    logbins : bool, optional
        Must be True: the current halo-spectrum helpers return logarithmic k grids.
    compute_pge : bool, optional
        If False, skip the expensive P_ge signal calculation and return None
        for the 1-halo and 2-halo P_ge arrays. The error bars are still computed.

    Returns
    -------
    ksav : array
        Average kS values for each bin.
    PgeHe : array
        Galaxy–electron cross power spectrum values.
    delta : array
        Forecasted error bars ΔP_ge for each bin.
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
    pgg2h = Pgg2h(kSmin, kSmax, galaxy_survey, zarray, n=kvecsize)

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
    pgg2h_kl = Pgg2h(kLmin, kLmaxmax, galaxy_survey, zarray, n=50)
    pgv_kl = Pgv2h(kLmin, kLmaxmax, galaxy_survey, zarray, n=50)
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
