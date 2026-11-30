"""
Gas Density Profile Reproduction
Based on arXiv:2409.05815 - Sorini et al. 2024

This code reproduces gas density profiles from the Simba simulations
as a function of redshift (z), halo mass (M), and radius (r).

"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

from core.preamble import *
from core.my_units import *
from scipy.interpolate import RegularGridInterpolator
from core.camb_wrapper import *
from core. hmf_wrapper import *
from core.hmf_wrapper import _mass_array
from core.surveyclass import *
from core.kszfunctions import *
from copy import deepcopy
from core.redshift_ordering import redshift_axis_signature, redshift_axis_signatures

_mass_array = deepcopy(_mass_array)


def _sign_vector_redshift_result(name, z, values):
    """Sign outputs whose leading axis is a one-dimensional redshift input."""

    redshifts = np.asarray(z, dtype=float)
    result = np.asarray(values)
    if redshifts.ndim == 1 and result.ndim > 0 and result.shape[0] == redshifts.size:
        redshift_axis_signature(result, redshifts, name=name)
    return values

def critical_density(z):
    """
    Critical density at redshift z
    """
    rho_c = (3 * H(z)**2) / (8 * np.pi * GN)
    return _sign_vector_redshift_result("critical_density", z, rho_c)

def r200c(M200c, z):
    """
    Comoving R_200c in project length units for a mass in project mass units.

    The physical radius obeys M200c = (4π/3) * 200 * ρ_c(z) * R_phys^3.
    Return (1+z) * R_phys; divide by Mpc for a numeric radius in comoving Mpc.
    """
    rho_c = critical_density(z)
    R = (3.0 * M200c / (4.0 * np.pi * 200.0 * rho_c)) ** (1.0 / 3.0)
    R_com = R * (1.0 + z)  # Convert to comoving project length units.
    return _sign_vector_redshift_result("r200c", z, R_com)


# ---------------------------------------------------------------------
# Simba-50 polynomial fits for η0(M), β(M)  (Table 2 of Sorini+24)
#   η0(M) = sum_i η0_i [log10(M / Mref)]^i
#   β(M)  = sum_i β_i  [log10(M / Mref)]^i
#
# Mref = 10^12.5 Msun
# Only Simba-50 column is encoded here.
# ---------------------------------------------------------------------

MREF = 10.0**(12.5)*MSolar  # Msun
# Mass range of the Sorini et al. (2024) fits; they exclude M200c > 1e14 Msun.
SORINI_LOGM_MIN = 11.0
SORINI_LOGM_MAX = 14.0


def m200c_from_mvir(Mvir, z, A=7.85, alpha=-0.081, beta=-0.71):
    """Convert virial masses to M_200c for an NFW halo.

    The halo model's masses use the hmf ``SOVirial`` definition, while the
    Sorini fits are written in terms of M_200c and R_200c.  The conversion
    uses the same Duffy et al. (2008) virial concentration as
    ``kszfunctions.NFW_FT``.
    """
    Mvir = np.asarray(Mvir, dtype=float)
    concentration = A * (Mvir / (2e12 * h**(-1) * MSolar))**alpha * (1 + z)**beta
    delta_vir = virial_overdensity_crit(z)

    def enclosed(x):
        return np.log1p(x) - x / (1 + x)

    def mean_overdensity(x):
        return delta_vir * enclosed(x) / enclosed(concentration) * (concentration / x)**3

    # Mean enclosed overdensity decreases outward; bisect for 200 critical.
    low = np.full_like(concentration, 1e-3) * concentration
    high = 10.0 * concentration
    for _ in range(80):
        middle = 0.5 * (low + high)
        inside = mean_overdensity(middle) > 200.0
        low = np.where(inside, middle, low)
        high = np.where(inside, high, middle)
    x200 = 0.5 * (low + high)
    return Mvir * enclosed(x200) / enclosed(concentration)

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


def validate_sorini_mass_range(M200c):
    logm = np.log10(np.asarray(M200c, dtype=float) / MSolar)
    if np.any((logm < SORINI_LOGM_MIN) | (logm > SORINI_LOGM_MAX)):
        raise ValueError(
            "Sorini Simba-50 fit valid only for "
            f"{SORINI_LOGM_MIN:.1f} <= log10(M200c/MSolar) <= {SORINI_LOGM_MAX:.1f}; "
            f"got range [{np.nanmin(logm):.3f}, {np.nanmax(logm):.3f}]"
        )

def eta0_simba50(M200c):
    """
    Present-day slope η0(M) for Simba-50.
    M200c is in project mass units, e.g. 1e12 * MSolar.
    """
    validate_sorini_mass_range(M200c)
    x = np.log10(M200c / MREF)
    return poly_eval(ETA0_COEFFS, x)

def beta_simba50(M200c):
    """
    Redshift-evolution exponent β(M) for Simba-50.
    M200c is in project mass units, e.g. 1e12 * MSolar.
    """
    validate_sorini_mass_range(M200c)
    x = np.log10(M200c / MREF)
    return poly_eval(BETA_COEFFS, x)

def eta_simba50(M200c, z):
    eta0 = eta0_simba50(M200c)
    beta = beta_simba50(M200c)
    result = eta0 * (1+z)**beta
    return _sign_vector_redshift_result("eta_simba50", z, result)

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
    validate_sorini_mass_range(M200c)
    x = np.log10(M200c / MREF)
    return poly_eval(LOGA0_COEFFS, x)


def alpha_simba50(M200c):
    """
    Power-law index α(M) controlling redshift evolution of the normalisation:

        log A(M,z) = log A0(M) + α(M) * log10(1 + z)
    """
    validate_sorini_mass_range(M200c)
    x = np.log10(M200c / MREF)
    return poly_eval(ALPHA_COEFFS, x)


def gas_density_profile(r, M200c, z):
    """
    Comoving gas density profile ρ_gas(r | M,z)
    using the Sorini+24 fit (Simba-50).

    Parameters
    ----------
    r : float or array
        Comoving radius in project length units, with the same convention as r200c.
    M200c : float or array
        Halo mass in project mass units, e.g. 1e12 * MSolar.
    z : float
        Redshift.

    Returns
    -------
    rho : float or array
        Comoving gas density in project mass per project length cubed.
        The physical critical-density normalization is divided by (1+z)^3.
    """
    scalar_input = np.asarray(r).ndim == 0
    r = np.atleast_1d(r).astype(float)
    R = r200c(M200c, z)
    eta = eta_simba50(M200c, z)

    # Normalisation at R200c:
    logA0 = logA0_simba50(M200c)
    alpha = alpha_simba50(M200c)
    logA = logA0 + alpha * np.log10(1.0 + z)  # eq. (5)
    rho_R = critical_density(z) * (1+z)**(-3) * 10.0**logA

    rho = rho_R * (r / R) ** (-eta)
    if scalar_input:
        return float(np.ravel(rho)[0])
    return rho


def fourier_transform_gas_profile(k, M_200c, z, r_max_factor=1.0, n_r=500):
    """
    Calculate the Fourier transform of the gas density profile (vectorized)

    u(k|m,z) = [∫ dr 4πr² ρ(r) sin(kr)/(kr)] / [∫ dr 4πr² ρ(r)]

    The transform intentionally retains only the fitted Sorini profile shape.
    Its fitted amplitude cancels between numerator and denominator.

    Parameters:
    -----------
    k : float or array, shape (n_k,)
        Comoving wavenumber in inverse project length units, e.g. 0.1 / Mpc.
    M_200c : float or array, shape (n_m,)
        Halo mass(es) in project mass units, e.g. 1e12 * MSolar.
    z : float
        Redshift
    r_max_factor : float, optional
        Maximum radius as fraction of R_200c (default: 1.0)
    n_r : int, optional
        Number of radial points for integration (default: 500)

    Returns:
    --------
    u_k : scalar or array
        Dimensionless Fourier transform normalized by the fitted gas mass
        enclosed over 0.05--``r_max_factor`` times R_200c.
        A scalar is returned when both input axes have one element, including
        two length-one arrays. If only the mass axis has one element, the
        shape is (n_k,); if only the wavenumber axis has one element, the shape
        is (n_m,). Otherwise the shape is (n_m, n_k).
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

    # Squeeze each axis with one element; return a scalar when both have one.
    if n_m == 1 and n_k == 1:
        return u_k[0, 0]
    elif n_m == 1:
        return u_k[0, :]
    elif n_k == 1:
        return u_k[:, 0]
    return u_k

def baryon_mass_in_halo(M_200c, z, R_eff=1.0):
    """
    Compute M_e(M_200c, z) by integrating the gas density profile:
        M_e = ∫ 4π r^2 ρ_gas(r, M_200c, z) dr
    from 0.05 * R_200c to R_eff * R_200c.
    """
    # Standard R_200c definition
    R_200c = r200c(M_200c,z)

    def integrand(r):
        # Integrate the fitted comoving gas density.
        rho_gas = gas_density_profile(r, M_200c, z)
        return 4.0 * np.pi * r**2 * rho_gas

    r_min = 0.05 * R_200c
    r_max = max(R_eff, 0.05) * R_200c
    integrated_mass, _ = quad(integrand, r_min, r_max)
    return integrated_mass


def verify_gas_density_normalization(M_200c, z, R_eff=1.0):
    """
    Summarize the enclosed gas mass in the fitted radial range.

    Returns:
    --------
    integrated_mass : float
        Gas mass enclosed between 0.05 R_200c and R_eff R_200c.
    enclosed_fraction : float
        Integrated mass divided by M_200c.
    fraction_of_cosmic : float
        Enclosed_fraction divided by the cosmic baryon fraction OmegaB/OmegaM.
    """
    integrated_mass = baryon_mass_in_halo(M_200c, z, R_eff=R_eff)
    enclosed_fraction = integrated_mass / M_200c
    cosmic_baryon_fraction = OmegaB / OmegaM
    fraction_of_cosmic = enclosed_fraction / cosmic_baryon_fraction

    print(f"Integrated gas mass (0.05-{R_eff:.2f} R_200c): {integrated_mass/MSolar:.3e} M_sun")
    print(f"Enclosed mass fraction Mb/M_200c: {enclosed_fraction:.4%}")
    print(f"Fraction of cosmic baryon fraction: {fraction_of_cosmic:.4%}")

    return integrated_mass, enclosed_fraction, fraction_of_cosmic


def plot_single_profile(M_200c=1e12*MSolar, z=4.0):
    """
    Plot a single gas density profile for a valid Sorini-fit halo mass.
    """
    R_200c = r200c(M_200c, z)

    # Restrict the plot to the fitted radial interval used elsewhere.
    r_over_R = np.logspace(np.log10(0.05), 0, 100)
    r = r_over_R * R_200c

    rho_gas = gas_density_profile(r, M_200c, z)

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.loglog(
        r_over_R,
        rho_gas * kpc**3 * (1 + z)**3 / MSolar,
        "b-",
        linewidth=2.5,
        label=f"M_200c = {M_200c/MSolar:.2e} M_sun, z = {z:.1f}",
    )

    ax.set_xlabel("r / R_200c", fontsize=14)
    ax.set_ylabel("rho_gas [M_sun/ckpc^3]", fontsize=14)
    ax.set_title(
        f"Gas Density Profile\n(R_200c = {R_200c/Mpc:.3f} Mpc)",
        fontsize=14,
        fontweight="bold",
    )
    ax.grid(True, alpha=0.3, which="both")
    ax.legend(fontsize=11)
    ax.axvline(0.05, color="gray", linestyle=":", alpha=0.5, label="Fitting range")
    ax.axvline(1.0, color="gray", linestyle=":", alpha=0.5)

    plt.tight_layout()
    return fig


def mass_mask_sorini(m, logM_min=SORINI_LOGM_MIN, logM_max=SORINI_LOGM_MAX):
    logm = np.log10(m / MSolar)
    return (logm >= logM_min) & (logm <= logM_max)


PGE_M200C_MIN = 5.0e11 * MSolar
PGE_M200C_MAX = 1.0e14 * MSolar


def mass_mask_pge(m, m_min=PGE_M200C_MIN, m_max=PGE_M200C_MAX):
    m = np.asarray(m)
    return (m >= m_min) & (m <= m_max)



def Pge1h(kmin, kmax, experiment, zarray, n=100):
    """
    Calculate the shape-only 1-halo galaxy--electron cross spectrum.

    The Sorini fit supplies the normalized gas-profile shape ``u_b``.  The
    halo weight is total mass and the mean normalization is ``OmegaM*RhoCrit``;
    consequently the fitted gas-density amplitude is not used as a retained-
    gas fraction in this model.
    """
    zarray = np.sort(np.atleast_1d(np.asarray(zarray, dtype=float)))[::-1]
    redshift_axis_signatures(
        zarray,
        convention="earliest_first",
        requested_redshifts=np.empty(zarray.size),
    )
    kspace = np.logspace(np.log10(kmin), np.log10(kmax), n)
    m = deepcopy(_mass_array)                       # halo masses
    dndm = mass_function_interp(zarray)            # shape: (len(zarray), len(m))
    thresholds = experiment.log10_mstellar_thr(zarray)   # HOD stellar-mass threshold
    redshift_axis_signatures(
        zarray,
        convention="earliest_first",
        mass_function=dndm,
        stellar_mass_threshold=thresholds,
    )

    Pge1h = []
    for i, z in enumerate(zarray):
        m200 = m200c_from_mvir(m, z)
        mask = mass_mask_pge(m200)
        m_slice = m[mask]

        dndm_slice = dndm[i, mask]

        # effective ng consistent with this cut:
        ng_eff = experiment.ng(z)

        U_g = NFW_FT(kspace, m_slice, z)[0]
        u_b = fourier_transform_gas_profile(kspace, m200[mask], z)

        integrand = dndm_slice[:, None] * m_slice[:, None] * galaxy_occupation(m_slice, z, thresholds[i], U_g) * u_b
        integral_i = simpson(integrand, x=m_slice, axis=0)
        Pge1h_i = integral_i / (ng_eff * OmegaM*RhoCrit)
        Pge1h.append(Pge1h_i)

    Pge1h_result = np.array(Pge1h)  # shape: (len(zarray), len(kspace))
    redshift_axis_signatures(
        zarray,
        convention="earliest_first",
        Pge1h=Pge1h_result,
    )

    return kspace, Pge1h_result




def Pge2h(kmin, kmax, experiment, zarray, n=100):
    """
    2-halo term, beta_g(k) * beta_e(k) * P_lin(k).

    ``beta_g`` is the galaxy kernel of ``kszfunctions.beta_g``.  ``beta_e``
    integrates the Sorini profiles over the P_ge halo-mass window and assigns
    the remaining bias-weighted electrons the profile of the lowest-mass halo
    in the window (Mead et al. 2020, Eq. A.8), so that beta_e(k -> 0) = 1.
    """

    zarray = np.atleast_1d(np.asarray(zarray, dtype=float))
    zarray = np.sort(zarray)[::-1]
    redshift_axis_signatures(
        zarray,
        convention="earliest_first",
        requested_redshifts=np.empty(zarray.size),
    )

    kspace, P_lin = ps.lin_spec(zarray, kmin, kmax, n=n)
    m = deepcopy(_mass_array)

    dndm = mass_function_interp(zarray)
    bias = halo_bias(zarray, m)

    ng = experiment.ng(zarray)
    thresholds = experiment.log10_mstellar_thr(zarray)
    redshift_axis_signatures(
        zarray,
        convention="earliest_first",
        linear_power=P_lin,
        mass_function=dndm,
        halo_bias=bias,
        galaxy_density=ng,
        stellar_mass_threshold=thresholds,
    )

    # Galaxy term: the same kernel as the reionization spectra, over all halos.
    integral_g = beta_g(zarray, kspace, experiment)
    integral_e = []

    for i, z in enumerate(zarray):
        # Apply the configured PGE_M200C_MIN/MAX window after converting
        # virial masses to M200c.
        m200 = m200c_from_mvir(m, z)
        eligible = mass_mask_pge(m200)
        m_slice = m[eligible]

        if m_slice.size < 2:
            # not enough points to integrate -> zeros
            integral_e.append(np.zeros_like(kspace))
            continue

        # Electron/gas term
        u_e = fourier_transform_gas_profile(kspace, m200[eligible], z)
        weight_e = dndm[i, eligible] * bias[i, eligible] * m_slice / (OmegaM * RhoCrit)
        resolved = simpson(y=weight_e[:, np.newaxis] * u_e, x=m_slice, axis=0)
        # Electrons outside the mass window follow the lowest-mass profile.
        missing = 1.0 - simpson(y=weight_e, x=m_slice)
        integral_e.append(resolved + missing * u_e[0])

    integral_e = np.array(integral_e)

    Pge2h_result = P_lin * integral_g * integral_e
    redshift_axis_signatures(
        zarray,
        convention="earliest_first",
        galaxy_integral=integral_g,
        electron_integral=integral_e,
        Pge2h=Pge2h_result,
    )

    return kspace, Pge2h_result


SORINI_GAS_MODEL = "Sorini halo gas: Pge1h + Pge2h"


def gas_spectra(k, z, survey):
    """Return one, two and total spectra with axes [redshift, wavenumber]."""
    k, z = np.asarray(k, dtype=float), np.asarray(z, dtype=float)
    if (k.ndim != 1 or len(k) < 2 or not np.all(np.isfinite(k))
            or np.any(k <= 0) or np.any(np.diff(k) <= 0)
            or not np.allclose(k, np.geomspace(k[0], k[-1], len(k)), rtol=1e-10, atol=0)):
        raise ValueError("k must be a positive, increasing logarithmic grid")
    if (z.ndim != 1 or not len(z) or not np.all(np.isfinite(z))
            or np.any(np.diff(z) >= 0)):
        raise ValueError("redshifts must be finite and strictly decreasing")
    survey.validate_redshifts(z)
    k1, one = Pge1h(k[0], k[-1], survey, z, n=len(k))
    k2, two = Pge2h(k[0], k[-1], survey, z, n=len(k))
    np.testing.assert_allclose(k1, k, rtol=1e-12, atol=0)
    np.testing.assert_allclose(k2, k, rtol=1e-12, atol=0)
    if one.shape != (len(z), len(k)) or two.shape != one.shape:
        raise ValueError("unexpected gas-spectrum shape")
    if not np.all(np.isfinite(one)) or not np.all(np.isfinite(two)):
        raise ValueError("gas spectra must be finite")
    return dict(k=k, z=z, one=one, two=two, total=one+two)


def cached_gas_spectra(k, z, survey):
    """Cache the original spectra against numerical inputs and source files."""
    import hashlib
    from pathlib import Path

    ROOT = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256(SORINI_GAS_MODEL.encode())
    for a in (k, z, survey.zarray, survey.ngarray, survey.bgarray, survey.mginterplist):
        a = np.ascontiguousarray(a, dtype=float)
        digest.update(str(a.shape).encode())
        digest.update(a.tobytes())
    for p in sorted((ROOT/'core').glob('*.py')):
        digest.update(str(p.relative_to(ROOT)).encode())
        digest.update(p.read_bytes())
    path = ROOT/'output/cache/sorini_gas'/f'gas_{digest.hexdigest()[:24]}.npz'
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            return dict(saved)
    result = gas_spectra(k, z, survey)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **result)
    return result


def coadded_gas_spectra(k, z, error, survey, *, k_group=1):
    """Coadd the gas spectrum using the data weights; input z is ascending."""
    from core.kszfunctions import coadd_bandpowers

    k, z, error = map(np.asarray, (k, z, error))
    if z.ndim != 1 or np.any(np.diff(z) <= 0) or error.shape != (len(z), len(k)):
        raise ValueError("expected ascending z and errors shaped [z,k]")
    if int(k_group) != k_group or k_group < 1 or len(k) % k_group:
        raise ValueError("k_group must be a positive divisor of the k grid length")
    result = cached_gas_spectra(k, z[::-1], survey)
    shape = (len(z), len(k)//k_group, k_group)
    output = {}
    for name in ('one', 'two', 'total'):
        curve = result[name][::-1]
        fine, _ = coadd_bandpowers(curve, error, axis=0)
        bands, uncertainty = coadd_bandpowers(curve.reshape(shape), error.reshape(shape), axis=(0, 2))
        output['fine' if name == 'total' else 'fine_'+name] = fine
        output['bands' if name == 'total' else 'bands_'+name] = bands
    return dict(output, error=uncertainty)
