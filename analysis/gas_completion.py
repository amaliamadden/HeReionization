"""Illustrative, compensated extension of the shape-only halo-gas model.

This is NOT a simulation calibration or a measured diffuse-gas fraction. A
smoothed linear electron field contains the full mean electron budget. Each
resolved halo replaces a smoothed Lagrangian patch of equal mass, so its net
monopole is zero. The electron kernel consequently tends to one and the
galaxy-electron stochastic term tends to zero as k -> 0.

The construction is inspired by compensated halo models (Chen & Afshordi,
2020, arXiv:1912.04872), but the Gaussian smoothing and top-hat subtraction
here are our illustrative prescription, not their simulation-fitted profile.
As in core.gasprofile, gas profiles supply shape only, with cosmic-baryon
mass weights M/rho_m; cooling, neutral gas and stars are not modeled.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.integrate import simpson

ROOT = Path(__file__).resolve().parents[1]
SMOOTHING_RADII_MPC = (0.5, 1.0, 2.0)
FIDUCIAL_RADIUS_MPC = 1.0


def top_hat_window(x):
    """Unit-normalized spherical top hat, including a stable k -> 0 limit."""
    x = np.asarray(x, dtype=float)
    result = np.empty_like(x)
    small = np.abs(x) < 0.05
    x2 = x[small]**2
    result[small] = 1 - x2/10 + x2**2/280 - x2**3/15120
    y = x[~small]
    result[~small] = 3*(np.sin(y)-y*np.cos(y))/y**3
    return result


def compensated_profile(k, mass, profile, rho_m, smoothing_radius):
    """u_e - S(k) W(k R_L); integrates to zero for a normalized profile.

    k, mass, rho_m, and smoothing_radius use the project's internal units.
    Return (compensated profile [mass,k], S[k]).
    """
    k, mass, profile = map(lambda a: np.asarray(a, dtype=float), (k, mass, profile))
    if k.ndim != 1 or mass.ndim != 1 or profile.shape != (len(mass), len(k)):
        raise ValueError('expected k[k], mass[mass], and profile[mass,k]')
    if (not np.all(np.isfinite(k)) or np.any(k < 0) or
            not np.all(np.isfinite(mass)) or np.any(mass <= 0) or
            not np.all(np.isfinite(profile)) or not np.isfinite(rho_m) or rho_m <= 0 or
            not np.isfinite(smoothing_radius) or smoothing_radius < 0):
        raise ValueError('finite physical wavenumbers, masses, density and radius required')
    if np.any(k == 0) and not np.allclose(profile[:, k == 0], 1, rtol=0, atol=1e-12):
        raise ValueError('electron profiles must have unit integral')
    radius = (3*mass/(4*np.pi*rho_m))**(1/3)
    smooth = np.exp(-0.5*(k*smoothing_radius)**2)
    correction = profile - smooth[None, :]*top_hat_window(radius[:, None]*k[None, :])
    correction[:, k == 0] = 0
    return correction, smooth


def spectra(k, z, survey, *, radii_mpc=SMOOTHING_RADII_MPC, radial_samples=500):
    """Return baseline variants in internal volume units, axes [radius,z,k].

    Electron corrections include every halo in the calibrated mass interval,
    independently of the galaxy selection. Only the galaxy occupation and
    one-halo cross term inherit that selection. Galaxy normalization uses the
    same HOD integral as kszfunctions.beta_g. Halo masses are
    virial; the Sorini profile and its mass window use the converted M_200c.
    """
    from core.my_units import Mpc, OmegaM, RhoCrit
    from core.hmf_wrapper import _mass_array, mass_function_interp
    from core.kszfunctions import beta_g, halo_bias, NFW_FT, galaxy_occupation, hod_number_density
    from core.gasprofile import mass_mask_pge, fourier_transform_gas_profile, m200c_from_mvir
    from core.camb_wrapper import Power_Spectra

    k, z, radii = [np.asarray(a, dtype=float) for a in (k, z, radii_mpc)]
    if (k.ndim != 1 or len(k) < 2 or not np.all(np.isfinite(k)) or np.any(k <= 0)
            or np.any(np.diff(k) <= 0)):
        raise ValueError('k must be a positive, increasing 1D logarithmic grid')
    if not np.allclose(k, np.geomspace(k[0], k[-1], len(k)), rtol=1e-10, atol=0):
        raise ValueError('k must be logarithmically spaced for the CAMB wrapper')
    if z.ndim != 1 or not np.all(np.isfinite(z)) or np.any(np.diff(z) >= 0):
        raise ValueError('redshifts must be finite and strictly decreasing')
    if radii.ndim != 1 or not len(radii) or np.any(~np.isfinite(radii)) or np.any(radii < 0):
        raise ValueError('radii must be finite and nonnegative')
    if int(radial_samples) != radial_samples or radial_samples < 16:
        raise ValueError('at least 16 radial quadrature samples required')
    survey.validate_redshifts(z)
    mass = np.asarray(_mass_array)
    rho_m = OmegaM*RhoCrit
    dn = mass_function_interp(z)
    bias = halo_bias(z, mass)
    galaxy_kernel = beta_g(z, k, survey)
    grid, linear = Power_Spectra().lin_spec(z, k[0], k[-1], n=len(k))
    np.testing.assert_allclose(grid, k, rtol=1e-12, atol=0)
    shape = (len(radii), len(z), len(k))
    one, two, electron = [np.empty(shape) for _ in range(3)]
    halo_mass_fraction, halo_bias_weight = [], []
    model_ng = []
    for iz, redshift in enumerate(z):
        thr = float(survey.log10_mstellar_thr(redshift))
        ng = float(hod_number_density(np.array([redshift]), survey)[0])
        if not np.isfinite(ng) or ng <= 0:
            raise ValueError('HOD galaxy number density must be finite and positive')
        model_ng.append(ng)
        # Never extrapolate the Sorini fit beyond its calibrated M_200c interval.
        m200 = m200c_from_mvir(mass, redshift)
        resolved = mass_mask_pge(m200)
        m = mass[resolved]
        ug = NFW_FT(k, m, redshift)[0]
        ue = np.asarray(fourier_transform_gas_profile(k, m200[resolved], redshift, n_r=radial_samples))
        mass_weight = dn[iz, resolved]*m/rho_m
        halo_mass_fraction.append(simpson(mass_weight, x=m))
        halo_bias_weight.append(simpson(mass_weight*bias[iz, resolved], x=m))
        for ir, radius in enumerate(radii):
            correction, smooth = compensated_profile(k, m, ue, rho_m, radius*Mpc)
            electron[ir, iz] = smooth + simpson(
                (mass_weight*bias[iz, resolved])[:, None]*correction, x=m, axis=0)
            # Centrals sit at the halo centre and satellites follow the NFW
            # profile; the gas correction exists only for resolved halos.
            integrand = (mass_weight/ng)[:, None]*galaxy_occupation(m, redshift, thr, ug)*correction
            one[ir, iz] = simpson(integrand, x=m, axis=0)
            two[ir, iz] = galaxy_kernel[iz]*electron[ir, iz]*linear[iz]
    return dict(k=k, z=z, radii_mpc=radii, one=one, two=two, total=one+two,
                electron_kernel=electron, galaxy_kernel=galaxy_kernel, linear=linear,
                resolved_mass_fraction=np.array(halo_mass_fraction),
                resolved_bias_weight=np.array(halo_bias_weight), model_ng=np.array(model_ng))


def cached_spectra(k, z, survey, *, radii_mpc=SMOOTHING_RADII_MPC, radial_samples=500):
    """Cache only against actual numerical inputs and all scientific sources."""
    digest = hashlib.sha256()
    options = dict(schema=1, radii_mpc=list(radii_mpc), radial_samples=radial_samples)
    digest.update(json.dumps(options, sort_keys=True).encode())
    for a in (k, z, survey.zarray, survey.ngarray, survey.bgarray, survey.mginterplist):
        a = np.ascontiguousarray(a, dtype=float)
        digest.update(str(a.shape).encode()); digest.update(a.tobytes())
    for p in [Path(__file__), *sorted((ROOT/'core').glob('*.py'))]:
        digest.update(str(p.relative_to(ROOT)).encode()); digest.update(p.read_bytes())
    signature = digest.hexdigest()
    path = ROOT/'output/gas_completion/cache'/f'gas_{signature[:24]}.npz'
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            return dict(saved)
    result = spectra(k, z, survey, radii_mpc=radii_mpc, radial_samples=radial_samples)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **result)
    return result


def coadded_spectra(k, z, error, survey, *, k_group=1):
    """Average variants using the data weights, with ascending input redshifts.

    All dimensional inputs/outputs use internal units. The fine curves average
    over redshift only; band curves also combine k_group adjacent k bins.
    """
    from analysis.pge_bandpowers import coadd_bandpowers

    k, z, error = map(np.asarray, (k, z, error))
    if z.ndim != 1 or np.any(np.diff(z) <= 0) or error.shape != (len(z), len(k)):
        raise ValueError('expected ascending z and errors shaped [z,k]')
    if int(k_group) != k_group or k_group < 1 or len(k) % k_group:
        raise ValueError('k_group must be a positive divisor of the k grid length')
    result = cached_spectra(k, z[::-1], survey)
    curves = result['total'][:, ::-1]
    fine = np.stack([coadd_bandpowers(curve, error, axis=0)[0] for curve in curves])
    shape = (len(z), len(k)//k_group, k_group)
    bands = [coadd_bandpowers(curve.reshape(shape), error.reshape(shape), axis=(0, 2))
             for curve in curves]
    return dict(fine=fine, bands=np.stack([b[0] for b in bands]),
                error=bands[0][1], radii_mpc=result['radii_mpc'],
                fiducial_index=int(np.flatnonzero(result['radii_mpc']==FIDUCIAL_RADIUS_MPC)[0]))
