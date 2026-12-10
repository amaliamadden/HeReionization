"""Prepare real-space spectra for the shared photo-z and long-mode RSD integral.

The linear Kaiser response applies to both clustered long-mode halo terms,
while Poisson noise and the nearly transverse short mode are unchanged.
Cached inputs record their complete numerical grids.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from forecasts.aso_goal_forecasts import digest, source_provenance
from forecasts.photoz_forecast import joint_mode_integral


def _array_identity(value):
    array = np.ascontiguousarray(np.asarray(value, dtype=float))
    return dict(shape=list(array.shape), dtype=array.dtype.str,
                sha256=hashlib.sha256(array.tobytes()).hexdigest())


def covariance(z, bins, pgg_short, survey, cache_path, legacy=None):
    """Return the covariance keyword arguments for ``joint_mode_integral``.

    ``z`` must be in the repository's decreasing-redshift order. ``legacy``
    may supply the validated VRO ``kl``, ``pgg_long``, ``pgv``, and ``shot``
    arrays, which are preserved exactly. Otherwise those arrays are computed
    with the survey's adopted long-mode bias convention. The explicit
    coherent spectrum always uses that same convention.
    """
    from core import kszfunctions as ksz
    from core.my_units import Mpc

    z, bins, pgg_short = (np.asarray(v, dtype=float)
                         for v in (z, bins, pgg_short))
    if z.ndim != 1 or not np.all(np.isfinite(z)) or np.any(np.diff(z) >= 0):
        raise ValueError('z must be finite and strictly decreasing')
    if (bins.ndim != 2 or not bins.size or not np.all(np.isfinite(bins))
            or np.any(bins <= 0) or np.any(np.diff(bins, axis=1) <= 0)):
        raise ValueError('bins must contain positive increasing k samples')
    expected_short = (len(z), len(np.unique(bins)))
    if pgg_short.shape != expected_short or not np.all(np.isfinite(pgg_short)):
        raise ValueError('pgg_short must have shape [z, unique short k]')
    use_hod = bool(getattr(survey, 'long_mode_halo_model_bias', False))
    shot = 1 / np.asarray(survey.ng(z), dtype=float)
    if shot.shape != z.shape or np.any(shot <= 0) or not np.all(np.isfinite(shot)):
        raise ValueError('survey number density must be finite and positive')

    legacy_arrays = {} if legacy is None else {
        key: np.asarray(legacy[key], dtype=float)
        for key in ('kl', 'pgg_long', 'pgv', 'shot')}
    identity = dict(
        sources=source_provenance(), generator_sha256=digest(__file__),
        z=_array_identity(z), bins=_array_identity(bins),
        pgg_short=_array_identity(pgg_short),
        long_mode_halo_model_bias=use_hod,
        survey=dict(type=type(survey).__name__, shot=_array_identity(shot),
                    **{key: _array_identity(getattr(survey, key))
                       for key in ('zarray', 'ngarray', 'bgarray', 'mginterplist')
                       if hasattr(survey, key)}),
        legacy={key: _array_identity(value) for key, value in legacy_arrays.items()},
    )
    if not use_hod:
        identity['survey']['bias_at_z'] = _array_identity(survey.bg(z))
    stamp = json.dumps(identity, sort_keys=True)
    cache_path = Path(cache_path)
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as saved:
            if str(saved['identity']) == stamp:
                return {key: saved[key] for key in saved.files if key != 'identity'}

    if legacy is not None:
        kl = legacy_arrays['kl']
        if kl.ndim != 1 or len(kl) != 50 or np.any(np.diff(kl) <= 0):
            raise ValueError('legacy kl must contain the 50 increasing long modes')
        pgg_long, pgv = legacy_arrays['pgg_long'], legacy_arrays['pgv']
        if pgg_long.shape != (len(z), len(kl)) or pgv.shape != pgg_long.shape:
            raise ValueError('legacy long spectra must have shape [z, k_L]')
        np.testing.assert_allclose(legacy_arrays['shot'], shot, rtol=1e-12, atol=0)
        shot = legacy_arrays['shot']
    else:
        kl, one = ksz.Pgg1h(.001/Mpc, float(np.max(bins[:, 0]/3)),
                            survey, z, n=50)
    k_two, two = ksz.Pgg2h(kl[0], kl[-1], survey, z, n=len(kl),
                           halo_model_bias=use_hod)
    np.testing.assert_allclose(k_two, kl, rtol=1e-12, atol=0)
    if legacy is None:
        pgg_long = one + two
        k_velocity, pgv = ksz.Pgv2h(kl[0], kl[-1], survey, z, n=len(kl),
                                   halo_model_bias=use_hod)
        np.testing.assert_allclose(k_velocity, kl, rtol=1e-12, atol=0)
    bias = (ksz.beta_g(z, kl, survey) if use_hod else
            np.asarray(survey.bg(z), dtype=float)[:, None])
    growth = np.asarray(ksz.ps.f(z, kl[0], kl[-1]), dtype=float)
    beta = np.broadcast_to(growth[:, None]/bias, (len(z), len(kl))).copy()
    if not np.all(np.isfinite(beta)) or np.any(beta < 0):
        raise ValueError('linear RSD requires a finite nonnegative f/b')
    if (np.any(two < 0) or not np.all(np.isfinite(two))
            or np.any(two > (pgg_long-shot[:, None])*(1+1e-12))):
        raise ValueError('coherent two-halo power exceeds total clustering')
    result = dict(pgg_short=pgg_short, kl=kl, pgg_long=pgg_long, pgv=pgv,
                  shot=shot, pgg_long_coherent=two, rsd_beta=beta)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, identity=stamp, **result)
    temporary.replace(cache_path)
    return result


def integral(z, bins, cov, cmb, order=128, rsd=True, scatter=0., smith=True):
    """Evaluate the shared weight with explicit sigma_z/(1+z) scatter.

    Pass ``scatter=.03`` for VRO and ``scatter=0.`` for MegaMapper.
    ``rsd=False`` retains all inputs while disabling the Kaiser response,
    allowing direct regression against the historical real-space weights.
    ``smith=False`` reproduces the former two-halo-only Kaiser treatment.
    """
    from core.preamble import H, chi

    z = np.asarray(z, dtype=float)
    inputs = dict(cov)
    if smith:
        inputs.pop('pgg_long_coherent', None)
    if not rsd:
        inputs['rsd_beta'] = 0.
    return joint_mode_integral(
        bins, chi(z), cmb=cmb,
        sigma_chi=np.asarray(scatter, dtype=float)*(1+z)/H(z),
        angular_order=order, **inputs)
