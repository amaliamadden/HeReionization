"""Original Sorini one-halo plus two-halo galaxy--electron spectrum.

This wrapper uses core.gasprofile.Pge1h and Pge2h without changing their
mass window, survey-density normalization, or shape-only gas weights.
All dimensional inputs and outputs use the project's internal units.
"""
from pathlib import Path
import hashlib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL = "Sorini halo gas: Pge1h + Pge2h"


def spectra(k, z, survey):
    """Return one, two and total spectra with axes [redshift, wavenumber]."""
    from core.gasprofile import Pge1h, Pge2h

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


def cached_spectra(k, z, survey):
    """Cache the original spectra against numerical inputs and source files."""
    digest = hashlib.sha256(MODEL.encode())
    for a in (k, z, survey.zarray, survey.ngarray, survey.bgarray, survey.mginterplist):
        a = np.ascontiguousarray(a, dtype=float)
        digest.update(str(a.shape).encode())
        digest.update(a.tobytes())
    for p in [Path(__file__), *sorted((ROOT/'core').glob('*.py'))]:
        digest.update(str(p.relative_to(ROOT)).encode())
        digest.update(p.read_bytes())
    path = ROOT/'output/sorini_gas/cache'/f'gas_{digest.hexdigest()[:24]}.npz'
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            return dict(saved)
    result = spectra(k, z, survey)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **result)
    return result


def coadded_spectra(k, z, error, survey, *, k_group=1):
    """Coadd the gas spectrum using the data weights; input z is ascending."""
    from analysis.pge_bandpowers import coadd_bandpowers

    k, z, error = map(np.asarray, (k, z, error))
    if z.ndim != 1 or np.any(np.diff(z) <= 0) or error.shape != (len(z), len(k)):
        raise ValueError("expected ascending z and errors shaped [z,k]")
    if int(k_group) != k_group or k_group < 1 or len(k) % k_group:
        raise ValueError("k_group must be a positive divisor of the k grid length")
    result = cached_spectra(k, z[::-1], survey)
    shape = (len(z), len(k)//k_group, k_group)
    output = {}
    for name in ('one', 'two', 'total'):
        curve = result[name][::-1]
        fine, _ = coadd_bandpowers(curve, error, axis=0)
        bands, uncertainty = coadd_bandpowers(curve.reshape(shape), error.reshape(shape), axis=(0, 2))
        output['fine' if name == 'total' else 'fine_'+name] = fine
        output['bands' if name == 'total' else 'bands_'+name] = bands
    return dict(output, error=uncertainty)
