"""Forecast broad P_ge bands by coadding disjoint narrow forecast bins.

The plotted mean and its uncertainty use the same inverse-variance weights.
This preserves signal evolution across a broad bin, including zero power after
reionization completes. As in Delta_Pge, the forecast assumes independent bins.
"""

import numpy as np

from core.kszfunctions import Delta_Pge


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
