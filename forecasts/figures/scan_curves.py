"""Group forecast scans and interpolate them on a shared mass grid."""
import numpy as np

from forecasts.analysis.shared_background_forecast import HISTORIES


def scan_families(rows, kind, *, reference_lifetime=4):
    if kind == "lifetime":
        keys = tuple(range(4, 9))
        family = lambda row: row["log10_tq_yr"]
        reference = reference_lifetime
    elif kind == "history":
        keys = tuple(HISTORIES)
        family = lambda row: (row["alpha"], row["C"])
        reference = (2.3, 2)
    else:
        raise ValueError(f"Unknown scan kind: {kind}")
    groups = [
        sorted((row for row in rows if family(row) == key), key=lambda row: row["mass_msun"])
        for key in keys
    ]
    if any(not group for group in groups):
        raise ValueError(f"Missing {kind} scan family")
    return groups, keys.index(reference)


def mass_grid(rows):
    return np.unique(
        np.r_[np.linspace(10.0, 13.0, 301), [np.log10(row["mass_msun"]) for row in rows]]
    )


def interpolate_families(families, logmass, values, rtol=1e-12):
    curves = []
    for family in families:
        masses = np.log10([row["mass_msun"] for row in family])
        samples = [values(row) for row in family]
        curve = np.interp(logmass, masses, samples)
        np.testing.assert_allclose(np.interp(masses, logmass, curve), samples, rtol=rtol)
        curves.append(curve)
    return np.asarray(curves)
