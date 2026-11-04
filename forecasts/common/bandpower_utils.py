"""Shared redshift grids and coaddition for the paper bandpower forecasts."""

import numpy as np

from core.kszfunctions import coadd_bandpowers
from core.my_units import Mpc


def redshift_grid(grids):
    """Return sub-bin intervals, descending quadrature nodes, centers, and indices."""
    intervals = [(lo, hi) for grid in grids for lo, hi in zip(grid[:-1], grid[1:])]
    nodes = np.unique(np.concatenate([np.linspace(hi, lo, 3) for lo, hi in intervals]))[::-1]
    centers = np.array([(lo + hi) / 2 for lo, hi in intervals])
    indices = [
        np.array([np.argmin(abs(nodes - z)) for z in np.linspace(hi, lo, 3)])
        for lo, hi in intervals
    ]
    return intervals, nodes, centers, indices


def combine_bandpowers(signals, gas, grids, result):
    """Combine fine bands and redshift sweeps using the supplied signal errors.

    The paper's middle redshift interval has ten sub-bins and 24 fine k bins,
    grouped into three bands of eight. ``result`` supplies the k coordinates and
    any other metadata to retain.
    """
    result = dict(result)
    tanh = signals[2.3, "tanh"]
    top = signals[2.3, "top_hat"]
    err = tanh["error"][10:20]
    shape = (10, 3, 8)

    def band(values):
        return coadd_bandpowers(values.reshape(shape), err.reshape(shape), axis=(0, 2))[0]

    def curve(values):
        return coadd_bandpowers(values, err, axis=0)[0]

    for field in ("one", "two"):
        result[field] = band(tanh[field][10:20])
        result["fine_" + field] = curve(tanh[field][10:20])
        result["gas_" + field] = band(gas[field][::-1])
        result["fine_gas_" + field] = curve(gas[field][::-1])
    result["fine_top"] = curve(top["one"][10:20] + top["two"][10:20])
    result["delta"] = coadd_bandpowers(
        tanh["one"][10:20].reshape(shape), err.reshape(shape), axis=(0, 2)
    )[1]

    sweep = {}
    for alpha in (2.0, 2.3):
        signal = signals[alpha, "tanh"]
        power = signal["one"] + signal["two"]
        rows = []
        offset = 0
        for grid in grids:
            count = len(grid) - 1
            shape = (count, 3, 8)
            mean, error = coadd_bandpowers(
                power[offset:offset + count].reshape(shape),
                signal["error"][offset:offset + count].reshape(shape),
                axis=(0, 2),
            )
            rows.append(dict(power_mpc3=mean / Mpc**3, error_mpc3=error / Mpc**3))
            offset += count
        sweep[str(alpha)] = rows
    return result, sweep
