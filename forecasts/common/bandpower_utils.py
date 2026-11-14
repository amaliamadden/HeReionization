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


def interval_slices(grids):
    """Fine-cell slices of each coarse redshift interval, in grid order."""
    starts = np.cumsum([0] + [len(grid) - 1 for grid in grids])
    return [slice(int(a), int(b)) for a, b in zip(starts[:-1], starts[1:])]


def display_redshift_edges(grids):
    """Coarse interval edges with the middle interval split in half."""
    first, middle, last = grids
    return [float(first[0]), float(middle[0]), float((middle[0] + middle[-1]) / 2),
            float(middle[-1]), float(last[-1])]


def combine_bandpowers(signals, gas, grids, result):
    """Combine fine bands and redshift sweeps using the supplied signal errors.

    The paper's middle redshift interval has ten sub-bins and 24 fine k bins,
    grouped into three bands of eight. ``result`` supplies the k coordinates and
    any other metadata to retain.
    """
    result = dict(result)
    tanh = signals[2.3, "tanh"]
    top = signals[2.3, "top_hat"]
    middle = interval_slices(grids)[1]
    err = tanh["error"][middle]
    shape = (middle.stop - middle.start, 3, 8)

    def band(values):
        return coadd_bandpowers(values.reshape(shape), err.reshape(shape), axis=(0, 2))[0]

    def curve(values):
        return coadd_bandpowers(values, err, axis=0)[0]

    for field in ("one", "two"):
        result[field] = band(tanh[field][middle])
        result["fine_" + field] = curve(tanh[field][middle])
        result["gas_" + field] = band(gas[field][::-1])
        result["fine_gas_" + field] = curve(gas[field][::-1])
    result["fine_top"] = curve(top["one"][middle] + top["two"][middle])
    result["delta"] = coadd_bandpowers(
        tanh["one"][middle].reshape(shape), err.reshape(shape), axis=(0, 2)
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


def paper_display_bins(signals, gas, result, grids):
    """Rebin the paper's saved fine grid for its scale and redshift plots.

    Figure 7 splits the highest of four logarithmic k bands in half over the middle redshift
    interval. Figure 8 retains the 0.3--0.6/Mpc k band independently of
    those groups, and uses ``display_redshift_edges(grids)``: the coarse
    intervals with the middle one split into two halves.
    The fine curves supplied by ``combine_bandpowers`` remain unchanged.
    """
    result = dict(result)
    tanh = signals[2.3, "tanh"]
    middle = interval_slices(grids)[1]
    err = tanh["error"][middle]
    if err.shape != (10, 24):
        raise ValueError("expected ten middle redshift cells and 24 k cells")
    boundaries = (0, 6, 12, 18, 21, 24)
    for field in ("one", "two"):
        for prefix, values in (("", tanh[field][middle]), ("gas_", gas[field][::-1])):
            result[prefix + field] = np.array([
                coadd_bandpowers(values[:, lo:hi], err[:, lo:hi])[0]
                for lo, hi in zip(boundaries[:-1], boundaries[1:])
            ])
    result["delta"] = np.array([
        coadd_bandpowers(tanh["one"][middle, lo:hi], err[:, lo:hi])[1]
        for lo, hi in zip(boundaries[:-1], boundaries[1:])
    ])
    edges = np.geomspace(0.15 / Mpc, 1.2 / Mpc, 25)[list(boundaries)]
    result["k"] = np.sqrt(edges[:-1] * edges[1:])
    result["k_edges"] = edges

    # The sweep uses exactly the original 0.3--0.6/Mpc fine cells; it must
    # not follow a single bin of the new scale plot.
    centers = redshift_grid(grids)[2]
    edges_z = display_redshift_edges(grids)
    windows = []
    for z_lo, z_hi in zip(edges_z[:-1], edges_z[1:]):
        cells = np.flatnonzero((centers > z_lo) & (centers < z_hi))
        if not cells.size or np.any(np.diff(cells) != 1):
            raise ValueError("display redshift windows must cover contiguous fine cells")
        windows.append((int(cells[0]), int(cells[-1]) + 1))
    sweep = {}
    for alpha in (2.0, 2.3):
        signal = signals[alpha, "tanh"]
        power = signal["one"] + signal["two"]
        rows = []
        for lo, hi in windows:
            mean, error = coadd_bandpowers(
                power[lo:hi, 8:16], signal["error"][lo:hi, 8:16]
            )
            rows.append(dict(power_mpc3=float(mean / Mpc**3),
                             error_mpc3=float(error / Mpc**3)))
        sweep[str(alpha)] = rows
    return result, sweep
