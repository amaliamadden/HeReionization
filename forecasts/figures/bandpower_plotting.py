"""Display broad bandpowers on their reference curves without changing data.

The horizontal coordinate is model dependent: P_curve(k_eff) = P_band.
This follows the point-placement prescription of Lafferty & Wyatt (1995),
doi:10.1016/0168-9002(94)01112-5, applied to our weighted band averages.
The original bin boundaries, bandpowers and uncertainties remain unchanged.
"""
import numpy as np


def model_matched_bin_centers(edges, fine_k, fine_power, band_power, *,
                              power_transform=None):
    """Return effective k for a curve drawn on a logarithmic k axis.

    Interpolate the plotted polyline in log(k) and transformed power, so a
    marker lies on that line even for log/symlog axes. Pass the axes' y
    transform after converting powers to display units. No spectrum is
    evaluated or reaveraged here. If a bin has multiple crossings, choose
    the one nearest its geometric center; flat segments use that center
    clipped to the segment. A band outside the model range raises rather
    than silently extrapolating or changing its value.
    """
    edges, fine_k, fine_power, band_power = [
        np.asarray(a, dtype=float) for a in (edges, fine_k, fine_power, band_power)]
    if (any(a.ndim != 1 for a in (edges, fine_k, fine_power, band_power))
            or len(edges) != len(band_power)+1 or len(edges) < 2
            or len(fine_k) != len(fine_power) or len(fine_k) < 2
            or any(not np.all(np.isfinite(a)) for a in (edges, fine_k, fine_power, band_power))
            or np.any(edges <= 0) or np.any(fine_k <= 0)
            or np.any(np.diff(edges) <= 0) or np.any(np.diff(fine_k) <= 0)):
        raise ValueError('finite matching vectors and increasing positive k/edges required')
    transform = power_transform if power_transform is not None else np.asarray
    curve, means = [np.asarray(transform(a), dtype=float) for a in (fine_power, band_power)]
    if (curve.shape != fine_power.shape or means.shape != band_power.shape
            or not np.all(np.isfinite(curve)) or not np.all(np.isfinite(means))):
        raise ValueError('power transform must preserve shape and return finite values')
    positions = []
    for index, (lo, hi, mean) in enumerate(zip(edges[:-1], edges[1:], means)):
        mask = (fine_k >= lo) & (fine_k <= hi)
        x, y = np.log(fine_k[mask]), curve[mask]
        center = (np.log(lo)+np.log(hi))/2
        candidates = x[y == mean].tolist()
        for left, right, yl, yr in zip(x[:-1], x[1:], y[:-1], y[1:]):
            if yl == yr:
                if mean == yl:
                    candidates.append(float(np.clip(center, left, right)))
            elif min(yl, yr) <= mean <= max(yl, yr):
                fraction = (mean-yl)/(yr-yl)
                candidates.append(float(left+fraction*(right-left)))
        if not candidates:
            raise ValueError(f'band {index} is not bracketed by its fine model samples')
        positions.append(np.exp(min(candidates, key=lambda x: abs(x-center))))
    return np.asarray(positions)
