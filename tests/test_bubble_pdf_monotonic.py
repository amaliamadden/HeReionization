import numpy as np
import pytest

from QLFmodel.bubble_pdf import _cumulative_volume_interpolator


def test_cumulative_volume_interpolator_is_monotone_on_fine_grid():
    """A nearly saturated cumulative integral must never turn downward."""

    Vmin, Vmax = 1.0e-3, 1.0e7
    tvec = np.linspace(np.log(Vmin), np.log(Vmax), 1000)
    volumes = np.exp(tvec)
    Gvec = 0.02 + 30.0 * (1.0 - np.exp(-volumes / 2.0e3))
    G = _cumulative_volume_interpolator(tvec, Gvec, Vmin, Vmax, alpha=-1.65)

    fine_volumes = np.linspace(0.0, 1.0e5, 1_000_001)
    cumulative = G(fine_volumes)

    assert cumulative[0] == 0.0
    tolerance = 64.0 * np.finfo(float).eps * np.max(cumulative)
    assert np.min(np.diff(cumulative)) >= -tolerance
    assert np.all(np.isfinite(cumulative))


def test_cumulative_volume_interpolator_preserves_low_volume_power_law():
    Vmin, Vmax = 1.0e-3, 1.0e7
    alpha = -1.65
    tvec = np.linspace(np.log(Vmin), np.log(Vmax), 1000)
    Gvec = 0.02 + np.linspace(0.0, 1.0, tvec.size)
    G = _cumulative_volume_interpolator(tvec, Gvec, Vmin, Vmax, alpha)

    low_volume = Vmin / 10.0
    assert G(low_volume) == pytest.approx(Gvec[0] * 10.0 ** (-(alpha + 2.0)))
