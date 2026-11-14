import numpy as np
import pytest

from core.my_units import Mpc
from forecasts.common.bandpower_utils import (combine_bandpowers, display_redshift_edges,
                                              interval_slices, paper_display_bins, redshift_grid)


def test_redshift_grid_orders_shared_nodes_and_preserves_bin_indices():
    grids = [np.array([2.1, 2.6, 3.1]), np.array([3.1, 4.1])]
    intervals, nodes, centers, indices = redshift_grid(grids)
    assert intervals == [(2.1, 2.6), (2.6, 3.1), (3.1, 4.1)]
    assert np.all(np.diff(nodes) < 0)
    np.testing.assert_allclose(centers, [2.35, 2.85, 3.6])
    for (lo, hi), ix in zip(intervals, indices):
        np.testing.assert_allclose(nodes[ix], [hi, (hi + lo) / 2, lo])


def test_bandpower_combination_uses_errors_and_reverses_gas_redshift():
    grids = [np.linspace(2.1, 3.1, 11), np.linspace(3.1, 4.1, 11), np.linspace(4.1, 5, 9)]
    row = np.arange(28)[:, None]
    column = np.arange(24)[None, :]
    errors = 1.0 + row / 20 + column / 30
    one = 2.0 + row + column / 10
    two = 0.5 * one
    signals = {
        (2.3, 'tanh'): dict(one=one, two=two, error=errors),
        (2.3, 'top_hat'): dict(one=one * 2, two=two * 2, error=errors),
        (2.0, 'tanh'): dict(one=one * 3, two=two * 3, error=errors * 2),
    }
    gas = {'one': np.broadcast_to(np.arange(10)[:, None], (10, 24)),
           'two': np.full((10, 24), 4.0)}
    result, sweep = combine_bandpowers(signals, gas, grids, {'k': np.arange(3)})

    weights = 1 / errors[10:20].reshape(10, 3, 8)**2
    expected = np.sum(one[10:20].reshape(10, 3, 8) * weights, axis=(0, 2)) / weights.sum(axis=(0, 2))
    np.testing.assert_allclose(result['one'], expected)
    np.testing.assert_allclose(result['delta'], 1 / np.sqrt(weights.sum(axis=(0, 2))))
    np.testing.assert_allclose(result['gas_one'],
        np.sum(gas['one'][::-1].reshape(10, 3, 8) * weights, axis=(0, 2)) / weights.sum(axis=(0, 2)))
    np.testing.assert_allclose(result['fine_top'], 3 * result['fine_one'])
    np.testing.assert_array_equal(result['k'], np.arange(3))
    np.testing.assert_allclose(sweep['2.3'][1]['power_mpc3'], 1.5 * expected / Mpc**3)
    np.testing.assert_allclose(sweep['2.0'][1]['error_mpc3'], 2 * result['delta'] / Mpc**3)


def test_paper_display_bins_keep_sweep_scale_and_fine_curves():
    row = np.arange(28)[:, None]
    column = np.arange(24)[None, :]
    errors = 1.0 + row / 20 + column / 30
    one = 2.0 + row + column / 10
    two = one / 2
    signals = {(alpha, 'tanh'): {'one': one * factor, 'two': two * factor, 'error': errors}
               for alpha, factor in ((2.3, 1), (2.0, 2))}
    gas = {'one': np.broadcast_to(np.arange(10)[:, None], (10, 24)),
           'two': np.full((10, 24), 4.0)}
    fine = np.arange(24)
    grids = [np.linspace(2.1, 3.1, 11), np.linspace(3.1, 4.1, 11), np.linspace(4.1, 5, 9)]
    result, sweep = paper_display_bins(signals, gas, {'fine_one': fine}, grids)
    boundaries = (0, 6, 12, 18, 21, 24)
    for i, (lo, hi) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        sl = np.s_[10:20, lo:hi]
        w = 1 / errors[sl]**2
        np.testing.assert_allclose(result['one'][i], np.sum(one[sl]*w)/w.sum())
        np.testing.assert_allclose(result['delta'][i], 1/np.sqrt(w.sum()))
    np.testing.assert_allclose(result['k_edges'] * Mpc,
                               np.geomspace(.15, 1.2, 25)[list(boundaries)])
    np.testing.assert_array_equal(result['fine_one'], fine)
    for i, (lo, hi) in enumerate(((0, 10), (10, 15), (15, 20), (20, 28))):
        sl = np.s_[lo:hi, 8:16]
        w = 1/errors[sl]**2
        np.testing.assert_allclose(sweep['2.3'][i]['power_mpc3'],
                                   np.sum((one+two)[sl]*w)/w.sum()/Mpc**3)


def test_display_windows_follow_a_grid_starting_at_survey_support():
    # VRO starts at z=2.5: the first interval has six cells, the rest are unchanged.
    grids = [np.linspace(2.5, 3.1, 7), np.linspace(3.1, 4.1, 11), np.linspace(4.1, 5, 9)]
    assert display_redshift_edges(grids) == pytest.approx([2.5, 3.1, 3.6, 4.1, 5.0])
    assert interval_slices(grids) == [slice(0, 6), slice(6, 16), slice(16, 24)]
    row = np.arange(24)[:, None]
    column = np.arange(24)[None, :]
    errors = 1.0 + row / 20 + column / 30
    one = 2.0 + row + column / 10
    signals = {(alpha, 'tanh'): {'one': one, 'two': one / 2, 'error': errors} for alpha in (2.3, 2.0)}
    signals[2.3, 'top_hat'] = signals[2.3, 'tanh']
    gas = {'one': np.ones((10, 24)), 'two': np.ones((10, 24))}
    result, _ = combine_bandpowers(signals, gas, grids, {})
    w = 1 / errors[6:16].reshape(10, 3, 8)**2
    np.testing.assert_allclose(result['one'], np.sum(one[6:16].reshape(10, 3, 8)*w, axis=(0, 2))/w.sum(axis=(0, 2)))
    result, sweep = paper_display_bins(signals, gas, {}, grids)
    for i, (lo, hi) in enumerate(((0, 6), (6, 11), (11, 16), (16, 24))):
        sl = np.s_[lo:hi, 8:16]
        w = 1/errors[sl]**2
        np.testing.assert_allclose(sweep['2.3'][i]['power_mpc3'], np.sum(1.5*one[sl]*w)/w.sum()/Mpc**3)
