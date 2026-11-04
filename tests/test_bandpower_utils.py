import numpy as np

from core.my_units import Mpc
from forecasts.common.bandpower_utils import combine_bandpowers, redshift_grid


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
