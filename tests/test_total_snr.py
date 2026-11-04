import numpy as np
import pytest

from forecasts.snr.total_snr import component_snr


def test_signed_components_cancel_instead_of_adding_independent_significances():
    gas = np.array([[2., 3.], [4., 5.]])
    answer = component_snr([4., 2.], np.ones_like(gas), gas, -gas)
    assert answer['snr']['total'] == 0
    assert answer['snr']['gas'] == answer['snr']['helium']
    np.testing.assert_allclose(answer['cross_term_snr2'], -2*answer['snr']['gas']**2)


def test_identical_components_double_the_snr_and_zero_gas_recovers_helium():
    signal = np.array([[1., -2.], [3., -4.]])
    weight = np.array([[1., 0.], [2., 4.]])
    answer = component_snr([4., 2.], weight, signal, signal)
    np.testing.assert_allclose(answer['snr']['total'], 2*answer['snr']['helium'])
    zero = component_snr([4., 2.], weight, np.zeros_like(signal), signal)
    assert zero['snr']['total'] == zero['snr']['helium']
    # Exact trapezoidal integral over a redshift interval of length two.
    np.testing.assert_allclose(zero['snr2_bins']['total'], [19., 64.])


def test_invalid_redshift_order_and_covariance_weights_are_rejected():
    signal = np.ones((2, 2))
    with pytest.raises(ValueError, match='decreasing'):
        component_snr([2., 4.], signal, signal, signal)
    with pytest.raises(ValueError, match='nonnegative'):
        component_snr([4., 2.], -signal, signal, signal)
