import numpy as np
import pytest

from forecasts.analysis.fisher_gas_forecast import amplitude_forecast, nuisance_templates, quadrature_weights


def test_quadrature_matches_signed_cross_integral_on_irregular_redshifts():
    z = np.array([5., 4.8, 3.3, 2.])
    a = np.array([2., -3., 1., 4.])
    b = np.array([-1., 2., 5., -2.])
    assert quadrature_weights(z) @ (a*b) == pytest.approx(-np.trapz(a*b, z))
    assert quadrature_weights(z).sum() == pytest.approx(3.)


def test_marginalized_amplitude_matches_independent_joint_fisher_inverse():
    signal = np.array([[1., 2., -3.], [2., -1., 4.]])
    nuisance = np.stack([np.ones_like(signal), np.arange(6.).reshape(2, 3)], axis=-1)
    precision = np.array([[1., 2., 0.], [4., 1., 3.]])
    answer = amplitude_forecast(signal, nuisance, precision)
    design = np.column_stack([signal.ravel(), nuisance.reshape(6, 2)])
    expected = np.linalg.inv(design.T @ np.diag(precision.ravel()) @ design)
    np.testing.assert_allclose(answer['covariance'], expected)
    assert answer['snr'] == pytest.approx(1/np.sqrt(expected[0, 0]))


def test_degenerate_signal_has_zero_information_and_redundant_nuisances_are_safe():
    signal = np.array([1., -2., 3.])
    nuisance = np.column_stack([signal, 10*signal, np.zeros(3)])
    answer = amplitude_forecast(signal, nuisance, np.ones(3))
    assert answer['nuisance_rank'] == 1
    assert answer['snr'] == 0
    assert answer['sigma_A_He'] is None
    assert answer['covariance'] is None


def test_nuisance_rescaling_and_power_spectrum_units_leave_information_unchanged():
    signal = np.array([1., 2., -1., 5.])
    nuisance = np.column_stack([np.ones(4), [4., 3., 2., 1.]])
    precision = np.array([2., 1., 3., 4.])
    reference = amplitude_forecast(signal, nuisance, precision)
    rescaled = amplitude_forecast(signal*1e20, nuisance*1e20*[1e-9, 1e9], precision*1e-40)
    assert rescaled['snr'] == pytest.approx(reference['snr'])


def test_redshift_bins_partition_shared_templates_and_expose_evolution_degeneracy():
    z = np.array([4.8, 4., 3.2, 2.4, 2.])
    one = np.tile([1., 2., 4.], (5, 1))
    two = np.tile([4., 2., 1.], (5, 1))
    binned, names = nuisance_templates(z, one, two, 'binned_total', edges=[2., 3., 4., 5.])
    np.testing.assert_allclose(binned.sum(axis=-1), one+two)
    assert len(names) == 3
    # A redshift-dependent rescaling is not a single shared gas amplitude.
    signal = binned @ np.array([1., 2., 3.])
    shared, _ = nuisance_templates(z, one, two, 'shared_total')
    assert amplitude_forecast(signal, shared, np.ones_like(signal))['snr'] > 0
    assert amplitude_forecast(signal, binned, np.ones_like(signal))['snr'] == 0


def test_fixed_gas_is_weighted_signal_norm_and_invalid_inputs_fail():
    signal = np.array([1., -2., 3.])
    nuisance = np.empty((3, 0))
    assert amplitude_forecast(signal, nuisance, [1., 2., 3.])['snr'] == 6
    with pytest.raises(ValueError, match='nonnegative'):
        amplitude_forecast(signal, nuisance, [1., -1., 3.])
    with pytest.raises(ValueError, match='decreasing'):
        quadrature_weights([2., 3.])
