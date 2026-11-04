import numpy as np
import pytest

from forecasts.analysis.model_scan_fisher import forecast_model, inverse_variance_density


def test_model_specific_coefficient_changes_redshift_precision_and_separation():
    z = np.array([4.8, 4.6, 3.8, 3.6, 2.8, 2.6])
    one = np.tile([1., 2., 3., 4.], (6, 1))
    two = np.tile([4., 3., 2., 1.], (6, 1))
    # A helium feature orthogonal to both gas shapes has a different redshift
    # dependence from the degenerate component. Reweighting redshift cannot
    # therefore be represented by a universal scalar marginalization penalty.
    feature = np.array([1., -1., -1., 1.])
    signal = one + np.arange(1., 7.)[:, None] * feature
    modes = np.ones_like(signal)
    uniform = inverse_variance_density(np.ones(6), np.ones(6), .5, modes, modes)
    varied = inverse_variance_density(np.arange(1., 7.), np.ones(6), .5, modes, modes)
    first, _ = forecast_model(z, signal, one, two, uniform)
    second, bins = forecast_model(z, signal, one, two, varied)
    np.testing.assert_allclose(varied, uniform * np.arange(1., 7.)[:, None]**2)
    assert first['binned_split']['retained_information'] != pytest.approx(
        second['binned_split']['retained_information'])
    assert second['fixed']['information'] == pytest.approx(bins.sum())
    assert second['binned_split']['nuisance_count'] == 6


def test_shape_degeneracy_is_fit_per_model_instead_of_reusing_snr_penalty():
    z = np.array([4.8, 4.3, 3.8, 3.3, 2.8, 2.3])
    one = np.tile([1., 2., 3., 4.], (6, 1))
    two = np.tile([4., 3., 2., 1.], (6, 1))
    weight = np.ones_like(one)
    degenerate, _ = forecast_model(z, one + 2 * two, one, two, weight)
    feature = np.tile([1., -1., -1., 1.], (6, 1))
    distinct, _ = forecast_model(z, feature, one, two, weight)
    assert degenerate['fixed']['snr'] > 0
    assert degenerate['binned_split']['snr'] == 0
    assert distinct['binned_split']['snr'] == pytest.approx(distinct['fixed']['snr'])
    assert distinct['binned_split']['nuisance_count'] == 12


def test_invalid_covariance_axes_and_signs_fail():
    with pytest.raises(ValueError, match='covariance'):
        inverse_variance_density([1., 2.], [1., 1.], .5, np.ones((3, 4)), np.ones((3, 4)))
    with pytest.raises(ValueError, match='covariance'):
        inverse_variance_density([1., 2.], [1., -1.], .5, np.ones((2, 4)), np.ones((2, 4)))
