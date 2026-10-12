import numpy as np
import pytest

from analysis.pge_separation import nuisance_fit, coadd_cube


def test_projected_snr_matches_joint_amplitude_fisher_matrix():
    matter = np.array([9., 5., 3., 1.5, 1.])
    signal = np.array([1., 3., 4., 2., .2])
    error = np.array([2., 1., 1.5, .8, 1.])
    fit = nuisance_fit(signal, matter, error)
    # Independently fit the signal amplitude simultaneously with A and B.
    design = np.column_stack((signal, matter, np.ones(5))) / error[:, None]
    amplitude_variance = np.linalg.inv(design.T @ design)[0, 0]
    assert fit['marginalized_snr'] == pytest.approx(1 / np.sqrt(amplitude_variance))
    assert fit['marginalized_snr'] <= fit['raw_snr']
    # The singular, correlated residual covariance gives the same information.
    significance2 = fit['residual'] @ np.linalg.pinv(fit['covariance']) @ fit['residual']
    assert significance2 == pytest.approx(fit['marginalized_snr']**2)


def test_nuisance_signal_is_removed_and_covariance_has_two_null_modes():
    matter = np.array([8., 5., 3., 2., 1.])
    error = np.array([1., 2., 1., 3., 1.])
    fit = nuisance_fit(3.2*matter + 1.7, matter, error)
    np.testing.assert_allclose(fit['coefficients'], [3.2, 1.7])
    assert fit['marginalized_snr'] < 1e-12
    assert np.linalg.matrix_rank(fit['covariance']) == 3
    assert np.all(np.diag(fit['covariance']) <= error**2)
    assert np.max(np.abs(fit['covariance'] - np.diag(np.diag(fit['covariance'])))) > .1


def test_unit_invariance_and_unsupported_bins():
    matter = np.array([7., 4., 2., 1., np.nan])
    signal = np.array([1., 2., 4., .5, np.nan])
    error = np.array([1., 2., 1., 1., np.inf])
    fit = nuisance_fit(signal, matter, error)
    converted = nuisance_fit(signal*1e30, matter*1e30, error*1e30)
    assert converted['marginalized_snr'] == pytest.approx(fit['marginalized_snr'])
    assert fit['covariance'].shape == (4, 4)
    without_missing = nuisance_fit(signal[:-1], matter[:-1], error[:-1])
    assert without_missing['marginalized_snr'] == pytest.approx(fit['marginalized_snr'])


def test_invalid_covariance_and_degenerate_templates_are_rejected():
    for error in ([1., 0., 1.], [1., np.nan, 1.], [1., -1., 1.]):
        with pytest.raises(ValueError, match='positive'):
            nuisance_fit([1., 2., 3.], [3., 2., 1.], error)
    with pytest.raises(ValueError, match='independent'):
        nuisance_fit([1., 2., 3.], [1., 1., 1.], [1., 1., 1.])


def test_coadded_templates_use_the_data_weights():
    matter = np.array([[9., 4., 2., 1.], [6., 3., 1., .5]])
    cube = dict(z_edges=np.array([3.1, 3.2, 3.3]), z=np.array([3.15, 3.25]),
                k_edges=np.geomspace(.15, 1.2, 5), k=np.arange(4),
                matter=matter, gas=2*matter+3, reion=np.ones((2, 4)),
                error=np.array([[1., 1., 1., 1.], [2., 3., 4., 5.]]))
    band = coadd_cube(cube, 3.1, 3.3)
    np.testing.assert_allclose(band['gas'], 2*band['matter']+3)
    assert nuisance_fit(band['gas'], band['matter'], band['error'])['marginalized_snr'] < 1e-12
