import numpy as np
import pytest

from forecasts.analysis.halo_component_snr import split_forecast


def test_signed_overlap_and_joint_covariance_match_full_fisher():
    one = np.array([1., 2., -1., 3., 0.])
    two = np.array([-2., -1., 3., 1., 2.])
    nuisance = np.ones((5, 1))
    precision = np.array([1., 2., 3., 1., 4.])
    result = split_forecast(one, two, nuisance, precision)
    design = np.column_stack((one, two, nuisance))
    fisher = design.T @ (precision[:, None]*design)
    covariance = np.linalg.inv(fisher)[:2, :2]
    np.testing.assert_allclose(result['joint_covariance'], covariance)
    np.testing.assert_allclose(result['effective_fisher'], np.linalg.inv(covariance))
    assert result['template_overlap'] < 0
    assert result['amplitude_correlation'] > 0
    assert result['tied_amplitude_snr']**2 == pytest.approx(np.linalg.inv(covariance).sum())


def test_identical_templates_are_detectable_but_not_separately_identifiable():
    one = np.array([1., -2., 3.])
    result = split_forecast(one, 2*one, np.empty((3, 0)), np.ones(3))
    assert result['joint_covariance'] is None
    assert result['joint_snr'] == dict(one=0., two=0.)
    assert result['conditional_snr']['one'] == pytest.approx(np.sqrt(14))
    assert result['tied_amplitude_snr'] == pytest.approx(3*np.sqrt(14))
