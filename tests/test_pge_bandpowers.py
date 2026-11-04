import numpy as np
import pytest

from core.kszfunctions import coadd_bandpowers


def test_coaddition_matches_independent_gaussian_likelihood():
    # One measurement of 2 +/- 1 and one of 8 +/- 2 have likelihood maximum
    # 3.2, with curvature 1.25. A completed epoch must retain its zero signal
    # and its information, lowering the mean rather than being dropped.
    mean, error = coadd_bandpowers([2., 8.], [1., 2.])
    assert mean == pytest.approx(3.2)
    assert error == pytest.approx(1/np.sqrt(1.25))
    mean, error = coadd_bandpowers([2., 0.], [1., 1.])
    assert mean == pytest.approx(1.)
    assert error == pytest.approx(1/np.sqrt(2))


def test_unsupported_modes_carry_no_information_and_negative_signals_survive():
    mean, error = coadd_bandpowers([-3., np.nan], [2., np.inf])
    assert mean == -3.
    assert error == 2.
    mean, error = coadd_bandpowers([np.nan], [np.inf])
    assert np.isnan(mean)
    assert np.isinf(error)
    with pytest.raises(ValueError, match="positive"):
        coadd_bandpowers([1.], [0.])


def test_coadding_subgroups_equals_one_joint_measurement():
    values = np.arange(12.).reshape(3, 4)
    errors = np.sqrt(values + 1)
    rows, row_errors = coadd_bandpowers(values, errors, axis=1)
    direct = coadd_bandpowers(values, errors)
    grouped = coadd_bandpowers(rows, row_errors)
    np.testing.assert_allclose(grouped, direct)


def test_forecast_bandpowers_coadds_subbins_with_their_own_errors(monkeypatch):
    from core import kszfunctions

    def fake_delta(survey, cmb, model, lo, hi, **kwargs):
        assert kwargs['nkbins'] == 4
        power = np.array([1., 2., 3., 4.]) + lo
        error = np.array([1., 2., 1., 2.])
        return np.arange(1., 5.), power, 2*power, error

    monkeypatch.setattr(kszfunctions, 'Delta_Pge', fake_delta)
    result, fine = kszfunctions.forecast_bandpowers(
        None, None, None, 2., 4., kmin=.1, kmax=1., nkbins=2,
        z_subbins=2, k_subbins=2, return_fine=True,
    )
    expected, errors = coadd_bandpowers(
        fine['one'].reshape(2, 2, 2), fine['error'].reshape(2, 2, 2), axis=(0, 2),
    )
    np.testing.assert_allclose(result[1], expected)
    np.testing.assert_allclose(result[2], 2*expected)
    np.testing.assert_allclose(result[3], errors)
    np.testing.assert_array_equal(fine['z'], [2.5, 3.5])
