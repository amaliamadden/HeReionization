import numpy as np
import pytest

from analysis.pge_bandpowers import coadd_bandpowers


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
