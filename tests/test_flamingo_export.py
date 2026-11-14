"""Independent normalization checks for the collaborator's pointwise G."""
import numpy as np
from scipy.integrate import simpson

from forecasts.paper.export_flamingo_tables import long_mode_integral


def covariance(shot=1.):
    kl = np.geomspace(.001, .5, 50)
    return dict(kl=kl, pgg_short=np.full(3, 4.), pgg_long=np.full(50, 3.),
                pgv=np.full(50, 2.), shot=shot, rsd_beta=np.full(50, .6))


def test_no_rsd_photoz_equals_draft_separable_expression():
    cov = covariance()
    k = np.array([.1, .3, 1.])
    long = np.array([simpson(cov['kl']**2 * 4 / 3 * (cov['kl'] < x/3),
                            x=cov['kl']) for x in k])
    got = long_mode_integral(k, k, cov, 0., rsd=False)
    np.testing.assert_allclose(got, long / 4, rtol=1e-13)


def test_shot_noise_limit_has_correct_kaiser_angular_factor():
    cov = covariance()
    cov['pgg_short'][:] = cov['pgg_long'][:] = 1.
    k = np.array([.1, .3, 1.])
    base = long_mode_integral(k, k, cov, 0., rsd=False)
    expected_factor = 1 + 6*.6/5 + 3*.6**2/7
    np.testing.assert_allclose(long_mode_integral(k, k, cov, 0.),
                               base * expected_factor, rtol=1e-13)


def test_no_shot_noise_windows_cancel_even_after_underflow():
    cov = covariance(shot=0.)
    k = np.array([.1, .3, 1.])
    np.testing.assert_allclose(long_mode_integral(k, k, cov, 1e9),
                               long_mode_integral(k, k, cov, 0., rsd=False), rtol=1e-13)
