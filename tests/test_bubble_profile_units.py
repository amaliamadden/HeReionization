import numpy as np

from core.my_units import CentiMeter, Mpc, nHe
from QLFmodel import bubble_profiles as profiles


def test_mean_free_path_and_volume_are_in_project_units():
    expected = 1 / (nHe * profiles.SIGMA_HEII_THRESHOLD_CM2 * CentiMeter**2 * 16)
    np.testing.assert_allclose(profiles.lambda0(3), expected, rtol=1e-14)
    radius = 2.0 * Mpc
    np.testing.assert_allclose(profiles.effective_volume(radius) / Mpc**3, 4 * np.pi * 8 / 3)
    width = profiles.lambda_half(3, 1.7)
    midpoint = profiles.rt_from_reff(radius, width, n_r=513)
    np.testing.assert_allclose(profiles.tanh_volume(midpoint, width, radius, n_r=513),
                               profiles.effective_volume(radius), rtol=1e-10)


def test_window_uses_inverse_project_length_and_matches_profile_integral():
    radius = 2.0 * Mpc
    k = np.array([0., 0.1, 0.5, 1.]) / Mpc
    direct = profiles.tanh_window(k, radius, 3., alpha=2., n_r=1025)
    interpolated = profiles.tanh_window_interpolated(k, radius, 3., alpha=2., n_r=1025)
    np.testing.assert_allclose(direct[0], 1., rtol=2e-6)
    np.testing.assert_allclose(interpolated[0], 1., rtol=1e-12)
    np.testing.assert_allclose(interpolated, direct, rtol=5e-5, atol=1e-7)
    assert direct[1] > direct[2] > direct[3]
    np.testing.assert_array_equal(profiles.tanh_window_interpolated(k, 0.0, 3.), np.ones(len(k)))
