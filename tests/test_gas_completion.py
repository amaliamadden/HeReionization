import numpy as np
import pytest
from scipy.integrate import quad

from analysis.gas_completion import top_hat_window, compensated_profile


def test_top_hat_matches_real_space_volume_integral():
    for x in [0., 1e-5, .04, .05, .5, 3., 10.]:
        expected = quad(lambda r: 3*r*r*np.sinc(x*r/np.pi), 0, 1,
                        epsabs=1e-13)[0]
        assert top_hat_window(x) == pytest.approx(expected, rel=1e-10, abs=1e-13)


def test_compensation_removes_monopole_and_has_expected_second_moment():
    # A Gaussian halo with known <r^2> gives an independent small-k expansion.
    rho, mass, halo_width, smooth_width = 2., np.array([10., 20.]), .1, .7
    k = np.array([0., 1e-4, 2e-4])
    profile = np.broadcast_to(np.exp(-.5*(halo_width*k)**2), (2, len(k)))
    corrected, smooth = compensated_profile(k, mass, profile, rho, smooth_width)
    np.testing.assert_array_equal(corrected[:, 0], 0.)
    assert smooth[0] == 1
    rl = (3*mass/(4*np.pi*rho))**(1/3)
    coefficient = rl**2/10 + smooth_width**2/2 - halo_width**2/2
    np.testing.assert_allclose(corrected[:, 1:]/k[None, 1:]**2,
                               np.broadcast_to(coefficient[:, None], (2, 2)), rtol=2e-7)


def test_subtracting_the_identical_initial_patch_adds_no_gas_twice():
    mass, rho = np.array([3., 8., 15.]), 1.2
    k = np.linspace(0, 10, 80)
    rl = (3*mass/(4*np.pi*rho))**(1/3)
    initial = np.exp(-.5*(k*.8)**2)[None, :]*top_hat_window(rl[:, None]*k[None, :])
    corrected, _ = compensated_profile(k, mass, initial, rho, .8)
    np.testing.assert_allclose(corrected, 0, atol=0)


def test_compensation_rejects_a_profile_with_the_wrong_electron_budget():
    with pytest.raises(ValueError, match='unit integral'):
        compensated_profile([0., 1.], [1.], [[.5, .1]], 1., 1.)
    for radius in [-1., np.nan]:
        with pytest.raises(ValueError, match='physical'):
            compensated_profile([0., 1.], [1.], [[1., .1]], 1., radius)


def test_completed_background_uses_matching_redshifts_and_data_weights(monkeypatch):
    import analysis.gas_completion as gas
    k, z = np.geomspace(.1, 1, 4), np.array([3.15, 3.25])
    error = np.array([[1., 2., 3., 4.], [5., 3., 2., 1.]])
    ascending = np.arange(24., dtype=float).reshape(3, 2, 4)+1
    def fake_cache(grid, redshifts, survey):
        np.testing.assert_array_equal(grid, k)
        np.testing.assert_array_equal(redshifts, z[::-1])
        return dict(total=ascending[:, ::-1], radii_mpc=np.array([.5, 1., 2.]))
    monkeypatch.setattr(gas, 'cached_spectra', fake_cache)
    actual = gas.coadded_spectra(k, z, error, None, k_group=2)
    weights = error**-2
    expected = []
    for curve in ascending:
        expected.append([np.sum(curve[:, j:j+2]*weights[:, j:j+2]) /
                         np.sum(weights[:, j:j+2]) for j in [0, 2]])
    np.testing.assert_allclose(actual['bands'], expected, rtol=1e-13)
    np.testing.assert_allclose(actual['error'],
        [1/np.sqrt(np.sum(weights[:, j:j+2])) for j in [0, 2]])
    assert actual['fiducial_index'] == 1
