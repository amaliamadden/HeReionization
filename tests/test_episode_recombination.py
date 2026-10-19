"""Check episode survival against the global ionization balance."""

import numpy as np
import pytest
from scipy.integrate import simpson, solve_ivp

from QLFmodel import qlf_functions as qlf


def test_evolving_electron_density_is_integrated_over_the_entire_decay(monkeypatch):
    z = np.array([6.0, 5.2, 4.4, 3.0])
    fraction = (6.0 - z) / 4.0
    pre_density = qlf.nH + qlf.nHe
    # With this H(z), a linear ionization history has an analytic depth.
    monkeypatch.setattr(
        qlf, 'H', lambda redshift:
        qlf.alpha_B_HeIII * pre_density * (1 + redshift)**2,
    )
    C = 2.0
    expected = C * (z - z[-1]) * (
        1 + qlf.nHe / pre_density * (fraction + fraction[-1]) / 2
    )
    actual = qlf.episode_recombination_exponent(z, fraction, C)
    np.testing.assert_allclose(actual, expected, rtol=2e-14)
    assert actual[-1] == 0
    assert np.all(np.diff(actual) < 0)
    np.testing.assert_array_equal(
        qlf.episode_recombination_exponent(z, fraction, 0), np.zeros_like(z),
    )


@pytest.mark.parametrize('alpha,C,z_final', [(2.3, 2, 3.0), (2.0, 5, 2.7)])
def test_sum_of_surviving_episodes_recovers_global_history(alpha, C, z_final):
    z = np.linspace(6.0, z_final, 4001)
    # Solve the global equation independently, then sum injected ionizations
    # weighted by the production episode-survival kernel. This identity fails
    # if episodes use a fixed pre-HeIII density or the final-time density.
    solution = solve_ivp(
        qlf.ion_rate, (z[0], z[-1]), [0.0], args=(C, alpha),
        t_eval=z, rtol=2e-9, atol=1e-11, max_step=0.02,
    )
    assert solution.success
    fraction = solution.y[0]
    assert np.all((fraction >= 0) & (fraction < 1))
    depth = qlf.episode_recombination_exponent(z, fraction, C)
    # Integrate the same luminosity bins as the scalar ODE right-hand side.
    emissivity = qlf.qlfi.dndlogL(z, qlf.L_mid) @ (
        qlf.photon_rate(qlf.L_mid, alpha=alpha) * qlf.dlogL
    )
    source = emissivity / qlf.nHe / qlf.dt2dz(z)
    volume_sum = simpson(source * np.exp(-depth), x=z)
    np.testing.assert_allclose(volume_sum, fraction[-1], rtol=5e-6)
    covered = -np.expm1(-volume_sum / qlf.overlap_factor(fraction[-1]))
    np.testing.assert_allclose(covered, fraction[-1], rtol=5e-6)
