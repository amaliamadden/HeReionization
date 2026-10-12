import numpy as np
from scipy.integrate import quad

from core import kszfunctions
from core.cosmology import H0_KM_S_MPC, OMEGA_B
from core.hmf_wrapper import Mass_Function
from core.my_units import Mpc, MSolar, OmegaM, RhoCrit


def test_sigma2_matches_an_independent_comoving_top_hat_integral(monkeypatch):
    redshifts = np.array([4.0, 2.0])
    radii = np.array([1.0, 3.0]) * Mpc
    masses = 4 * np.pi / 3 * OmegaM * RhoCrit * radii**3
    amplitudes = np.array([0.04, 0.16])
    q = np.geomspace(1.0e-3, 1.0e2, 10001)
    k = q / Mpc

    def dimensionless_power(q_value):
        return 2.0e4 * q_value / (1.0 + q_value)**4

    power = amplitudes[:, np.newaxis] * dimensionless_power(q)[np.newaxis, :] * Mpc**3

    class AnalyticSpectrum:
        @staticmethod
        def lin_spec(requested_redshifts, _kmin, _kmax):
            np.testing.assert_array_equal(requested_redshifts, redshifts)
            return k, power

    monkeypatch.setattr(kszfunctions, "ps", AnalyticSpectrum())
    actual = kszfunctions.sigma_2(redshifts, masses)

    expected = np.empty_like(actual)
    for z_index, amplitude in enumerate(amplitudes):
        for mass_index, radius in enumerate(radii / Mpc):
            def integrand(q_value):
                window = 3 * (
                    np.sin(q_value * radius)
                    - q_value * radius * np.cos(q_value * radius)
                ) / (q_value * radius)**3
                return q_value**2 * amplitude * dimensionless_power(q_value) * window**2

            expected[z_index, mass_index] = quad(
                integrand,
                q[0],
                q[-1],
                epsabs=1.0e-10,
                epsrel=1.0e-10,
                limit=500,
            )[0] / (2 * np.pi**2)

    np.testing.assert_allclose(actual, expected, rtol=2.0e-6)
    np.testing.assert_allclose(actual[1] / actual[0], amplitudes[1] / amplitudes[0])


def test_sigma2_agrees_with_hmf_native_sigma_for_the_same_power(monkeypatch):
    wrapped = Mass_Function(
        z=2.0,
        M_min=10.0,
        M_max=14.1,
        dlog10m=1.0,
    )
    native = wrapped.mf
    native.update(cosmo_params={"H0": H0_KM_S_MPC, "Om0": OmegaM, "Ob0": OMEGA_B})
    native_h = float(native.cosmo.h)
    physical_masses = native.m / native_h * MSolar

    class HmfNativeSpectrum:
        @staticmethod
        def lin_spec(redshifts, _kmin, _kmax):
            np.testing.assert_array_equal(redshifts, np.array([native.z]))
            return native.k * native_h / Mpc, native.power[np.newaxis, :] / native_h**3 * Mpc**3

    monkeypatch.setattr(kszfunctions, "ps", HmfNativeSpectrum())
    actual_sigma = np.sqrt(kszfunctions.sigma_2(np.array([native.z]), physical_masses))[0]

    # The residual tolerance is set by the project's rounded MSolar/Mpc unit
    # constants; both calculations otherwise use the same spectrum and mass.
    np.testing.assert_allclose(actual_sigma, native.sigma, rtol=1.0e-3)


def test_halo_bias_uses_constant_collapse_threshold_with_evolved_sigma(monkeypatch):
    redshifts = np.array([6.0, 4.0, 2.0])
    masses = np.array([1.0e10, 1.0e12]) * MSolar
    sigma2 = np.array(
        [
            [0.18, 0.08],
            [0.36, 0.16],
            [0.72, 0.32],
        ]
    )

    monkeypatch.setattr(kszfunctions, "sigma_2", lambda z, m: sigma2.copy())
    monkeypatch.setattr(
        kszfunctions,
        "growth_factor",
        lambda _z: (_ for _ in ()).throw(AssertionError("growth must not be applied twice")),
    )

    actual = kszfunctions.halo_bias(redshifts, masses)
    delta_c = 1.686
    a = 0.707
    p = 0.3
    scaled_peak_height = a * delta_c**2 / sigma2
    expected = (
        1
        + (scaled_peak_height - 1) / delta_c
        + 2 * p / (delta_c * (1 + scaled_peak_height**p))
    )

    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1.0e-14)
    assert kszfunctions.SHETH_TORMEN_A == 0.707
    assert kszfunctions.SHETH_TORMEN_P == 0.3


def test_sigma2_rejects_nonphysical_halo_masses():
    for mass in (0.0, -1.0, np.nan, np.inf):
        with np.testing.assert_raises_regex(
            ValueError,
            "halo masses must be finite and strictly positive",
        ):
            kszfunctions.sigma_2(np.array([2.0]), np.array([mass]))
