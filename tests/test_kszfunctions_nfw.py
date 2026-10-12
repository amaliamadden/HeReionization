import numpy as np
from scipy.integrate import quad

from core.kszfunctions import NFW_FT, NFW_rho_r, _spherical_sinc, virial_overdensity_crit
from core.my_units import GN, Mpc, MSolar, LITTLE_H
from core.preamble import H


def test_spherical_sinc_matches_sin_x_over_x():
    x = np.array([0.0, 1.0e-8, 0.25, 1.0, np.pi, 2.5 * np.pi])
    expected = np.ones_like(x)
    nonzero = x != 0
    expected[nonzero] = np.sin(x[nonzero]) / x[nonzero]

    np.testing.assert_allclose(_spherical_sinc(x), expected, rtol=1.0e-14, atol=1.0e-15)


def test_spherical_sinc_first_zero_is_pi():
    np.testing.assert_allclose(_spherical_sinc(np.pi), 0.0, atol=1.0e-15)
    np.testing.assert_allclose(_spherical_sinc(1.0), np.sin(1.0), rtol=1.0e-14)


def test_nfw_fourier_transform_matches_direct_spherical_integral():
    mass = 1.0e12 * MSolar
    redshift = 3.0
    k = np.array([0.0, 0.5, 1.2]) * Mpc**-1

    rho_c = 3 * H(redshift) ** 2 / (8 * np.pi * GN)
    r_vir = (mass / (virial_overdensity_crit(redshift) * rho_c * 4 / 3 * np.pi)) ** (1 / 3)
    concentration = 7.85 * (mass / (2e12 / LITTLE_H * MSolar))**(-0.081) * (1 + redshift)**(-0.71)
    normalization = np.log1p(concentration) - concentration / (1 + concentration)
    # Independent adaptive integral in dimensionless radius x=r/r_s.  Do not
    # reuse the production radial grid or its Fourier phase.
    expected = np.array([
        quad(
            lambda x: x / (1 + x)**2 * np.sinc(
                kval * (1 + redshift) * r_vir / concentration * x / np.pi
            ),
            0, concentration, epsabs=1e-12,
        )[0] / normalization
        for kval in k
    ])

    actual = NFW_FT(k, np.array([mass]), redshift)[0, 0]
    np.testing.assert_allclose(actual, expected, rtol=2.0e-4, atol=0)


def test_nfw_comoving_phase_at_high_mass_and_short_wavelength():
    mass = 1e14 * MSolar
    z = 3.0
    rho_c = 3 * H(z)**2 / (8 * np.pi * GN)
    r_vir = (3 * mass / (4 * np.pi * virial_overdensity_crit(z) * rho_c))**(1/3)
    # Integrate over the physical fractional halo radius independently.
    expected = quad(
        lambda t: 4 * np.pi * r_vir**3 * t**2
        * NFW_rho_r(t*r_vir, mass, z) / mass
        * np.sinc(3/Mpc * (1+z) * t*r_vir / np.pi),
        0, 1, epsabs=1e-12,
    )[0]
    actual = NFW_FT(np.array([3/Mpc]), np.array([mass]), z)[0, 0, 0]
    np.testing.assert_allclose(actual, expected, rtol=5e-3, atol=0)


def test_nfw_batched_forecast_preserves_redshift_mass_and_k_axes():
    masses = np.array([1e12, 1e14]) * MSolar
    redshifts = np.array([4.0, 2.0])
    k = np.linspace(0, 3, 67) / Mpc  # Cross the internal k-batch boundary.
    actual = NFW_FT(k, masses, redshifts)
    assert actual.shape == (2, 2, 67)
    for iz, z in enumerate(redshifts):
        for im, mass in enumerate(masses):
            rho_c = 3 * H(z)**2 / (8 * np.pi * GN)
            r_vir = (3 * mass / (4 * np.pi * virial_overdensity_crit(z) * rho_c))**(1/3)
            for ik in (0, 63, 64, 66):
                expected = quad(
                    lambda t: 4 * np.pi * r_vir**3 * t**2
                    * NFW_rho_r(t*r_vir, mass, z) / mass
                    * np.sinc(k[ik] * (1+z) * t*r_vir / np.pi),
                    0, 1, epsabs=1e-12,
                )[0]
                np.testing.assert_allclose(actual[iz, im, ik], expected, rtol=5e-3)
