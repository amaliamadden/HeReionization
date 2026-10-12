from types import SimpleNamespace

import numpy as np

import core.kszfunctions as ksz
from core.my_units import (
    SigmaThompson,
    TCMB0,
    helium_electron_fraction,
    helium_to_hydrogen_number_ratio,
    mean_free_electron_density_today,
    nH,
    nHe,
)


def test_helium_abundance_and_electron_fraction_are_distinct():
    np.testing.assert_allclose(helium_to_hydrogen_number_ratio, nHe/nH)
    np.testing.assert_allclose(helium_electron_fraction, nHe/(nH + 2*nHe))
    assert helium_to_hydrogen_number_ratio != helium_electron_fraction


def test_mean_free_electron_density_has_the_heii_and_heiii_endpoints():
    density = mean_free_electron_density_today(np.array([0.0, 1.0]))
    np.testing.assert_allclose(density, [nH + nHe, nH + 2*nHe])


def test_xtot_and_direct_electron_density_are_identical():
    x_HeIII = np.linspace(0.0, 1.0, 11)
    x_tot = (
        (1-helium_electron_fraction)
        + helium_electron_fraction*x_HeIII
    )
    direct = mean_free_electron_density_today(x_HeIII)
    np.testing.assert_allclose((nH + 2*nHe)*x_tot, direct, rtol=2e-15)
    np.testing.assert_allclose(
        direct * helium_electron_fraction / x_tot,
        np.full_like(x_HeIII, nHe),
        rtol=2e-15,
    )


def test_optical_depth_matches_constant_density_analytic_integral(monkeypatch):
    model = SimpleNamespace(
        z=np.array([2.0, 1.0]),
        x_HeIII=np.ones(2),
    )
    constant_hubble = 7.0
    monkeypatch.setattr(
        ksz,
        "H",
        lambda z: np.full_like(np.asarray(z, dtype=float), constant_hubble),
    )
    expected = (
        SigmaThompson
        * (nH + 2*nHe)
        / constant_hubble
        * ((1 + model.z)**3 - 1)
        / 3
    )
    np.testing.assert_allclose(
        ksz.optical_depth_to_redshift(model), expected, rtol=2e-14
    )


def test_ksz_coefficient_uses_heiii_free_electron_density():
    model = SimpleNamespace(
        z=np.array([4.0, 3.0]),
        x_HeIII=np.array([0.0, 1.0]),
    )
    expected = (
        -TCMB0
        * SigmaThompson
        * np.array([nH + nHe, nH + 2*nHe])
        * np.exp(-ksz.optical_depth_to_redshift(model))
        * (1 + model.z)**2
    )
    np.testing.assert_allclose(ksz.KSZ_coeff(model), expected, rtol=2e-15)


def test_ksz_coefficient_accepts_legacy_xe_models():
    z = np.array([4.0, 3.0])
    x_HeIII = np.array([0.2, 0.8])
    canonical = SimpleNamespace(z=z, x_HeIII=x_HeIII)
    legacy = SimpleNamespace(z=z, xe=x_HeIII)
    np.testing.assert_array_equal(
        ksz.KSZ_coeff(legacy),
        ksz.KSZ_coeff(canonical),
    )
