"""Numerical checks on direct-source galaxy selection functions and units."""

import numpy as np
import pytest

from core.my_units import Mpc
from core.survey_inputs import (
    rubin_source_inputs,
    megamapper_source_inputs,
)


def test_chen_table_columns_and_little_h_density_conversion():
    redshifts, ngal, bias = megamapper_source_inputs()
    np.testing.assert_array_equal(redshifts, [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0])
    np.testing.assert_array_equal(bias, [2.5, 3.2, 4.1, 4.9, 5.7, 6.5, 7.4])
    # Physical Mpc^-3 for the canonical h=0.678; catches missing or inverted h^3.
    np.testing.assert_allclose(
        ngal * Mpc**3,
        [
            9.661638312e-4, 4.67498628e-4, 1.869994512e-4,
            9.661638312e-5, 4.986652032e-5, 2.6179923168e-5,
            1.246663008e-5,
        ],
        rtol=1e-12,
        atol=0.0,
    )


def test_wilson_white_photometric_columns_and_density_units():
    z, density, bias = rubin_source_inputs()
    np.testing.assert_array_equal(z, [2, 3, 4, 5])
    # Table 5 photometric log densities, with the canonical h=0.678.
    np.testing.assert_allclose(np.log10(density*Mpc**3/0.678**3),
                               [-2.06, -3.15, -2.45, -3.0], rtol=1e-12)
    np.testing.assert_array_equal(bias[1:], [4.0, 3.2, 5.4])


def test_crenshaw_lsst_table_units_support_and_area():
    from core.survey_inputs import RUBIN_LSST_SOURCE, rubin_lsst_source_inputs
    from core.surveyclass import VRO
    z, density, _ = rubin_lsst_source_inputs()
    np.testing.assert_allclose(z, np.arange(2.5, 5.01, 0.25), rtol=0, atol=1e-12)
    # Tabulated in 1e-4 physical Mpc^-3; no little h.
    np.testing.assert_allclose(density*Mpc**3*1e4,
                               [0.330, 1.12, 5.27, 4.47, 9.40, 6.05, 3.90, 1.65, 0.399, 0.375, 0.194],
                               rtol=1e-12, atol=0)
    assert VRO.source is RUBIN_LSST_SOURCE
    assert VRO.fsky == 0.32 and VRO.long_mode_halo_model_bias
    np.testing.assert_allclose(VRO.ng(3.125), (density[2]+density[3])/2, rtol=1e-12, atol=0)
    for redshift in (2.4, 5.1):
        with pytest.raises(ValueError, match='outside tabulated support'):
            VRO.ng(redshift)


def test_crenshaw_tabulated_bias_is_the_density_matched_hod_bias():
    from core.kszfunctions import beta_g
    from core.surveyclass import VRO
    z = VRO.zarray
    hod = np.array([beta_g(np.array([zi]), np.array([1e-4, 1e-3])/Mpc, VRO)[0, 0] for zi in z])
    np.testing.assert_allclose(VRO.bgarray, hod, rtol=0, atol=0.006)


def test_crenshaw_table_reproduces_lbg_tools_year10_dropouts():
    lbg_tools = pytest.importorskip("lbg_tools")
    from astropy.cosmology import FlatLambdaCDM
    from lbg_tools.cosmo_utils import diff_comoving_volume
    from core.cosmology import H0_KM_S_MPC, OMEGA_M, CMB_TEMPERATURE_K
    from core.survey_inputs import rubin_lsst_source_inputs
    cosmo = FlatLambdaCDM(H0=H0_KM_S_MPC, Om0=OMEGA_M, Tcmb0=CMB_TEMPERATURE_K)
    # Crenshaw Eq. 21 Year-10 cuts, v3.4 median detection depths (Table 2 note),
    # normalized to the Table 3 WFD densities in deg^-2.
    bands = {"u": (24.71, 26.84, 3200), "g": (25.76, 26.40, 6300), "r": (25.13, 25.73, 230)}
    z, density, _ = rubin_lsst_source_inputs()
    total = np.zeros_like(z)
    for band, (cut, depth, table3) in bands.items():
        sample = lbg_tools.TomographicBin(band, cut, depth, cosmology=cosmo)
        dndz = np.interp(z, sample.z_lbg, sample.nz_lbg, left=0, right=0)
        total += table3/sample.number_density * dndz/diff_comoving_volume(cosmo, z)
    np.testing.assert_allclose(density*Mpc**3, total, rtol=5e-3, atol=0)


def test_rubin_interpolates_density_not_log_density_and_rejects_extrapolation():
    from core.surveyclass import VRO_table5 as VRO
    z, density, bias = rubin_source_inputs()
    np.testing.assert_allclose(VRO.ng(3.5), (density[1]+density[2])/2, rtol=1e-12, atol=0)
    assert VRO.bg(3.5) == pytest.approx(3.6)
    for redshift in (1.9, 5.1, np.nan):
        with pytest.raises(ValueError, match='outside tabulated support'):
            VRO.ng(redshift)
