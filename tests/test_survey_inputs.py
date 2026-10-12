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


def test_rubin_interpolates_density_not_log_density_and_rejects_extrapolation():
    from core.surveyclass import VRO_table5 as VRO
    z, density, bias = rubin_source_inputs()
    np.testing.assert_allclose(VRO.ng(3.5), (density[1]+density[2])/2, rtol=1e-12, atol=0)
    assert VRO.bg(3.5) == pytest.approx(3.6)
    for redshift in (1.9, 5.1, np.nan):
        with pytest.raises(ValueError, match='outside tabulated support'):
            VRO.ng(redshift)
