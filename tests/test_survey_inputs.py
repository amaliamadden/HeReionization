"""Numerical checks on direct-source galaxy selection functions and units."""

import numpy as np
import pytest
from scipy.integrate import quad

from core.my_units import Mpc
from core.survey_inputs import (
    lsst_y10_redshift_pdf,
    lsst_y10_source_inputs,
    megamapper_source_inputs,
)


def test_lsst_y10_redshift_pdf_integrates_to_one():
    integral, error = quad(lsst_y10_redshift_pdf, 0.0, np.inf, epsabs=1e-11)
    assert integral == pytest.approx(1.0, abs=1e-10)
    assert error < 1e-8
    assert lsst_y10_redshift_pdf(0.0) == 0.0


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


def test_lsst_density_conversion_and_normalized_growth_at_helium_redshifts():
    ngal, bias = lsst_y10_source_inputs([1.9, 2.6, 3.45, 4.45])
    # Independent evaluation using H0 in km/s/Mpc, c=299792.458 km/s,
    # chi in Mpc, 48 galaxies/arcmin^2, and flat matter+Lambda growth.
    np.testing.assert_allclose(
        ngal * Mpc**3,
        [2.7675928249087283e-3, 8.128940156665387e-4,
         1.7501721269465916e-4, 2.731302254073578e-5],
        rtol=1e-9,
        atol=0.0,
    )
    np.testing.assert_allclose(
        bias, [2.20474291, 2.71685172, 3.34531583, 4.08882392], rtol=1e-8,
    )
    scalar_ngal, scalar_bias = lsst_y10_source_inputs(2.6)
    assert scalar_ngal == pytest.approx(ngal[1], rel=1e-12, abs=0.0)
    assert scalar_bias == pytest.approx(bias[1], rel=1e-12)


@pytest.mark.parametrize("redshift", [-1.0, np.nan, np.inf])
def test_lsst_pdf_rejects_invalid_redshifts(redshift):
    with pytest.raises(ValueError, match="finite and nonnegative"):
        lsst_y10_redshift_pdf(redshift)


@pytest.mark.parametrize("redshift", [0.0, -1.0, np.nan, np.inf])
def test_lsst_comoving_density_requires_positive_redshift(redshift):
    with pytest.raises(ValueError, match="finite and positive"):
        lsst_y10_source_inputs(redshift)
