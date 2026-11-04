import numpy as np

from core.my_units import GHz, Jansky, Kelvin, TCMB0, blackbody_dBdT, microKelvin
from core.cmb_foregrounds import radio_sed


def test_blackbody_temperature_derivative_matches_finite_difference():
    frequencies = np.array([39., 93., 145., 225., 280.]) * GHz

    def radiance(temperature):
        return 4 * np.pi * frequencies**3 / np.expm1(2 * np.pi * frequencies / temperature)

    step = 1e-5 * TCMB0
    numerical = (radiance(TCMB0 + step) - radiance(TCMB0 - step)) / (2 * step)
    np.testing.assert_allclose(blackbody_dBdT(frequencies), numerical, rtol=2e-9)


def test_project_units_give_expected_radio_temperature_scale():
    frequencies = np.array([39., 93., 145.])
    response = Jansky / (microKelvin * blackbody_dBdT(frequencies * GHz))
    # Reference values in microkelvin per Jy/sr, rounded from the former model.
    np.testing.assert_allclose(response, [0.0222533, 0.00468276, 0.00259426], rtol=1e-3)
    np.testing.assert_allclose(radio_sed([150.]), [1.])
    assert 2.7 < TCMB0 / Kelvin < 2.8
