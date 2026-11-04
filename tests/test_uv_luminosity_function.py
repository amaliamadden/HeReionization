"""Check UV abundance units, selection, integration, and high-z support."""
import numpy as np
import pytest
from scipy.integrate import quad
from core import uv_luminosity_function as uv
from core.my_units import Mpc


def test_source_nodes_and_units():
    m, phi, alpha = uv.parameters([2., 3., 3.8, 4.9, 5.9])
    np.testing.assert_allclose(m, [-20.60, -20.86, -20.63, -20.96, -20.91])
    np.testing.assert_allclose(phi*Mpc**3, np.array([9.70, 5.04, 9.25, 3.22, 1.64])*1e-3*0.678**3)
    np.testing.assert_allclose(alpha, [-1.60, -1.78, -1.57, -1.60, -1.87])


def test_density_matches_independent_magnitude_quadrature_and_selection():
    z = np.array([2., 2.45, 3., 3.8, 4.9, 5.])
    limits = uv.absolute_magnitude_limit(z, 24.5)
    reference = [quad(lambda m: uv.luminosity_function(m, zi)*Mpc**3, -40, limit,
                      epsabs=1e-14, epsrel=1e-10)[0] for zi, limit in zip(z, limits)]
    density = uv.number_density(z, 24.5, completeness=1.)
    np.testing.assert_allclose(density*Mpc**3, reference, rtol=1e-8)
    np.testing.assert_allclose(uv.number_density(z, 24.5, completeness=.5)*Mpc**3, density*Mpc**3/2)
    np.testing.assert_allclose(uv.number_density(z, 24.5, completeness=lambda m, z: .5)*Mpc**3, density*Mpc**3/2)
    assert np.all(uv.number_density(z, 25.5, completeness=1.) > density)
    # A magnitude-dependent selection, checked in independent coordinates.
    selection = lambda m, zi: 1/(1+np.exp(m+21))
    reference = [quad(lambda m: uv.luminosity_function(m, zi)*Mpc**3*selection(m, zi),
                      -40, limit, epsabs=1e-14)[0] for zi, limit in zip(z, limits)]
    np.testing.assert_allclose(uv.number_density(z, 24.5, completeness=selection)*Mpc**3, reference, rtol=1e-8)


@pytest.mark.parametrize('z', [1.9, 6., np.nan])
def test_no_extrapolation(z):
    with pytest.raises(ValueError, match='2 <= z <= 5.9'):
        uv.number_density(z, 24.5, completeness=1.)


@pytest.mark.parametrize('selection', [-.1, 1.1, np.nan, lambda m,z: 2.])
def test_invalid_completeness(selection):
    with pytest.raises(ValueError, match='completeness'):
        uv.number_density(3., 24.5, completeness=selection)


def test_distance_convention_and_hod_match_between_source_nodes():
    from core.preamble import chi
    from core.my_units import Mpc
    from core.surveyclass import rubin_luminosity_function_survey
    from core.kszfunctions import hod_number_density
    z = np.array([4.713, 3.819, 3.351, 2.457, 2.])
    np.testing.assert_allclose(uv.luminosity_distance(z),
                               (1+z)*chi(z), rtol=2e-5)
    survey = rubin_luminosity_function_survey()
    np.testing.assert_allclose(survey.ng(z),
                               uv.number_density(z, 24.5, completeness=1.), rtol=1e-12)
    np.testing.assert_allclose(hod_number_density(z, survey)/survey.ng(z), 1., rtol=5e-4)
