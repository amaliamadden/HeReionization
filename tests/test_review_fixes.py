"""Regression tests for the October 2026 review fixes."""

import numpy as np
import pytest
from scipy.integrate import quad

from core.mass_integrals import integrate_above_mass
from core.my_units import Angstrom, L_sun, Mpc, MSolar, Second
from core.surveyclass import VRO, megamapper
from core.kszfunctions import beta_g, hod_number_density
from QLFmodel import bubble_pdf
from QLFmodel.qlf_functions import QLF_model, photon_rate


def test_threshold_integral_does_not_count_masses_below_the_threshold():
    mass = np.geomspace(1e10, 1e15, 501)
    values = mass**-1.9
    threshold = 3.3e12  # between grid points
    expected = quad(lambda m: m**-1.9, threshold, mass[-1], epsrel=1e-12)[0]
    assert integrate_above_mass(mass, values, threshold) == pytest.approx(expected, rel=1e-4)
    # Zeroing the integrand below the threshold is not equivalent.
    zeroed = np.where(mass >= threshold, values, 0.0)
    from scipy.integrate import simpson
    assert abs(simpson(zeroed, x=mass) / expected - 1) > 1e-3


def test_photon_rate_follows_the_stated_lusso_sed():
    alpha = 1.7
    expected = (
        (228 / 912)**alpha * (912 / 2500)**0.61 * (2500 / 4400)**0.3
        * 1e12 * L_sun * 4400 * Angstrom / (2 * np.pi) / alpha
    )
    assert photon_rate(1e12 * L_sun, alpha) == pytest.approx(expected, rel=1e-12)
    assert photon_rate(1e12 * L_sun, alpha) * Second == pytest.approx(2.156e55, rel=1e-3)


@pytest.mark.parametrize("survey", [megamapper, VRO])
def test_hod_reproduces_the_survey_density(survey):
    z = np.array([4.2, 3.6, 3.05, 2.6])
    np.testing.assert_allclose(hod_number_density(z, survey), survey.ng(z), rtol=1e-4)


def test_halo_model_bias_matches_megamapper_table():
    # As in Smith et al. (2018), the halo model sets small-scale spectra and the
    # table sets large-scale ones; for MegaMapper the two biases agree closely.
    z = np.array([4.2, 3.6, 3.05])
    large_scale = beta_g(z, np.array([1e-5]) / Mpc, megamapper)[:, 0]
    np.testing.assert_allclose(large_scale, megamapper.bg(z), rtol=0.08)


def test_undersized_volume_grid_is_rejected_rather_than_aliased():
    data_file = "QLFmodel/data_files/Nb_tq_7_Me_12.5_C_2_alpha_2.3.csv"
    with pytest.raises(ValueError, match="volume grid|aliased"):
        QLF_model(data_file, dV=0.1, nV=10**4, bubble_profile="top_hat")


def test_automatic_grid_preserves_the_bubble_volume():
    model = QLF_model("QLFmodel/data_files/Nb_tq_7_Me_12.5_C_2_alpha_2.3.csv", bubble_profile="top_hat")
    active = (model.x_HeIII > 0.05) & (model.x_HeIII < 1)
    # The Poisson covering depth tracks -ln(1 - x) up to the model's
    # micro/global-history difference, instead of falling ~30x short.
    ratio = model.X_poisson[active] / -np.log1p(-model.x_HeIII[active])
    assert np.all(np.abs(ratio - 1) < 0.15)
    probability = np.sum(model.PV0 * model.dV, axis=1)
    np.testing.assert_allclose(probability[model.x_HeIII < 1], 1.0, atol=1e-6)


def test_quasar_host_threshold_is_exact():
    model = QLF_model("QLFmodel/data_files/Nb_tq_4_Me_11.5_C_5_alpha_1.7.csv", bubble_profile="top_hat")
    assert model.Me == pytest.approx(5e11 * MSolar)
    expected = [quad(lambda lnm: np.interp(lnm, np.log(model.m), row * model.m),
                     np.log(model.Me), np.log(model.m[-1]), limit=400)[0]
                for row in model.dndm[:3]]
    np.testing.assert_allclose(model.n_m[:3], expected, rtol=2e-3)


def test_shuntov_relation_returns_m1_at_the_pivot_stellar_mass():
    from core.kszfunctions import hod_parameters, log10_halo_mass_from_stellar
    # At m_* = M_*0 the relation reduces to log10 M_h = log10 M_1; Shuntov et
    # al. (2022) Table F.1 at the 3.0 < z < 3.5 and 3.5 < z < 4.5 bin centres.
    assert log10_halo_mass_from_stellar(3.25, 11.067) == pytest.approx(12.820)
    assert log10_halo_mass_from_stellar(4.0, 12.222) == pytest.approx(13.638)
    # Between bin centres, log10 M_sat at fixed M_thr is linear in z.
    p = hod_parameters(3.625)
    assert p["log10_b_sat"] == pytest.approx(0.5 * (np.log10(2.592) + np.log10(9.930)))
    assert p["sigma_log_mstellar"] == pytest.approx(0.5 * (0.013 + 0.085))


def test_smith_hod_occupations_and_maximally_correlated_pairs():
    from core.kszfunctions import (central_occupation, satellite_occupation,
                                   galaxy_pair_occupation, log10_halo_mass_from_stellar)
    z, thr = 3.5, 10.3
    mass = np.geomspace(1e11, 1e15, 9) * MSolar
    # Half of the halos at M_thr, whose mean stellar mass is the threshold, host a central.
    m_thr = 10**log10_halo_mass_from_stellar(z, thr) * MSolar
    assert central_occupation(np.array([m_thr]), z, thr)[0] == pytest.approx(0.5, abs=1e-3)
    centrals = central_occupation(mass, z, thr)
    satellites = satellite_occupation(mass, z, thr)
    profile = np.linspace(0.2, 1.0, mass.size)[:, None]
    pairs = galaxy_pair_occupation(mass, z, thr, profile)
    # Halos too small to host a central host no pairs.
    occupied = centrals > 0
    assert np.all(pairs[~occupied] == 0)
    expected = (2 * satellites[occupied, None] * profile[occupied]
                + (satellites[occupied]**2 / centrals[occupied])[:, None] * profile[occupied]**2)
    np.testing.assert_allclose(pairs[occupied], expected, rtol=1e-12)


def test_central_satellite_hod_has_small_one_halo_galaxy_term():
    from core.kszfunctions import Pgg1h
    z = np.array([4.0, 3.5])
    for survey in (megamapper, VRO):
        k, total = Pgg1h(0.5 / Mpc, 0.6 / Mpc, survey, z, n=2)
        shot = 1 / survey.ng(z)
        # Centrals do not pair, so the non-shot term is a fraction of the shot noise.
        assert np.all((total[:, 0] - shot) / shot < 0.5)
