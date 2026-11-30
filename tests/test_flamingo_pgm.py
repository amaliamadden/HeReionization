"""Galaxy--matter normalization and handoff provenance checks."""
import json

import numpy as np
import pytest
from scipy.integrate import simpson

from forecasts.paper.export_flamingo_pgm import (
    checked_handoff, galaxy_matter_spectra, matter_kernel,
)


def test_missing_matter_restores_unit_bias_without_rescaling_resolved_halos():
    mass = np.linspace(1., 3., 101)
    # dn/dM=0.1, b=2, rho=1 gives resolved mass bias B=0.8.
    # u(k,M)=1-M/10, and each raw profile has a different monopole error.
    profile = np.column_stack((np.ones_like(mass), 1 - mass / 10))
    profile *= (1 + .02 * mass)[:, None]
    u, beta, resolved, missing = matter_kernel(
        mass, np.full_like(mass, .1), np.full_like(mass, 2.), profile, 1.)
    np.testing.assert_allclose(u[:, 0], 1., rtol=0, atol=0)
    np.testing.assert_allclose(resolved, [.8, 47 / 75], rtol=2e-15)
    np.testing.assert_allclose(missing, .2, rtol=2e-15)
    np.testing.assert_allclose(beta, [1., 121 / 150], rtol=2e-15)
    # A multiplicative correction would incorrectly give 47/60.
    assert abs(beta[1] - 47 / 60) > .02


@pytest.fixture(scope="module")
def low_k_spectra():
    from core.my_units import Mpc
    from core.surveyclass import megamapper, VRO

    k = np.geomspace(1e-5, 2e-5, 3) / Mpc
    z = np.array([4.2, 2.8])
    surveys = dict(mm=megamapper, vro=VRO)
    return k, z, surveys, galaxy_matter_spectra(k, z, surveys)


def test_low_k_one_halo_equals_galaxy_weighted_host_mass(low_k_spectra):
    from core import kszfunctions as ksz
    from core.hmf_wrapper import _mass_array as mass, mass_function_interp
    from core.my_units import OmegaM, RhoCrit

    k, z, surveys, result = low_k_spectra
    dndm = mass_function_interp(z)
    for tag, survey in surveys.items():
        expected = []
        for zi, dn in zip(z, dndm):
            threshold = survey.log10_mstellar_thr(zi)
            start = ksz._occupied_mass_start(mass, zi, threshold)
            m = mass[start:]
            counts = dn[start:] * ksz.galaxy_occupation(m, zi, threshold)
            mean_host_mass = simpson(counts * m, x=m) / simpson(counts, x=m)
            expected.append(mean_host_mass / (OmegaM * RhoCrit))
        # Satellites retain the original 500-node NFW quadrature. Its
        # monopole error contributes up to 3.5e-5 to this weighted limit.
        np.testing.assert_allclose(result[tag + "_one"],
                                   np.broadcast_to(np.array(expected)[:, None], (2, 3)),
                                   rtol=5e-5, atol=0)
        np.testing.assert_array_equal(result[tag + "_total"],
                                      result[tag + "_one"] + result[tag + "_two"])


def test_two_halo_large_scale_limit_matches_existing_hod_galaxy_power(low_k_spectra):
    from core import kszfunctions as ksz

    k, z, surveys, result = low_k_spectra
    np.testing.assert_allclose(result["beta_m"], 1., rtol=2e-10, atol=0)
    # A naive finite-mass integral would miss a substantial matter fraction.
    assert np.all(result["missing_matter_bias"] > .3)
    for tag, survey in surveys.items():
        bg = ksz.beta_g(z, k, survey)
        np.testing.assert_allclose(result[tag + "_beta_g"], bg, rtol=2e-13, atol=0)
        _, pgg = ksz.Pgg2h(k[0], k[-1], survey, z, n=len(k), halo_model_bias=True)
        # The old Pgg2h provides an independent path to b_g * P_linear.
        np.testing.assert_allclose(result[tag + "_two"], pgg / bg, rtol=2e-10, atol=0)


@pytest.mark.parametrize("k,z", [([0., 1.], [3.]), ([1., 3., 4.], [3.]),
                                  ([1., 2.], [2., 4.]), ([1., 2.], []),
                                  ([1., np.nan], [3.]), ([1., 2.], [np.inf])])
def test_invalid_grids_are_rejected(k, z):
    with pytest.raises(ValueError):
        galaxy_matter_spectra(k, z, {})


def test_changed_handoff_file_is_rejected_before_recomputation(tmp_path):
    (tmp_path / "forecast_tables.npz").write_bytes(b"changed")
    (tmp_path / "metadata.json").write_text(json.dumps(dict(
        source_sha256={}, files_sha256={"forecast_tables.npz": "old hash"})))
    with pytest.raises(ValueError, match="Handoff input hash mismatch"):
        checked_handoff(tmp_path)
