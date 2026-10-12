from pathlib import Path

import numpy as np
import pytest

import QLFmodel.bubble_profiles as bubble_profiles
import QLFmodel.qlf_functions as qlf_functions
import QLFmodel.qlf_interpolated as qlf_interpolated
from core import gasprofile, hmf_wrapper, preamble
from core.kszfunctions import NFW_FT
from core.my_units import L_sun, Mpc, MSolar
from core.surveyclass import megamapper


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _assert_reversal_covariant(function, redshifts, *args):
    forward = np.asarray(function(redshifts, *args))
    reversed_result = np.asarray(function(redshifts[::-1], *args))
    np.testing.assert_allclose(forward, reversed_result[::-1], rtol=1.0e-10)


def test_elementwise_cosmology_functions_are_redshift_reversal_covariant():
    redshifts = np.array([4.0, 3.0, 2.0])

    for function in (
        preamble.H,
        preamble.chi,
        preamble.growth_factor,
        preamble.growth_factor2,
        preamble.ne_tot,
        preamble.dt2dz,
    ):
        _assert_reversal_covariant(function, redshifts)


@pytest.mark.parametrize(
    "function",
    (
        preamble.H,
        preamble.chi,
        preamble.growth_factor,
        preamble.growth_factor2,
        preamble.ne_tot,
        preamble.dt2dz,
    ),
)
def test_elementwise_cosmology_functions_reject_an_unordered_redshift_axis(function):
    with pytest.raises(AssertionError, match="redshifts must be strictly monotonic"):
        function(np.array([3.0, 1.0, 2.0]))


def test_interpolated_scientific_arrays_preserve_requested_redshift_order():
    redshifts = np.array([4.0, 3.0, 2.0])

    _assert_reversal_covariant(hmf_wrapper.mass_function_interp, redshifts)
    _assert_reversal_covariant(hmf_wrapper.log_mass_function_interp, redshifts)
    _assert_reversal_covariant(megamapper.Mg, redshifts)
    _assert_reversal_covariant(megamapper.log10_mstellar_thr, redshifts)
    _assert_reversal_covariant(megamapper.ng, redshifts)
    _assert_reversal_covariant(megamapper.bg, redshifts)
    _assert_reversal_covariant(
        qlf_interpolated.dndlogL,
        redshifts,
        np.array([1.0e10, 1.0e12]) * L_sun,
    )
    _assert_reversal_covariant(bubble_profiles.lambda0_mpc, redshifts)
    _assert_reversal_covariant(bubble_profiles.lambda_half_mpc, redshifts)


def test_gas_profile_cosmology_helpers_preserve_redshift_order():
    redshifts = np.array([4.0, 3.0, 2.0])
    mass = 1.0e12 * MSolar

    _assert_reversal_covariant(gasprofile.critical_density, redshifts)

    forward_radius = gasprofile.r200c(mass, redshifts)
    reversed_radius = gasprofile.r200c(mass, redshifts[::-1])
    np.testing.assert_allclose(forward_radius, reversed_radius[::-1], rtol=1.0e-12)

    forward = gasprofile.eta_simba50(mass, redshifts)
    reversed_result = gasprofile.eta_simba50(mass, redshifts[::-1])
    np.testing.assert_allclose(forward, reversed_result[::-1], rtol=1.0e-12)


def test_nfw_transform_preserves_the_order_of_its_redshift_coordinate():
    redshifts = np.array([4.0, 3.0, 2.0])
    masses = np.array([1.0e12]) * MSolar
    wavenumbers = np.array([0.02, 0.1]) / Mpc

    forward = NFW_FT(wavenumbers, masses, redshifts)
    reversed_result = NFW_FT(wavenumbers, masses, redshifts[::-1])

    np.testing.assert_allclose(forward, reversed_result[::-1], rtol=1.0e-12)


def test_ionization_capping_is_independent_of_input_permutation():
    first_z, first_xe = qlf_functions.xe_capped(3, [2.0, 4.0, 3.0])
    second_z, second_xe = qlf_functions.xe_capped(3, [3.0, 2.0, 4.0])

    np.testing.assert_array_equal(first_z, second_z)
    np.testing.assert_allclose(first_xe, second_xe)
    assert np.all(np.diff(first_z) < 0)


def test_module_level_redshift_tables_have_explicit_signatures():
    assert preamble.chi_redshift_signature.orientation == -1
    assert all(
        signature.orientation == -1
        for signature in hmf_wrapper._hmf_redshift_signatures.values()
    )
    assert all(
        signature.orientation == -1
        for signature in megamapper.redshift_signatures.values()
    )
    assert all(
        signature.orientation == -1
        for signature in qlf_interpolated.qlf_table_redshift_signatures.values()
    )
    assert all(
        signature.orientation == -1
        for signature in qlf_interpolated.qlf_slope_redshift_signatures.values()
    )
    assert qlf_functions.ionization_history_redshift_signature.orientation == +1


def test_qlf_model_records_every_internal_redshift_axis(monkeypatch):
    redshifts = np.array([4.0, 3.0, 2.0])
    ionized_fraction = np.array([0.1, 0.2, 0.3])
    volume_edges = np.array([0.0, 0.5, 1.5, 2.5, 3.5]) * Mpc**3
    volumes = np.tile(np.arange(4, dtype=float) * Mpc**3, (3, 1))
    probabilities = np.full((3, 4), 0.25 / Mpc**3)
    masses = np.array([1.0e11, 1.0e12, 1.0e13]) * MSolar

    monkeypatch.setattr(
        qlf_functions.bubble_pdf,
        "extract_bubble_pdf",
        lambda *args, **kwargs: (
            masses[0],
            redshifts,
            3.0,
            ionized_fraction,
            volume_edges,
            volumes,
            probabilities,
        ),
    )
    monkeypatch.setattr(qlf_functions, "_mass_array", masses)
    monkeypatch.setattr(
        qlf_functions,
        "mass_function_interp",
        lambda z: np.ones((len(np.atleast_1d(z)), len(masses))),
    )
    monkeypatch.setattr(
        qlf_functions,
        "log_mass_function_interp",
        lambda z: np.ones((len(np.atleast_1d(z)), len(masses))),
    )
    monkeypatch.setattr(
        qlf_functions,
        "halo_bias",
        lambda z, m: np.ones((len(np.atleast_1d(z)), len(m))),
    )

    model = qlf_functions.QLF_model(
        "synthetic.csv",
        dV=1.0,
        nV=100,
        bubble_profile="top_hat",
    )
    np.testing.assert_array_equal(model.xe, model.x_HeIII)
    np.testing.assert_allclose(
        model.helium_electron_fraction,
        qlf_functions.nHe / (qlf_functions.nH + 2*qlf_functions.nHe),
    )

    class Experiment:
        fsky = 0.5

        @staticmethod
        def ng(z):
            return np.ones(len(np.atleast_1d(z)))

        @staticmethod
        def log10_mstellar_thr(z):
            # Low enough that every synthetic halo hosts a central.
            return np.full(len(np.atleast_1d(z)), 8.0)

    k = np.array([0.02, 0.05, 0.1]) / Mpc
    monkeypatch.setattr(
        qlf_functions,
        "beta_g",
        lambda z, karray, experiment: np.ones((len(z), len(karray))),
    )
    monkeypatch.setattr(
        model.ps,
        "lin_spec",
        lambda z, kmin, kmax, n: (k, np.ones((len(z), len(k)))),
    )

    model.Pge1h(k, Experiment())
    model.beta_He(k)
    model.Pge2h(k, Experiment())

    expected = {
        "x_HeIII",
        "xe",
        "PV0",
        "F",
        "PR0",
        "R_eff",
        "V_eff",
        "dR_eff",
        "PR",
        "dndm",
        "dndlogm",
        "halo_bias",
        "xtot",
        "number_density",
        "X_poisson",
        "x_HeIII_poisson",
        "xe_poisson",
        "bubble_R_norm",
        "bubble_R_integral",
        "Pge1h",
        "beta_He",
        "Pge2h",
    }
    assert expected <= model.redshift_signatures.keys()
    assert all(
        signature.orientation == +1
        for signature in model.redshift_signatures.values()
    )


def test_all_vector_redshift_python_boundaries_are_instrumented():
    boundaries = {
        "core/preamble.py": [
            "H",
            "chi",
            "growth_factor",
            "growth_factor2",
            "ne_tot",
            "dt2dz",
        ],
        "core/camb_wrapper.py": ["lin_spec", "nl_spec", "f"],
        "core/gasprofile.py": [
            "critical_density",
            "r200c",
            "eta_simba50",
            "Pge1h",
            "Pge2h",
        ],
        "core/hmf_wrapper.py": ["mass_function_interp", "log_mass_function_interp"],
        "core/kszfunctions.py": [
            "NFW_FT",
            "sigma_2",
            "halo_bias",
            "beta_g",
            "Pgg1h",
            "Pgg2h",
            "Pgv2h",
            "KSZ_coeff",
            "SNR",
            "Delta_Pge",
        ],
        "core/surveyclass.py": ["GalaxySurvey"],
        "QLFmodel/bubble_pdf.py": ["extract_bubble_pdf"],
        "QLFmodel/bubble_profiles.py": ["lambda0_mpc", "lambda_half_mpc"],
        "QLFmodel/qlf_functions.py": ["xe_capped", "N_M_V", "QLF_model"],
        "QLFmodel/qlf_interpolated.py": ["dndlogL"],
    }

    for relative_path, names in boundaries.items():
        source = (PROJECT_ROOT / relative_path).read_text()
        assert "redshift_" in source
        for name in names:
            assert f"{name}" in source
