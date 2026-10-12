import json
from pathlib import Path

import numpy as np
from scipy.integrate import simpson

import QLFmodel.qlf_functions as qlf_functions
from core import gasprofile, hmf_wrapper, kszfunctions
from core.hmf_wrapper import Mass_Function
from core.my_units import Mpc, MSolar


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_hmf_mass_grid_is_physical_and_uses_the_objects_own_h():
    wrapped = Mass_Function(z=3, M_min=10, M_max=12, dlog10m=0.1)
    hmf_h = float(wrapped.mf.cosmo.h)

    np.testing.assert_allclose(
        wrapped.m / MSolar,
        wrapped.mf.m / hmf_h,
        rtol=1.0e-14,
    )
    np.testing.assert_allclose(wrapped.m[0] / MSolar, 1.0e10, rtol=1.0e-14)
    np.testing.assert_allclose(
        wrapped.mf.Mmin,
        10.0 + np.log10(hmf_h),
        rtol=0.0,
        atol=1.0e-14,
    )


def test_hmf_differential_abundances_have_physical_unit_conversions():
    wrapped = Mass_Function(z=3, M_min=10, M_max=12, dlog10m=0.1)
    hmf_h = float(wrapped.mf.cosmo.h)

    np.testing.assert_allclose(
        wrapped.dndm * MSolar * Mpc**3,
        wrapped.mf.dndm * hmf_h**4,
        rtol=1.0e-14,
    )
    np.testing.assert_allclose(
        wrapped.dndlnm * Mpc**3,
        wrapped.mf.dndlnm * hmf_h**3,
        rtol=1.0e-14,
    )
    np.testing.assert_allclose(
        wrapped.dndlog10m * Mpc**3,
        wrapped.mf.dndlog10m * hmf_h**3,
        rtol=1.0e-14,
    )
    np.testing.assert_allclose(wrapped.dndlnm, wrapped.m * wrapped.dndm)
    np.testing.assert_allclose(
        wrapped.dndlog10m,
        np.log(10.0) * wrapped.m * wrapped.dndm,
    )


def test_hmf_integrals_close_against_native_cumulative_quantities():
    wrapped = Mass_Function(z=3, M_min=10, M_max=18, dlog10m=0.01)
    hmf_h = float(wrapped.mf.cosmo.h)

    number_density = simpson(wrapped.dndm, x=wrapped.m)
    native_number_density = wrapped.mf.ngtm[0] * hmf_h**3 / Mpc**3
    np.testing.assert_allclose(number_density, native_number_density, rtol=1.0e-4)

    mass_density = simpson(wrapped.m * wrapped.dndm, x=wrapped.m)
    native_mass_density = wrapped.mf.rho_gtm[0] * hmf_h**2 * MSolar / Mpc**3
    np.testing.assert_allclose(mass_density, native_mass_density, rtol=1.0e-4)


def test_redshift_update_preserves_the_mass_and_unit_boundary():
    wrapped = Mass_Function(z=2, M_min=10, M_max=12, dlog10m=0.1)
    mass_before = wrapped.m.copy()
    wrapped.update(4)

    np.testing.assert_array_equal(wrapped.m, mass_before)
    np.testing.assert_allclose(
        wrapped.dndm * MSolar * Mpc**3,
        wrapped.mf.dndm * wrapped.hmf_h**4,
        rtol=1.0e-14,
    )


def test_every_downstream_halo_module_uses_the_converted_shared_mass_grid():
    for downstream_mass_grid in (
        gasprofile._mass_array,
        kszfunctions._mass_array,
        qlf_functions._mass_array,
    ):
        np.testing.assert_array_equal(downstream_mass_grid, hmf_wrapper._mass_array)


def test_native_hmf_is_constructed_and_converted_only_in_the_central_wrapper(maintained_source_inventory):
    constructor_token = "Mass" + "Function("
    legacy_mass_token = ".mf.m" + " * h"
    legacy_density_token = ".mf.dndm" + " * h**(-4)"

    inventory = maintained_source_inventory(PROJECT_ROOT)
    for path in inventory.python_paths:
        source = path.read_text()
        if constructor_token in source:
            assert path == PROJECT_ROOT / "core" / "hmf_wrapper.py"
        if path != PROJECT_ROOT / "core" / "hmf_wrapper.py":
            assert legacy_mass_token not in source, path
            assert legacy_density_token not in source, path

    for path in inventory.notebook_paths:
        notebook = json.loads(path.read_text())
        code = "\n".join(
            "".join(cell.get("source", []))
            for cell in notebook.get("cells", [])
            if cell.get("cell_type") == "code"
        )
        assert constructor_token not in code, path
        assert legacy_mass_token not in code, path
        assert legacy_density_token not in code, path
