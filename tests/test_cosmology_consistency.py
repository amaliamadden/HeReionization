import ast
import json
from pathlib import Path

import numpy as np

from core.cosmology import (
    CMB_TEMPERATURE_K,
    EFFECTIVE_NEUTRINO_SPECIES,
    HELIUM_MASS_FRACTION,
    H0_KM_S_MPC,
    LITTLE_H,
    OMEGA_B,
    OMEGA_LAMBDA,
    OMEGA_M,
    SCALAR_AMPLITUDE,
    SCALAR_SPECTRAL_INDEX,
    SIGMA8,
    SUM_NEUTRINO_MASS_EV,
)
from core.my_units import (
    Hubble0,
    KiloMeter,
    Kelvin,
    Mpc,
    OmegaB,
    OmegaLambda,
    OmegaM,
    RhoCrit,
    Second,
    TCMB0,
    Yp,
    amu,
    nH,
    nHe,
)


def test_unit_bearing_cosmology_aliases_match_the_canonical_values(maintained_source_inventory):
    np.testing.assert_allclose(Hubble0, H0_KM_S_MPC*KiloMeter/Second/Mpc)
    np.testing.assert_allclose(Hubble0/(100*KiloMeter/Second/Mpc), LITTLE_H)
    np.testing.assert_allclose(OmegaM, OMEGA_M)
    np.testing.assert_allclose(OmegaB, OMEGA_B)
    np.testing.assert_allclose(OmegaLambda, OMEGA_LAMBDA)
    np.testing.assert_allclose(Yp, HELIUM_MASS_FRACTION)
    np.testing.assert_allclose(TCMB0/Kelvin, CMB_TEMPERATURE_K)

    # Guard Python and notebook code against reintroducing a local numeric
    # version of any legacy cosmology name.  Aliases to the canonical module
    # remain valid; literal assignments do not.
    root = Path(__file__).resolve().parents[1]
    legacy_names = {
        "h", "H0", "Hubble0", "hubble0", "OmegaM", "OmegaB",
        "OmegaLambda", "Yp", "TCMB0",
    }
    offenders = []

    def inspect_source(label, source):
        tree = ast.parse(source, filename=label)
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            value = node.value
            target_names = {target.id for target in targets if isinstance(target, ast.Name)}
            if target_names & legacy_names and isinstance(value, (ast.Constant, ast.UnaryOp)):
                offenders.append(f"{label}:{node.lineno}:{sorted(target_names & legacy_names)}")

    inventory = maintained_source_inventory(root)
    for path in inventory.python_paths:
        inspect_source(str(path.relative_to(root)), path.read_text())
    for path in inventory.notebook_paths:
        notebook = json.loads(path.read_text())
        for cell_index, cell in enumerate(notebook.get("cells", [])):
            if cell.get("cell_type") == "code":
                inspect_source(
                    f"{path.relative_to(root)}:cell-{cell_index}",
                    "".join(cell.get("source", [])),
                )

    assert not offenders, "local numeric cosmology assignments found: " + ", ".join(offenders)


def test_hydrogen_and_helium_number_densities_use_the_same_baryon_density():
    np.testing.assert_allclose(nH, OMEGA_B*(1-HELIUM_MASS_FRACTION)*RhoCrit/amu)
    np.testing.assert_allclose(nHe, OMEGA_B*HELIUM_MASS_FRACTION*RhoCrit/(4*amu))


def test_camb_uses_the_canonical_background_and_power_normalization():
    import camb

    from core.camb_wrapper import Power_Spectra

    spectrum = Power_Spectra()
    pars = spectrum.pars
    np.testing.assert_allclose(pars.H0, H0_KM_S_MPC)
    np.testing.assert_allclose(spectrum.camb_h, LITTLE_H)
    np.testing.assert_allclose(pars.omegam, OMEGA_M)
    np.testing.assert_allclose(pars.omegab, OMEGA_B)
    np.testing.assert_allclose(pars.TCMB, CMB_TEMPERATURE_K)
    np.testing.assert_allclose(pars.N_eff, EFFECTIVE_NEUTRINO_SPECIES)
    np.testing.assert_allclose(pars.YHe, HELIUM_MASS_FRACTION)
    np.testing.assert_allclose(pars.InitPower.As, SCALAR_AMPLITUDE)
    np.testing.assert_allclose(pars.InitPower.ns, SCALAR_SPECTRAL_INDEX)

    pars.set_matter_power(redshifts=[0.0], kmax=2.0)
    results = camb.get_results(pars)
    np.testing.assert_allclose(results.get_sigma8()[0], SIGMA8, rtol=5e-5)


def test_hmf_uses_the_canonical_background_and_power_normalization():
    from core.hmf_wrapper import Mass_Function

    wrapped = Mass_Function(z=3.0, M_min=10.0, M_max=10.2, dlog10m=0.1)
    cosmology = wrapped.mf.cosmo
    np.testing.assert_allclose(cosmology.H0.value, H0_KM_S_MPC)
    np.testing.assert_allclose(cosmology.h, LITTLE_H)
    np.testing.assert_allclose(cosmology.Om0, OMEGA_M)
    np.testing.assert_allclose(cosmology.Ob0, OMEGA_B)
    np.testing.assert_allclose(cosmology.Tcmb0.value, CMB_TEMPERATURE_K)
    np.testing.assert_allclose(cosmology.Neff, EFFECTIVE_NEUTRINO_SPECIES)
    np.testing.assert_allclose(np.sum(cosmology.m_nu.value), SUM_NEUTRINO_MASS_EV)
    np.testing.assert_allclose(wrapped.mf.sigma_8, SIGMA8)
    np.testing.assert_allclose(wrapped.mf.n, SCALAR_SPECTRAL_INDEX)

    transfer_params = wrapped.mf.transfer.params["camb_params"]
    np.testing.assert_allclose(transfer_params.H0, H0_KM_S_MPC)
    np.testing.assert_allclose(transfer_params.omegam, OMEGA_M)
    np.testing.assert_allclose(transfer_params.omegab, OMEGA_B)
    np.testing.assert_allclose(transfer_params.TCMB, CMB_TEMPERATURE_K)
    np.testing.assert_allclose(transfer_params.N_eff, EFFECTIVE_NEUTRINO_SPECIES)
    np.testing.assert_allclose(transfer_params.YHe, HELIUM_MASS_FRACTION)
    np.testing.assert_allclose(transfer_params.InitPower.As, SCALAR_AMPLITUDE)
    np.testing.assert_allclose(transfer_params.InitPower.ns, SCALAR_SPECTRAL_INDEX)
