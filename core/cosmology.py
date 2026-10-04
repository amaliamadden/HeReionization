"""Single source of truth for the project's cosmological parameters.

Values in this module are plain, dimensionless Python numbers (apart from the
units stated in their names).  Unit-bearing aliases used by the calculation
live in :mod:`core.my_units`.
"""

# Background cosmology
H0_KM_S_MPC = 67.8
LITTLE_H = H0_KM_S_MPC / 100.0
OMEGA_M = 0.315
OMEGA_B = 0.048
OMEGA_LAMBDA = 1.0 - OMEGA_M
OMEGA_K = 0.0

# Thermal and particle content
HELIUM_MASS_FRACTION = 0.245
CMB_TEMPERATURE_K = 2.7255
EFFECTIVE_NEUTRINO_SPECIES = 3.046
SUM_NEUTRINO_MASS_EV = 0.06

# Primordial/late-time matter-power normalization.  SCALAR_AMPLITUDE is the
# CAMB amplitude corresponding to SIGMA8 for the background cosmology above.
SCALAR_SPECTRAL_INDEX = 0.9667
SIGMA8 = 0.8159
SCALAR_AMPLITUDE = 2.060398018318883e-9

# Frequently needed physical-density combinations.
OMEGA_M_H2 = OMEGA_M * LITTLE_H**2
OMEGA_B_H2 = OMEGA_B * LITTLE_H**2


def configure_camb_params(params):
    """Apply the canonical cosmology to an existing ``camb.CAMBparams``.

    CAMB treats massive neutrinos as a separate contribution to ``omegam``.
    The temporary first call obtains that physical density before assigning
    the remainder of the declared total matter density to cold dark matter.
    """

    settings = dict(
        H0=H0_KM_S_MPC,
        ombh2=OMEGA_B_H2,
        omk=OMEGA_K,
        mnu=SUM_NEUTRINO_MASS_EV,
        nnu=EFFECTIVE_NEUTRINO_SPECIES,
        YHe=HELIUM_MASS_FRACTION,
        TCMB=CMB_TEMPERATURE_K,
    )
    params.set_cosmology(omch2=0.0, **settings)
    omega_cdm_h2 = OMEGA_M_H2 - OMEGA_B_H2 - float(params.omnuh2)
    if omega_cdm_h2 <= 0:
        raise ValueError("canonical cosmology gives a non-positive CDM density")
    params.set_cosmology(omch2=omega_cdm_h2, **settings)
    params.InitPower.set_params(
        As=SCALAR_AMPLITUDE,
        ns=SCALAR_SPECTRAL_INDEX,
    )
    return params
