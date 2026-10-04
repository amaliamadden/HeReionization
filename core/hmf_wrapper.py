import sys
import os

#parent directory
sys.path.insert(0, os.path.abspath('..'))


from core.my_units import *
from core.preamble import *
import scipy
from scipy.interpolate import RegularGridInterpolator

from astropy import units as astro_units
from hmf import MassFunction 
from core.cosmology import (
    CMB_TEMPERATURE_K,
    EFFECTIVE_NEUTRINO_SPECIES,
    H0_KM_S_MPC,
    OMEGA_B,
    OMEGA_M,
    SCALAR_SPECTRAL_INDEX,
    SIGMA8,
    SUM_NEUTRINO_MASS_EV,
    configure_camb_params,
)
from core.redshift_ordering import (
    redshift_axis_signature,
    redshift_axis_signatures,
)

class Mass_Function:
    """HMF values converted at the package boundary to physical units.

    ``M_min`` and ``M_max`` are log10 masses in physical solar masses.  The
    upstream :mod:`hmf` package instead uses numerical masses in
    ``M_sun / h`` and number densities carrying positive powers of its own
    cosmological ``h``.  All conversions therefore use ``self.mf.cosmo.h``;
    they must not use the independent ``h`` constant in ``core.preamble``.
    """

    def __init__(self, z=3, M_min=7, M_max=16, dlog10m=0.01):
        self.z = z
        self.M_min = float(M_min)
        self.M_max = float(M_max)

        # Construct first so the conversion can use the HMF object's actual
        # cosmology.  Supplying every project-level parameter here prevents
        # the hmf package's Planck15 defaults from drifting from CAMB.
        self.mf = MassFunction(
            z=z,
            hmf_model="SMT",
            Mmin=self.M_min,
            Mmax=self.M_max,
            dlog10m=dlog10m,
            cosmo_params={
                "H0": H0_KM_S_MPC,
                "Om0": OMEGA_M,
                "Ob0": OMEGA_B,
                "Tcmb0": CMB_TEMPERATURE_K,
                "Neff": EFFECTIVE_NEUTRINO_SPECIES,
                "m_nu": np.array([0.0, 0.0, SUM_NEUTRINO_MASS_EV]) * astro_units.eV,
            },
            sigma_8=SIGMA8,
            n=SCALAR_SPECTRAL_INDEX,
        )
        # hmf configures its internal CAMB transfer after constructing the
        # Astropy cosmology.  Re-apply the shared contract so CAMB's helium,
        # neutrino bookkeeping, and primordial parameters cannot drift.
        configure_camb_params(self.mf.transfer.params["camb_params"])
        self.hmf_h = float(self.mf.cosmo.h)
        self.mf.update(
            Mmin=self.M_min + np.log10(self.hmf_h),
            Mmax=self.M_max + np.log10(self.hmf_h),
        )
        self._sync_physical_outputs()

    def _sync_physical_outputs(self):
        """Copy native HMF arrays into physical-Mpc/physical-mass units."""

        self.m = self.mf.m / self.hmf_h * MSolar
        self.dndm = self.mf.dndm * self.hmf_h**4 * MSolar**(-1) * Mpc**(-3)
        self.dndlnm = self.mf.dndlnm * self.hmf_h**3 * Mpc**(-3)
        self.dndlog10m = self.mf.dndlog10m * self.hmf_h**3 * Mpc**(-3)

    def update(self, z):
        # Update the internal MassFunction instance
        self.mf.update(z=z)
        # Update other attributes based on the MassFunction instance
        self.z=z
        self._sync_physical_outputs()
        return self

    


#-------------------------------------#

#### GENERATE HMF ARRAYS ####

_mf100 = Mass_Function()
_mass_array = _mf100.m
_logmass_array = np.log10(_mass_array)
_z_interp_values = np.linspace(0.5,8.0,100)
_dndm_arrays = []
_dndlog10m_arrays = []

for z in _z_interp_values:
    _mf100.update(z=z)
    _dndm_arrays.append(_mf100.dndm)
    _dndlog10m_arrays.append(_mf100.dndlog10m)

_dndm_array = np.array(_dndm_arrays)
_dndlog10m_array = np.array(_dndlog10m_arrays)
_hmf_redshift_signatures = redshift_axis_signatures(
    _z_interp_values,
    convention="latest_first",
    dndm=_dndm_array,
    dndlog10m=_dndlog10m_array,
)

# Define the grid points
_m_points = (_z_interp_values, _mass_array)
_log10m_points = (_z_interp_values, np.log10(_mass_array))

# Create the interpolator
_dndm_interpolator = RegularGridInterpolator(_m_points, _dndm_array)
_dndlog10m_interpolator = RegularGridInterpolator(_log10m_points, _dndlog10m_array)

def mass_function_interp(z_values):

    # Ensure z_values is at least 1-dimensional
    z_values = np.atleast_1d(z_values)
    
    # Create pairs of z_values and mass_array
    z_pairs = np.repeat(z_values[:, np.newaxis], len(_mass_array), axis=1)
    mass_pairs = np.tile(_mass_array, len(z_values)).reshape(len(z_values), -1)
    
    # Combine z_values and mass_array pairs
    points_to_interpolate = np.stack((z_pairs, mass_pairs), axis=-1)    
    redshift_axis_signatures(
        z_values,
        redshift_mesh=z_pairs,
        mass_mesh=mass_pairs,
        interpolation_points=points_to_interpolate,
    )
    
    # Interpolate the mass function at all z values
    interped_values = _dndm_interpolator(points_to_interpolate)
    redshift_axis_signature(
        interped_values,
        z_values,
        name="mass_function_interp output",
    )
    
    return interped_values


def log_mass_function_interp(z_values):

    # Ensure z_values is at least 1-dimensional
    z_values = np.atleast_1d(z_values)
    
    # Create pairs of z_values and mass_array
    z_pairs = np.repeat(z_values[:, np.newaxis], len(_logmass_array), axis=1)
    mass_pairs = np.tile(_logmass_array, len(z_values)).reshape(len(z_values), -1)
    
    # Combine z_values and mass_array pairs
    points_to_interpolate = np.stack((z_pairs, mass_pairs), axis=-1)    
    redshift_axis_signatures(
        z_values,
        redshift_mesh=z_pairs,
        logmass_mesh=mass_pairs,
        log_interpolation_points=points_to_interpolate,
    )
    
    # Interpolate the mass function at all z values
    interped_values = _dndlog10m_interpolator(points_to_interpolate)
    redshift_axis_signature(
        interped_values,
        z_values,
        name="log_mass_function_interp output",
    )
    
    return interped_values
