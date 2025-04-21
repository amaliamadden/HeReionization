import sys
import os

#parent directory
sys.path.insert(0, os.path.abspath('..'))


from core.my_units import *
from core.preamble import *
import scipy
from scipy.interpolate import RegularGridInterpolator

from hmf import MassFunction 

class Mass_Function:
    def __init__(self, z=3, M_min=7, M_max=16, dlog10m=0.01):
        self.z = z
        M_min = -np.log10(h)+M_min
        M_max = -np.log10(h)+M_max
        self.mf = MassFunction(z=z, hmf_model="SMT", Mmin=M_min, Mmax = M_max, dlog10m=dlog10m)
        self.m = self.mf.m * h * MSolar
        self.dndm = self.mf.dndm * h**(-4) * MSolar**(-1) * Mpc**(-3)
        self.dndlnm = self.mf.dndlnm * h**(-3) *  Mpc**(-3)
        self.dndlog10m = self.mf.dndlog10m * h**(-3) *  Mpc**(-3)

    def update(self, z):
        # Update the internal MassFunction instance
        self.mf.update(z=z)
        # Update other attributes based on the MassFunction instance
        self.z=z
        self.m = self.mf.m * h * MSolar
        self.dndm = self.mf.dndm * h**(-4) * MSolar**(-1) * Mpc**(-3)
        self.dndlnm = self.mf.dndlnm * h**(-3) *  Mpc**(-3)
        self.dndlog10m = self.mf.dndlog10m * h**(-3) *  Mpc**(-3)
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
    
    # Interpolate the mass function at all z values
    interped_values = _dndm_interpolator(points_to_interpolate)
    
    return interped_values


def log_mass_function_interp(z_values):

    # Ensure z_values is at least 1-dimensional
    z_values = np.atleast_1d(z_values)
    
    # Create pairs of z_values and mass_array
    z_pairs = np.repeat(z_values[:, np.newaxis], len(_logmass_array), axis=1)
    mass_pairs = np.tile(_logmass_array, len(z_values)).reshape(len(z_values), -1)
    
    # Combine z_values and mass_array pairs
    points_to_interpolate = np.stack((z_pairs, mass_pairs), axis=-1)    
    
    # Interpolate the mass function at all z values
    interped_values = _dndlog10m_interpolator(points_to_interpolate)
    
    return interped_values
