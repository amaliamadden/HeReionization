from preamble import *
from my_units import *
from kszfunctions import *
from scipy.interpolate import RegularGridInterpolator

#### GENERATE HMF ARRAYS ####

mf100 = Mass_Function()
mass_array = mf100.m
logmass_array = np.log10(mass_array)
z_values = np.linspace(2.0,5.0,20000)
dndm_arrays = []
dndlog10m_arrays = []

for z in z_values:
    mf100.update(z=z)
    dndm_arrays.append(mf100.dndm)
    dndlog10m_arrays.append(mf100.dndlog10m)

dndm_array = np.array(dndm_arrays)
dndlog10m_array = np.array(dndlog10m_arrays)

# Define the grid points
m_points = (z_values, mass_array)
log10m_points = (z_values, np.log10(mass_array))

# Create the interpolator
dndm_interpolator = RegularGridInterpolator(m_points, dndm_array)
dndlog10m_interpolator = RegularGridInterpolator(log10m_points, dndlog10m_array)

def mass_function_interp(z_values):

    # Ensure z_values is at least 1-dimensional
    z_values = np.atleast_1d(z_values)
    
    # Create pairs of z_values and mass_array
    z_pairs = np.repeat(z_values[:, np.newaxis], len(mass_array), axis=1)
    mass_pairs = np.tile(mass_array, len(z_values)).reshape(len(z_values), -1)
    
    # Combine z_values and mass_array pairs
    points_to_interpolate = np.stack((z_pairs, mass_pairs), axis=-1)    
    
    # Interpolate the mass function at all z values
    interped_values = dndm_interpolator(points_to_interpolate)
    
    return interped_values


def log_mass_function_interp(z_values):

    # Ensure z_values is at least 1-dimensional
    z_values = np.atleast_1d(z_values)
    
    # Create pairs of z_values and mass_array
    z_pairs = np.repeat(z_values[:, np.newaxis], len(logmass_array), axis=1)
    mass_pairs = np.tile(logmass_array, len(z_values)).reshape(len(z_values), -1)
    
    # Combine z_values and mass_array pairs
    points_to_interpolate = np.stack((z_pairs, mass_pairs), axis=-1)    
    
    # Interpolate the mass function at all z values
    interped_values = dndlog10m_interpolator(points_to_interpolate)
    
    return interped_values

