import sys
import os

#parent directory
sys.path.insert(0, os.path.abspath('..'))

from core.preamble import *
from core.my_units import *
from scipy.interpolate import RegularGridInterpolator
from core.camb_wrapper import *
from core. hmf_wrapper import *
from core.hmf_wrapper import _mass_array, _dndlog10m_arrays
    
#### NFW PROFILE ####

#position space NFW density profile
def NFW_rho_r(r, m, z, A=7.85, alpha = -0.081, beta = -0.71, Delta_c=200):
    h=0.7
    rho_c =  3 * H(z)**2 / (8 * np.pi * GN)
    r_vir = (m / (200 * rho_c * 4/3 * np.pi))**(1/3)
    c_m = A * (m / (2*10**(12)*h**(-1)*MSolar))**alpha * (1+z)**beta
    rs = r_vir / c_m
    delta_c = Delta_c / 3 * c_m**3 / (np.log(1+c_m)-c_m/(1+c_m))
    rho_s = delta_c * rho_c
    return rho_s / ((r/rs)*(1+r/rs)**2)


#fourier transform of NFW profile
def NFW_FT(k_vals, m, z, A=7.85, alpha = -0.081, beta = -0.71, Delta_c=200):
    z = np.atleast_1d(z)
    m = m[np.newaxis,:]
    rho_c = (3 * H(z)**2 / (8 * np.pi * GN))[:, np.newaxis]
    r_vir = (m / (200 * rho_c * 4/3 * np.pi))**(1/3)
    c_m = A * (m / (2*10**(12)*h**(-1)*MSolar))**alpha * (1+z[:,np.newaxis])**beta
    rs = (r_vir / c_m)[:, :, np.newaxis, np.newaxis]
    delta_c = Delta_c / 3 * c_m**3 / (np.log(1+c_m)-c_m/(1+c_m))
    rho_s = (delta_c * rho_c)[:, :, np.newaxis, np.newaxis]

    def rho_r(r):
        return rho_s / ((r/rs)*(1+r/rs)**2)
    
    r_vals = np.logspace(-5, np.log10(r_vir), 500)[:,:,:, np.newaxis]
    k_vals = k_vals[np.newaxis, np.newaxis, np.newaxis, :] 
    m = m[:,  np.newaxis, np.newaxis]
    #now ensure everything has the right shape
    m = np.transpose(m, (0,3,2,1))
    r_vals = np.transpose(r_vals, (1,2,0,3))

    integrand = 4 * np.pi * r_vals**2 * np.sinc(k_vals * r_vals) * rho_r(r_vals) / m
 
    ft = simpson(y=integrand, x=r_vals, axis=2)

    return ft


def NFW_FT2(k_vals, m, z, A=7.85, alpha = -0.081, beta = -0.71, Delta_c=200):
    rho_c = 3 * H(z)**2 / (8 * np.pi * GN)
    r_vir = (m / (200 * rho_c * 4/3 * np.pi))**(1/3)
    c_m = A * (m / (2*10**(12)*h**(-1)*MSolar))**alpha * (1+z)**beta
    rs = (r_vir / c_m)[np.newaxis, np.newaxis, :]
    delta_c = Delta_c / 3 * c_m**3 / (np.log(1+c_m)-c_m/(1+c_m))
    rho_s = (delta_c * rho_c)[np.newaxis, np.newaxis, :]

    def rho_r(r):
        return rho_s / ((r/rs)*(1+r/rs)**2)
    
    r_vals = np.logspace(-5, np.log10(r_vir), 100)[np.newaxis, :]
    
    integrand = 4*np.pi*r_vals**2*np.sinc(k_vals[:, np.newaxis,np.newaxis] * r_vals) * rho_r(r_vals) / m
 
    ft = simpson(y=integrand, x=r_vals, axis=1)

    return ft



ps = Power_Spectra()


#-------------------------------------#
    
#### BIAS PARAMETERS ####

def sigma_2(zarray, marray):

    zarray = np.atleast_1d(zarray)
    marray = np.atleast_1d(marray)
    rho_m = OmegaM*RhoCrit*(1+zarray)**3
    kmin = 10**(-3)*Mpc**-1
    kmax = 10**2*Mpc**-1
    karray, parray = ps.lin_spec(zarray, kmin, kmax)
    Rh = (3 / (4*np.pi) * marray[np.newaxis, np.newaxis, :]/rho_m[:, np.newaxis, np.newaxis])**(1/3)
    integrand = (karray**2)[np.newaxis, :, np.newaxis] * parray[:, :, np.newaxis] *(W(karray[np.newaxis, :, np.newaxis], Rh)**2)
    integrated_values = 1/(2*np.pi**2)*simpson(y=integrand, x=karray, axis=1) 
    
    return integrated_values



#Sheth-Tormen halo bias
def halo_bias(zarray, marray):
    zarray = np.atleast_1d(zarray)
    marray = np.atleast_1d(marray)
    dc0 = 1.686
    def dc(z):
        return dc0/growth_factor(z)
    sigma2 = sigma_2(zarray, marray)
    p=0.3
    a=0.75
    dc = dc(zarray)[:,np.newaxis]
    return 1+1/dc*(a*dc**2/sigma2-1)+2*p/dc*(1+(a*dc**2/sigma2)**p)**(-1)

#beta_galaxy, becomes galaxy bias as k->0
#axes are (z,m,k)
def beta_g(zarray, kspace, experiment):
    Mg = experiment.Mg(zarray)
    m = _mass_array
    i_array = find_closest_index(Mg, m)
    dndm = mass_function_interp(zarray)
    
    num_redshifts = len(zarray)

    for z_index in range(num_redshifts):
        i_value = i_array[z_index]
        # Set the first i entries of dndm_matrix and marray to 0
        dndm[z_index,:i_value-1] = 0
    
    b = halo_bias(zarray, m)
    NFW = NFW_FT(kspace, m, zarray)

    b = b[:,:,np.newaxis]
    dndm = dndm[:,:,np.newaxis]
    Mg = Mg[:,np.newaxis,np.newaxis]

    integral2 = simpson(y=dndm*m[np.newaxis,:,np.newaxis]/Mg, x=m, axis=1)
    integral1 = simpson(y=dndm*m[np.newaxis,:,np.newaxis]/Mg * b * NFW, x=m, axis=1)
    result = (integral1/integral2)
    
    return  result



#-------------------------------------#
    
#### HALO MODEL POWER SPECTRA ####

#Pgg 1-halo:
def Pgg1h(kmin, kmax, experiment, zarray, n=100):
    kspace = np.logspace(np.log10(kmin), np.log10(kmax), n)
    m =_mass_array
    dndm = mass_function_interp(zarray)

    ng = experiment.ng(zarray)
    Mg = experiment.Mg(zarray)
    i_array = find_closest_index(Mg, m)

    integral = []
    for i,z in enumerate(zarray):
        j = i_array[i]
        integrand1 = dndm[i,j:]* (m[j:] / m[j]) *((m[j:] / m[j]) -1)
        integrand2 = NFW_FT(kspace, m[j:], z)[0]
        integral.append(simpson(y=integrand1[:, np.newaxis]*integrand2**2, x=m[j:], axis=0))
        
    integral = np.array(integral)
    Pgg1h = ((ng[:,np.newaxis]**-2 * integral+1/ng[:,np.newaxis]))

    return kspace, Pgg1h


#Pgg 2-halo:
def Pgg2h(kmin, kmax, experiment, zarray, bv=1, n=100):

    np.sort(zarray)

    #Linear spectra
    karray, parray = ps.lin_spec(zarray, kmin, kmax, n=n)

    bg = experiment.bg(zarray)

    # Calculate the velocity power spectrum Pgv2h
    Pgg2h = (bg**2)[:, np.newaxis] * parray

    return karray, Pgg2h


#Pgv
def Pgv2h(kmin, kmax, experiment, zarray, bv=1, n=100):

    np.sort(zarray)

    karray, parray = ps.lin_spec(zarray, kmin, kmax, n=n)
    f = ps.f(zarray, kmin, kmax)
    Hubble = H(zarray)
    bg = experiment.bg(zarray)
    Pgv = (bv * (1 / (1 + zarray[:, np.newaxis]) * (f[:, np.newaxis] * Hubble[:, np.newaxis]) / karray[np.newaxis, :]) * (bg[:, np.newaxis]+f[:, np.newaxis]) * parray)

    return karray, Pgv

