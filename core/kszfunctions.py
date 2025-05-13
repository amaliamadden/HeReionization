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

_mass_array = deepcopy(_mass_array)
_dndlog10m_arrays = deepcopy(_dndlog10m_arrays)
    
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
    zarray = np.sort(zarray)[::-1]
    kspace = np.logspace(np.log10(kmin), np.log10(kmax), n)
    m =deepcopy(_mass_array)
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

    zarray = np.sort(zarray)[::-1]

    #Linear spectra
    karray, parray = ps.lin_spec(zarray, kmin, kmax, n=n)

    bg = experiment.bg(zarray)

    Pgg2h = (bg**2)[:, np.newaxis] * parray

    return karray, Pgg2h


#Pgv
def Pgv2h(kmin, kmax, experiment, zarray, bv=1, n=100):

    zarray = np.sort(zarray)[::-1]

    karray, parray = ps.lin_spec(zarray, kmin, kmax, n=n)
    f = ps.f(zarray, kmin, kmax)
    Hubble = H(zarray)
    bg = experiment.bg(zarray)
    Pgv = (bv * (1 / (1 + zarray[:, np.newaxis]) * (f[:, np.newaxis] * Hubble[:, np.newaxis]) / karray[np.newaxis, :]) * (bg[:, np.newaxis]+f[:, np.newaxis]) * parray)

    return karray, Pgv


#-------------------------------------#
    
#### SNR ####

def KSZ_coeff(bubble_model):
    xe = bubble_model.xe
    z = bubble_model.z
    tau = 0.038 #does not currently include z dependence of tau
    return -TCMB0 * SigmaThompson * nH * (2+xe) * np.exp(-tau) * (1 + z)**2


def SNR(galaxy_survey, cmb_experiment, bubble_model, nbins=7, kSmin = 10**(-2)*Mpc**(-1), kSmax = 3*Mpc**(-1), logbins=True):
    
    zarray = bubble_model.z
    ng = galaxy_survey.ng(zarray)

    # Create mask where ng(zarray) > 0
    mask = ng > 0


    # Slice zarray using the mask
    zarray = zarray[mask]

    nz = len(zarray)

    ##### k short part starts here!

    nkpoints=30 # number of k points per ks bin
    kvecsize = nkpoints*nbins

    #if logbins:
        #ksvector = np.logspace(np.log10(kSmin), np.log10(kSmax), nkpoints*nbins)
    #else:
        #ksvector = np.linspace(kSmin, kSmax, nkpoints*nbins)
    ksvector = np.logspace(np.log10(kSmin), np.log10(kSmax), nkpoints*nbins)
    ksmatrix = ksvector.reshape((nbins, nkpoints))
    ksav = np.mean(ksmatrix, axis=1)
    
    kLmax = np.min(ksmatrix, axis=1)/3
    kLmin = 10**(-3)*Mpc**(-1)

    Pgg_tot =  Pgg1h(kSmin, kSmax, galaxy_survey, zarray, n=kvecsize)[1] + Pgg2h(kSmin, kSmax, galaxy_survey, zarray, n=kvecsize)[1]
    #Pge0 = Pge_0(ksav, 1, 5*10**12 * MSolar, 0.5*Mpc) #need to add redshift dependence here

    l = chi(zarray)[:,np.newaxis]*ksvector[np.newaxis,:]
    ClTT = cmb_experiment.ClTT(l.ravel()).reshape(l.shape)
    PgeHe = bubble_model.Pge1h(ksav, galaxy_survey)+bubble_model.Pge2h(ksav, galaxy_survey)
    PgeHe = PgeHe[mask]
    
    y_vals = ksvector[np.newaxis, :] * (ClTT)**-1 * Pgg_tot**-1
    y_vals = y_vals.reshape(nz, nbins, nkpoints)
    ksmatrix_reshaped = ksmatrix[np.newaxis,:,:]
    integrated_yvalues = simpson(y=y_vals, x=ksmatrix_reshaped, axis=2)

    ks_z_array = (PgeHe**2 * integrated_yvalues)

    ###### k long part starts here!

    kLmaxmax = np.max(kLmax)
    kl_space = np.logspace(np.log10(kLmin), np.log10(kLmaxmax), 50)
    Pgg_totkl =  Pgg1h(kLmin, kLmaxmax, galaxy_survey, zarray, n=50)[1] + Pgg2h(kLmin, kLmaxmax, galaxy_survey, zarray, n=50)[1]
    Pgv = Pgv2h(kLmin, kLmaxmax, galaxy_survey, zarray, n=50)[1]
    kl_integrand = kl_space[np.newaxis, :]**2 * Pgv**2 / Pgg_totkl
    kl_integrand_repeated = np.tile(kl_integrand[:, np.newaxis, :], (1, nbins, 1))
    
    mask2 = kl_space < kLmax[:,np.newaxis]
    masked_array = kl_integrand_repeated * mask2[np.newaxis, :, :]
    kl_int = simpson(y=masked_array, x=kl_space, axis=2)  
    coeff = KSZ_coeff(bubble_model=bubble_model)
    coeff = coeff[mask]
    outer_zarray = (coeff**2 * 1/H(zarray))[:,np.newaxis] * kl_int

    ##### putting everything together

    integrand = outer_zarray*ks_z_array
    ks_bins_integrated = np.trapz(integrand, zarray, axis=0)
    SNR2_bin = galaxy_survey.fsky / (12*np.pi**3) * -ks_bins_integrated

    return SNR2_bin





#### DELTA PGE #####

def Delta_Pge(galaxy_survey, cmb_experiment, bubble_model, nbins=7, kSmin = 10**(-2)*Mpc**(-1), kSmax = 3*Mpc**(-1), logbins=True):

    zarray = bubble_model.z
    nz = len(zarray)

    ##### k short part starts here!

    nkpoints=30 # number of k points per ks bin
    kvecsize = nkpoints*nbins

    # #linear binning is currently broken
    #if logbins:
        #ksvector = np.logspace(np.log10(kSmin), np.log10(kSmax), nkpoints*nbins)
    #else:
        #ksvector = np.linspace(kSmin, kSmax, nkpoints*nbins)
    ksvector = np.logspace(np.log10(kSmin), np.log10(kSmax), nkpoints*nbins)
    ksmatrix = ksvector.reshape((nbins, nkpoints))
    ksav = np.mean(ksmatrix, axis=1)

    kLmax = np.min(ksmatrix, axis=1)/3
    kLmin = 10**(-3)*Mpc**(-1)

    # print("Pgg1h", Pgg1h(kSmin, kSmax, galaxy_survey, zarray, n=kvecsize)[1])
    # print("Pgg2h", Pgg2h(kSmin, kSmax, galaxy_survey, zarray, n=kvecsize)[1])
    pgg1h = Pgg1h(kSmin, kSmax, galaxy_survey, zarray, n=kvecsize)
    pgg2h = Pgg2h(kSmin, kSmax, galaxy_survey, zarray, n=kvecsize)
    npt.assert_allclose(ksvector, pgg1h[0])   # raises AssertionError if different
    npt.assert_allclose(ksvector, pgg2h[0])
    Pgg_tot =  pgg1h[1] + pgg2h[1]
    #Pge0 = Pge_0(ksav, 1, 5*10**12 * MSolar, 0.5*Mpc) #need to add redshift dependence here

    l = chi(zarray)[:,np.newaxis]*ksvector[np.newaxis,:]
    ClTT = cmb_experiment.ClTT(l.ravel()).reshape(l.shape)
    PgeHe = bubble_model.Pge1h(ksav, galaxy_survey)+bubble_model.Pge2h(ksav, galaxy_survey)

    y_vals = ksvector[np.newaxis, :] * (ClTT)**-1 * Pgg_tot**-1
    y_vals = y_vals.reshape(nz, nbins, nkpoints)
    ksmatrix_reshaped = ksmatrix[np.newaxis,:,:]
    ks_z_array = simpson(y=y_vals, x=ksmatrix_reshaped, axis=2)

    ###### k long part starts here!

    kLmaxmax = np.max(kLmax)
    kl_space = np.logspace(np.log10(kLmin), np.log10(kLmaxmax), 50)
    Pgg_totkl =  Pgg1h(kLmin, kLmaxmax, galaxy_survey, zarray, n=50)[1] + Pgg2h(kLmin, kLmaxmax, galaxy_survey, zarray, n=50)[1]
    Pgv = Pgv2h(kLmin, kLmaxmax, galaxy_survey, zarray, n=50)[1]
    kl_integrand = kl_space[np.newaxis, :]**2 * Pgv**2 / Pgg_totkl
    kl_integrand_repeated = np.tile(kl_integrand[:, np.newaxis, :], (1, nbins, 1))

    mask = kl_space < kLmax[:,np.newaxis]
    masked_array = kl_integrand_repeated * mask[np.newaxis, :, :]
    kl_int = simpson(y=masked_array, x=kl_space, axis=2)
    outer_zarray = (KSZ_coeff(bubble_model=bubble_model)**2 * 1/H(zarray))[:,np.newaxis] * kl_int

    ##### putting everything together

    k_part = outer_zarray*ks_z_array
    delta = (galaxy_survey.fsky / (12*np.pi**3) * k_part)**(-1/2)

    return ksav, PgeHe, delta