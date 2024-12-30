from preamble import *
from my_units import *

#### GENERAL FUNCTIONS ####

h=0.7

#Hubble parameter
def H(z):
    return Hubble0 * (OmegaM * (1 + z)**3 + (1-OmegaM-OmegaLambda)*(1+z)**2+ OmegaLambda)**0.5

#comoving distance
def chi(z):
    integrand = lambda zp: 1 / H(zp)
    result, _ = quad(integrand, 0, z)
    return result

#Inverse of comoving distance:
# Calculate chi(z) for a range of z values:
z_values = np.linspace(0, 10, 1000)
chi_values = []
for z in z_values:
    integrand = lambda zp: 1 / H(zp)
    result, _ = quad(integrand, 0, z)
    chi_values.append(result)
    
#Invert chi to get a redshift back:
chi_inverse = interp1d(chi_values, z_values, kind='linear', bounds_error=False, fill_value=None)

def D0_integrand(x):
    return  H(x)**(-3)*(1+x)
D0, D0_error = (quad(D0_integrand, 0, np.infty))

def growth_factor(z):
    def integrand(x):
        return  H(x)**(-3)*(1+x)
    integral, error = quad(integrand, z, np.infty)
    return H(z)/Hubble0 * integral * D0**(-1)

def growth_factor2(z): #alternative code check?
    def integrand(zp): 
        return (1+zp)*(H(0)**3)/(H(zp)**3)
    E_z = H(z)/H(0)
    results = 5 * OmegaM / 2 * E_z * np.vectorize(lambda z0: quad(integrand, z0, np.inf)[0])(z)
    return results

#Window function
def W(k, R):
    return 3 * (np.sin(k * R) - k * R * np.cos(k * R)) / ((k * R) ** 3)

#find closest index to a target number in an array
def find_closest_index(target, arr):
    closest_index = np.abs(arr - target).argmin()
    return closest_index

#average total electron density
def ne_tot(z):
    OmegaB = 0.046
    return (1-Yp/2)*OmegaB/OmegaM * RhoCrit *(1+z)**3 / MProton

epsHe = (Yp/4) / (1-Yp/2)



#-------------------------------------#

#### WRAPPERS FOR CAMB AND HMF ####

import camb
from camb import model

class Power_Spectra:
    def __init__(self):
        self.pars = camb.CAMBparams()
        self.pars.set_cosmology(H0=67.5, ombh2=0.022, omch2=0.122)
    
    #Linear matter power spectrum
    def lin_spec(self, zarray, kmin, kmax, n=1000):
        kmin = kmin/h*Mpc
        kmax = kmax/h*Mpc
        self.pars.set_matter_power(redshifts=zarray, kmax=kmax)
        self.pars.NonLinear = model.NonLinear_none
        results = camb.get_results(self.pars)
        kh, redshift, pk = results.get_matter_power_spectrum(minkh=kmin, maxkh=kmax, npoints=n)
        karray = kh*h*Mpc**-1
        parray = pk*(h*Mpc**-1)**-3
        return karray, parray
        
    #Non-linear matter power spectrum
    def nl_spec(self, zarray, kmin, kmax, n=1000):
        kmin = kmin/h*Mpc
        kmax = kmax/h*Mpc
        self.pars.set_matter_power(redshifts=zarray, kmax=kmax)
        self.pars.NonLinear = model.NonLinear_both
        results = camb.get_results(self.pars)
        results.calc_power_spectra(self.pars)
        kh_nonlin, redshift, pk_nonlin = results.get_matter_power_spectrum(minkh=kmin, maxkh=kmax, npoints = n)
        karray = kh_nonlin*h*Mpc**-1
        parray = pk_nonlin*(h*Mpc**-1)**-3
        return karray, parray

    #Growth factor
    def f(self, zarray, kmin, kmax, n=1000):
        self.pars.NonLinear = model.NonLinear_none
        results = camb.get_results(self.pars)
        s8 = np.array(results.get_sigma8())
        fs8 = np.array(results.get_fsigma8())
        f = fs8/s8
        np.flip(f)
        return f
    
    
from hmf import MassFunction 

class Mass_Function:
    def __init__(self, z=3, M_min=10, M_max=16, dlog10m=0.01):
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
    rho_c = 3 * H(z)**2 / (8 * np.pi * GN)
    r_vir = (m / (200 * rho_c * 4/3 * np.pi))**(1/3)
    c_m = A * (m / (2*10**(12)*h**(-1)*MSolar))**alpha * (1+z)**beta
    rs = (r_vir / c_m)[np.newaxis, np.newaxis, :]
    delta_c = Delta_c / 3 * c_m**3 / (np.log(1+c_m)-c_m/(1+c_m))
    rho_s = (delta_c * rho_c)[np.newaxis, np.newaxis, :]

    def rho_r(r):
        return rho_s / ((r/rs)*(1+r/rs)**2)
    
    r_vals = np.logspace(-5, np.log10(r_vir), 500)[np.newaxis, :]
    
    integrand = 4*np.pi*r_vals**2*np.sinc(k_vals[:, np.newaxis,np.newaxis] * r_vals) * rho_r(r_vals) / m
 
    ft = simps(integrand, r_vals, axis=1)

    return ft
    
def NFW_FT2(k_vals, m, z, A=7.85, alpha = -0.081, beta = -0.71, Delta=200):
    h=0.7
    c_m = A * (m / (2*10**(12)*h**(-1)*MSolar))**alpha * (1+z)**beta
    Rstar = 3.135*Mpc/h
    rho_c = 3 * H(z)**2 / (8 * np.pi * GN)
    r_vir = (m / (200 * rho_c * 4/3 * np.pi))**(1/3)
    R = r_vir*Delta**(1/3)
    y = R/Rstar
    khat = k_vals*Rstar*Delta**(-1/3)
    f = 1/(np.log(1+c_m)-c_m/(1+c_m))
    kappa = khat*y / c_m

    def Si(x_values):
        results = np.vectorize(lambda x: quad(lambda t: np.sin(t) / t, 0, x)[0])(x_values)
        return results
    
    def Ci(x_values):
        results = -np.vectorize(lambda x: quad(lambda t: np.cos(t) / t, x, 1000*x)[0])(x_values)
        return results
    
    print(Si(kappa))
    
    u = 1/(2*np.pi)**3*f*(np.sin(kappa)*(Si(kappa*(1+c_m))-Si(kappa))+np.cos(kappa)*(Ci(kappa*(1+c_m))-Ci(kappa))-np.sin(kappa*c_m)/(kappa*(1+c_m)))

    return u




ps = Power_Spectra()


#-------------------------------------#
    
#### BIAS PARAMETERS ####

def sigma_2(zarray, marray):

    rho_m = OmegaM*RhoCrit*(1+zarray)**3
    kmin = 10**(-3)*Mpc**-1
    kmax = 10**2*Mpc**-1
    karray, parray = ps.lin_spec(zarray, kmin, kmax)
    Rh = (3 / (4*np.pi) * marray[np.newaxis, np.newaxis, :]/rho_m[:, np.newaxis, np.newaxis])**(1/3)
    integrand = (karray**2)[np.newaxis, :, np.newaxis] * parray[:, :, np.newaxis] *(W(karray[np.newaxis, :, np.newaxis], Rh)**2)
    integrated_values = 1/(2*np.pi**2)*np.trapz(integrand, x=karray, axis=1) 
    
    return integrated_values


#Sheth-Tormen halo bias
def halo_bias(zarray, marray):
    dc0 = 1.686
    def dc(z):
        return dc0/growth_factor(z)
    sigma2 = sigma_2(zarray, marray)
    p=0.3
    a=0.75
    dc = dc(zarray)[:,np.newaxis]
    return 1+1/dc*(a*dc**2/sigma2-1)+2*p/dc*(1+(a*dc**2/sigma2)**p)**(-1)


#beta_galaxy, becomes galaxy bias as k->0
def beta_g(zarray, kspace, experiment):
    mf = Mass_Function(M_min=-3)
    results = []
    for z in zarray:
        Mg = experiment.Mg(z)
        mf.update(z=z)
        i = find_closest_index(Mg, mf.m)
        b = halo_bias(np.array([z]), mf.m[i:])
        integral1 = simps(mf.dndm[np.newaxis, i:]*mf.m[np.newaxis, i:]/Mg * b * NFW_FT(kspace, mf.m[i:], z), mf.m[i:], axis=1)
        integral2 = simps(mf.dndm[i:]*mf.m[i:]/Mg, mf.m[i:])
        results.append(integral1/integral2)
    return  np.array(results)




#-------------------------------------#
    
#### HALO MODEL POWER SPECTRA ####

#Pgg 1-halo:
def Pgg1h(kmin, kmax, experiment, zarray, n=1000):
    kspace = np.logspace(np.log10(kmin), np.log10(kmax), n)
    Pgg1harray = []
    mf = Mass_Function()
    for i,z in enumerate(zarray):
        mf.update(z=z)
        ng = experiment.ng(z)
        Mg = experiment.Mg(z)
        min_index = np.argmin(np.abs(mf.m-Mg))
        integrand1 = mf.dndm[min_index:]* (mf.m[min_index:] / mf.m[min_index]) *((mf.m[min_index:] / mf.m[min_index]) -1)
        integrand2 = NFW_FT(kspace, mf.m[min_index:], z)
        integral = simps(integrand1[np.newaxis,:]*integrand2, mf.m[min_index:], axis=1)
        #Pgg1harray.append((ng**-2 * integral * AverageW(kspace,sigma, Rh)+1/ng))
        Pgg1harray.append((ng**-2 * integral+1/ng)*np.ones(len(kspace)))
        Pgg1h = np.array(Pgg1harray)
    return kspace, Pgg1h


#Pgg 1-halo:
def Pgg2h(kmin, kmax, experiment, zarray, bv=1, n=1000):

    np.sort(zarray)

    #Non-Linear spectra
    karray, parray = ps.nl_spec(zarray, kmin, kmax, n=n)

    bg = experiment.bg(zarray)

    # Calculate the velocity power spectrum Pgv2h
    Pgg2h = (bg**2)[:, np.newaxis] * parray

    return karray, Pgg2h


#Pgv
def Pgv2h(kmin, kmax, experiment, zarray, bv=1, n=1000):

    np.sort(zarray)

    karray, parray = ps.lin_spec(zarray, kmin, kmax, n=n)
    f = ps.f(zarray, kmin, kmax)
    Hubble = H(zarray)
    bg = experiment.bg(zarray)
    Pgv = (bv * (1 / (1 + zarray[:, np.newaxis]) * (f[:, np.newaxis] * Hubble[:, np.newaxis]) / karray[np.newaxis, :]) * (bg[:, np.newaxis]+f[:, np.newaxis]) * parray)

    return karray, Pgv


