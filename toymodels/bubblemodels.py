import sys
import os

#parent directory
sys.path.insert(0, os.path.abspath('..'))

from core.preamble import *
from core.my_units import *
from core.kszfunctions import *

#### BUBBLE TOY MODELS ####

def xe_history(z, zre, deltay):
    y = lambda z: (1 + z) ** (3/2)
    xe = 1/2 * (1 - np.tanh((y(z)-y(zre))/ deltay))
    return xe

ps = Power_Spectra()


#Log normal bubble probability density function
def PBubble(R, sigma, R0):
    denominator = np.sqrt(2 * np.pi) * sigma * R
    exponent = -((np.log(R) - np.log(R0) +3 * sigma**2 / 2)**2 / (2 * sigma ** 2))
    return np.exp(exponent) / denominator

#Volume averaged window function now for a range of k:
def AverageW(k_values, sigma, R0, intpoints=1000):     
    results = np.zeros(len(k_values))
    for i, k in enumerate(k_values):
        #note to amalia for your memory, logspace will make array start at 1e-6 not log(1e-6) etc.
        R_values = np.logspace(np.log10(1e-6), np.log10(1/Hubble0), num=intpoints) 
        integrand_values = 4/3 * np.pi * W(k, R_values) * R_values**3 * PBubble(R_values, sigma, R0)
        results[i] = simpson(y=integrand_values, x=R_values)
    return results / (4/3 * np.pi * R0**3)

_mf100 = Mass_Function()
_mass_array = _mf100.m



### CLUSTERING MODEL ####

class cluster_model:
    def __init__(self, Me, zarray, zre=3.0, deltay=2.0, sigma=0.5, critical_ratio=1):
        self.Me = Me
        z_unsorted=np.atleast_1d(zarray)
        self.zarray = np.sort(z_unsorted)[::-1]
        print("redshift ordered to earliest first")
        self.zre = zre
        self.deltay = deltay
        self.sigma = sigma
        self.xe = xe_history(self.zarray, zre, deltay)
        self.ps = Power_Spectra()
        self.dndm = deepcopy(mass_function_interp(self.zarray))
        self.dndlogm = deepcopy(log_mass_function_interp(self.zarray))
        self.m = deepcopy(_mass_array)
        self.log10m = deepcopy(np.log10(_mass_array))
    
        #bubble number density
        self.i_Me = find_closest_index(Me, self.m)[0]
        self.nb =  simpson(y=self.dndm[:,self.i_Me:], x=self.m[self.i_Me:], axis=1)
    
        #bubble radius
        self.Rb =  (np.log(1-self.xe)*3 / (4 * np.pi * -self.nb))**(1/3)

        # #threshold where bubbles overlap and model breaks down:
        # ratio = 2*self.Rb/self.nb**(-1/3)
        # indices = np.where(ratio > critical_ratio)
        # self.Rb[indices] = np.nan
        # self.nb[indices] = np.nan
        # self.dndm[indices, :] = np.nan
        # self.xe[indices] = np.nan

    def Pge(self, k, experiment):
        Ng = experiment.ng(self.zarray)
        Mg = experiment.Mg(self.zarray)

        #min_index = np.argmin(np.abs(self.m - self.Me))
        dndm = self.dndm
        m = self.m
        dndm[:, :self.i_Me-1] = 0
        m[:self.i_Me-1] = 0

        #note, the line below currently calculates the integral for all indices and not just the ones we need! can definitely improve here
        fge0 = simpson(y=dndm * m[np.newaxis, :] / (Mg[:,np.newaxis]*Ng[:,np.newaxis]), x=m, axis=1)
        fge = np.where(self.Me < Mg, 1, fge0)
        
        W = []
        for i,R in enumerate(self.Rb):
            W.append(AverageW(k, self.sigma, R))
        W=np.array(W)

        pge0 =fge*Yp / (4+Yp*(self.xe-3))*(1-self.xe)*4 * np.pi * self.Rb**3 / 3
        pge = pge0[:, np.newaxis]*W
        
        return pge
    

    def beta_He(self, k):
        Me = self.Me
        min_index = np.argmin(np.abs(self.m-Me))
        dndm = self.dndm[:, min_index:]
        b = halo_bias(self.zarray, self.m[min_index:])

        numerator = simpson(y=dndm * b, x=self.m[min_index:], axis=1)
        denominator = simpson(y=dndm, x=self.m[min_index:])
        W = []
        for i,R in enumerate(self.Rb):
            W.append(AverageW(k, self.sigma, R))
        W=np.array(W)
       
        return  (-(1-self.xe)*np.log(1-self.xe)*(numerator/denominator))[:,np.newaxis]*W
    
    
    def Pge_2h(self, k, experiment):
        xtot = (1-epsHe) + epsHe*self.xe
        betag = beta_g(self.zarray, k, experiment)
        betaHe = self.beta_He(k)
        ps = self.ps.lin_spec(self.zarray, np.min(k), np.max(k), n=len(k))
        return epsHe* self.xe[:,np.newaxis] / xtot[:,np.newaxis] * betag*betaHe*ps[1] 
    
    


#### RANDOM MODEL ####

class random_model:

    def __init__(self, Me, zarray, Rion, zre=3, deltay=2, sigma=0.5, critical_ratio=1):
        self.Me = Me
        z_unsorted=np.atleast_1d(zarray)
        self.zarray = np.sort(z_unsorted)[::-1]
        print("redshift ordered to earliest first")
        self.Rion = Rion #ionisation radius of quasar
        self.zre = zre
        self.deltay = deltay
        self.sigma = sigma
        self.xe = xe_history(zarray, zre, deltay)
        self.ps = Power_Spectra()
        self.dndm = deepcopy(mass_function_interp(self.zarray))
        self.dndlogm = deepcopy(log_mass_function_interp(self.zarray))
        self.m = deepcopy(_mass_array)
        self.log10m = deepcopy(np.log10(_mass_array))
        self.nb = -np.log(1-self.xe)*3 / (4 * np.pi * self.Rion**3)

        # #threshold where bubbles overlap and model breaks down:
        # ratio = 2*self.Rion/self.nb**(-1/3)
        # indices = np.where(ratio > critical_ratio)
        # self.nb[indices] = np.nan
        # self.dndm[indices, :] = np.nan
        # self.xe[indices] = np.nan
    
        self.min_index = np.argmin(np.abs(self.m - self.Me))
        nthreshold =  simpson(y=self.dndm[:,self.min_index:], x=self.m[self.min_index:])
        self.fhb = np.minimum(self.nb/nthreshold, 1)

    
    def Pge(self, k, experiment):
        Ng = experiment.ng(self.zarray)
        Mg = experiment.Mg(self.zarray)

        dndm = self.dndm
        m = self.m
        dndm[:, :self.min_index-1] = 0
        m[:self.min_index-1] = 0

        #note, the line below currently calculates the integral for all indices and not just the ones we need! can definitely improve here
        fge0 = simpson(y=dndm * m[np.newaxis, :] / (Mg[:,np.newaxis]*Ng[:,np.newaxis]),x=m,axis=1)
        fge = np.where(self.Me < Mg, 1, fge0)
        W = AverageW(k, self.sigma, self.Rion)[np.newaxis,:]
        pge0 = self.fhb*fge*Yp / (4+Yp*(self.xe-3))*(1-self.xe)*4 * np.pi * self.Rion**3 / 3
        pge = pge0[:,np.newaxis]*W
        return pge
    
    def beta_He(self, k):
        Me = self.Me
        min_index = np.argmin(np.abs(self.m-Me))
        dndm = mass_function_interp(self.zarray)[:, min_index:]
        b = halo_bias(self.zarray, self.m[min_index:])

        numerator = simpson(y=dndm * b, x=self.m[min_index:], axis=1)
        denominator = simpson(y=dndm, x=self.m[min_index:])
        W = AverageW(k, self.sigma, self.Rion)       
        return  (-(1-self.xe)*np.log(1-self.xe)*(numerator/denominator))[:,np.newaxis]*W
    
    def Pge_2h(self, k, experiment):
        xtot = (1-epsHe) + epsHe*self.xe
        betag = beta_g(self.zarray, k, experiment)
        betaHe = self.beta_He(k)
        ps = self.ps.lin_spec(self.zarray, np.min(k), np.max(k), n=len(k))
        return epsHe* self.xe[:,np.newaxis] / xtot[:,np.newaxis] * betag*betaHe*ps[1] 
