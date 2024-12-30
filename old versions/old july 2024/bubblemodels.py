from preamble import *
from my_units import *
from kszfunctions import *

def xe_history(z, zre, deltay):
    y = lambda z: (1 + z) ** (3/2)
    xe = 1/2 * (1 - np.tanh((y(z)-y(zre))/ deltay))
    return xe

ps = Power_Spectra()


#### BUBBLE TOY MODELS ####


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
        results[i] = simps(integrand_values, R_values)
    return results / (4/3 * np.pi * R0**3)


#### CLUSTERING MODEL ####

class cluster_model:
    def __init__(self, Me, zre=3.0, deltay=2.0, sigma=0.5, z=3.0):
        self.Me = Me
        self.z=z
        self.zre = zre
        self.deltay = deltay
        self.sigma = sigma
        self.mf = Mass_Function()
        self.xe = xe_history(z, zre, deltay)
        self.ps = Power_Spectra()

    def update(self, z):
        self.mf.update(z=z)
        self.xe = xe_history(z, self.zre, self.deltay)
        self.z=z
    
    #bubble number density
    def nb(self):
        Me = self.Me
        i = find_closest_index(Me, self.mf.m)
        return simps(self.mf.dndm[i:], self.mf.m[i:])
    
    #bubble radius
    def Rb(self):
        n = self.nb()
        return (np.log(1-self.xe)*3 / (4 * np.pi * -n))**(1/3)
        
    def fge(self, Ng, Mg):
        if self.Me < Mg:
            return 1
        else:
            Me = self.Me
            Mg = Mg
            min_index = np.argmin(np.abs(self.mf.m-Me))
            integral = simps(self.mf.dndm[min_index:]*self.mf.m[min_index:] / Mg , self.mf.m[min_index:])
            return  integral / Ng
    
    def Pge(self, k, experiment):
        Ng = experiment.ng(self.z)
        Mg = experiment.Mg(self.z)
        Rb = self.Rb()
        pge = self.fge(Ng, Mg)*Yp / (4+Yp*(self.xe-3))*(1-self.xe)*4 * np.pi * Rb**3 / 3 * AverageW(k, self.sigma, Rb)
        #the window function causes oscillations at large k even with averaging. the next few lines truncates pge to 0 when it is oscillating too much:        
        # Find the index of the first negative entry in pge
        first_negative_index = np.argmax(pge < 0)
        # Set all subsequent entries to 0
        if first_negative_index != 0:
            pge[first_negative_index:] = 0
        return pge
    
    def beta_He(self, karray):
        Me = self.Me
        min_index = np.argmin(np.abs(self.mf.m-Me))
        b = halo_bias(np.array([self.z]), self.mf.m[min_index:])
        numerator = simps(self.mf.dndm[np.newaxis, min_index:] * b, self.mf.m[min_index:], axis=1)
        denominator = simps(self.mf.dndm[min_index:], self.mf.m[min_index:])
        Rint = AverageW(karray, self.sigma, self.Rb())
        result = Rint[np.newaxis,:]*(numerator/denominator)[:,np.newaxis]
        return  np.asarray(result)
    
    def Pge_2h(self, karray, experiment):
        xtot = (1-epsHe) + epsHe*self.xe
        betag = beta_g(np.array([self.z]), karray, experiment)
        betaHe = self.beta_He(karray)
        ps = self.ps.lin_spec(np.array([self.z]), np.min(karray), np.max(karray), n=len(karray))
        return np.squeeze(self.xe / xtot * betag*betaHe*ps[1][np.newaxis,:])        
    


#### RANDOM MODEL ####

class random_model:

    def __init__(self, Me, Rion, zre=3, deltay=2, sigma=0.5, z=3):
        self.Me = Me
        self.Rion = Rion #ionisation radius of quasar
        self.zre = zre
        self.deltay = deltay
        self.sigma = sigma
        self.z = z
        self.mf = Mass_Function(z=z)
        self.xe = xe_history(z, zre, deltay)
        self.ps = Power_Spectra()

    def update(self, z):
        self.z=z
        self.mf.update(z=z)
        self.xe = xe_history(z, self.zre, self.deltay)
    
    def nb(self): #bubble number density
        return -np.log(1-self.xe)*3 / (4 * np.pi * self.Rion**3)
    
    def fhb(self): #fraction of haloes that host a random bubble
        nb = self.nb()
        Me = self.Me
        i = find_closest_index(Me, self.mf.m)
        nthreshold =  simps(self.mf.dndm[i:], self.mf.m[i:])
        return np.min([nb/nthreshold, 1])
            
    def fge(self, Ng, Mg): #fraction of haloes above mass threshold
        if self.Me < Mg:
            return 1
        else:
            Me = self.Me
            Mg = Mg
            min_index = np.argmin(np.abs(self.mf.m-Me))
            integral = simps(self.mf.dndm[min_index:]*self.mf.m[min_index:] / Mg , self.mf.m[min_index:])
            return  integral / (Ng)
    
    def Pge(self, k, experiment):
        Ng = experiment.ng(self.z)
        Mg = experiment.Mg(self.z)
        pge = self.fhb()*self.fge(Ng, Mg)*Yp / (4+Yp*(self.xe-3))*(1-self.xe)*4 * np.pi * self.Rion**3 / 3 * AverageW(k, self.sigma, self.Rion)
        return pge
    
    def beta_He(self, karray):
        Me = self.Me
        min_index = np.argmin(np.abs(self.mf.m-Me))
        b = halo_bias(np.array([self.z]), self.mf.m[min_index:])
        numerator = simps(self.mf.dndm[np.newaxis, min_index:] * b, self.mf.m[min_index:], axis=1)
        denominator = simps(self.mf.dndm[min_index:], self.mf.m[min_index:])
        Rint = AverageW(karray, self.sigma, self.Rion)
        result = self.fhb()*Rint[np.newaxis,:]*(numerator/denominator)[:,np.newaxis]
        return  np.asarray(result)
    
    def Pge_2h(self, karray, experiment):
        xtot = (1-epsHe) + epsHe*self.xe
        betag = beta_g(np.array([self.z]), karray, experiment)
        betaHe = self.beta_He(karray)
        ps = self.ps.lin_spec(np.array([self.z]), np.min(karray), np.max(karray), n=len(karray))
        return np.squeeze(self.xe / xtot * betag*betaHe*ps[1][np.newaxis,:])        
    
