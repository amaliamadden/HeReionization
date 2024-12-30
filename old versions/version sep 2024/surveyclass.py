from preamble import *
from my_units import *
from kszfunctions import *


#### GALAXY SURVEY ####

class GalaxySurvey:
    def __init__(self, z_values, ng_values, bg_values, fsky):
        self.zarray = z_values
        self.ngarray = ng_values
        self.bgarray = bg_values
        self.fsky = fsky
        self.mf = Mass_Function()

        ng0 = []
        mf0 = []
        for i,j in enumerate(self.zarray):
            self.mf.update(z=j)
            ngvals = np.ones(len(self.mf.m)) * np.nan
            for k in range(len(self.mf.m)):
                ngvals[k] = simps(self.mf.dndm[k:]*self.mf.m[k:] / self.mf.m[k] , self.mf.m[k:])
            ng0.append(ngvals)
            mf0.append(self.mf.m)
        ng0 = np.array(ng0)
        mf0 = np.array(mf0)
        self.mginterplist = []
        for i in range(len(self.zarray)):
            interp = interp1d(ng0[i], mf0[i], kind='linear')
            self.mginterplist.append(interp(self.ngarray[i]))
        self.mginterplist = np.array(self.mginterplist)

    def Mg(self, z):
        mg_interp = interp1d(self.zarray, self.mginterplist, kind='linear')
        return mg_interp(z)
        
    def ng(self, z):
        ngal_interp = interp1d(self.zarray, self.ngarray, kind='linear')
        return ngal_interp(z)
    
    def bg(self, z):
        bg_interp = interp1d(self.zarray, self.bgarray, kind="linear")
        return bg_interp(z)
    


#### CMB EXPERIMENT ####

class CMB_experiment:
    def __init__(self, DeltaT, theta_FWHM):
        self.DeltaT = DeltaT
        self.theta_FWHM = theta_FWHM

    def noise(self, l):
        return self.DeltaT**2*np.exp((l*(l+1)*(self.theta_FWHM)**2) / (8 * np.log(2)))
    

    # def noise(self, larray):
    #     CMB_noise_array = np.ones(len(larray))
    #     for i,l in enumerate(larray):
    #         CMB_noise_array[i] = self.DeltaT**2*np.exp((l*(l+1)*(self.theta_FWHM)**2) / (8 * np.log(2)))
    #     return CMB_noise_array