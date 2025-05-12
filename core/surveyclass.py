
import sys
import os
from pathlib import Path

#parent directory
sys.path.insert(0, os.path.abspath('..'))


#os.chdir(os.pardir)

from core.preamble import *
from core.my_units import *
from core.kszfunctions import *


#### GALAXY SURVEYS ####

#Currently works by inputting the selected ng and bg values from Selim's paper and interpolating

class GalaxySurvey:
    def __init__(self, z_values, ng_values, bg_values, fsky):
        self.zarray = z_values
        self.ngarray = ng_values
        self.bgarray = bg_values
        self.fsky = fsky
        self.mfgs = Mass_Function()

        ng0 = []
        mf0 = []
        for i,j in enumerate(self.zarray):
            self.mfgs.update(z=j)
            ngvals = np.ones(len(self.mfgs.m)) * np.nan
            for k in range(len(self.mfgs.m)):
                ngvals[k] = simps(self.mfgs.dndm[k:]*self.mfgs.m[k:] / self.mfgs.m[k] , self.mfgs.m[k:])
            ng0.append(ngvals)
            mf0.append(self.mfgs.m)
        ng0 = np.array(ng0)
        mf0 = np.array(mf0)
        self.mginterplist = []
        for i in range(len(self.zarray)):
            interp = interp1d(ng0[i], mf0[i], kind='linear')
            self.mginterplist.append(interp(self.ngarray[i]))
        self.mginterplist = np.array(self.mginterplist)

    def Mg(self, z):
        mg_interp = interp1d(self.zarray, self.mginterplist, kind='linear', bounds_error=False, fill_value="extrapolate")
        return mg_interp(z)
        
    def ng(self, z):
        ngal_interp = interp1d(self.zarray, self.ngarray, kind='linear', bounds_error=False, fill_value="extrapolate")
        ng =  ngal_interp(z)
        ng[ng < 0] = np.nan
        return ng
    
    def bg(self, z):
        bg_interp = interp1d(self.zarray, self.bgarray, kind="linear", bounds_error=False, fill_value="extrapolate")
        return bg_interp(z)
    
#MegaMapper parameters from #2207.07660
MM_z = np.array([1.9,2.6,3.45,4.45])
MM_ngal = np.array([11.7,3.4,1,0.2])*10**-4/Mpc**3
MM_bg = np.array([1.92,3.18,4.71,6.51])

#VRO parameters from #2207.07660
VRO_z = np.array([1.9,2.6,3.45,4.45])
VRO_ngal = np.array([14.9,2.9,0.34,0.02])*10**-4/Mpc**3
VRO_bg = np.array([1.81,2.47, 3.28, 4.23])

megamapper = GalaxySurvey(MM_z, MM_ngal, MM_bg, 0.5)
VRO = GalaxySurvey(VRO_z, VRO_ngal, VRO_bg, 0.5)



#### CMB SPECTRUM NOISE ####

BASE_DIR = Path(__file__).resolve().parent        # .../core
DATA_DIR = BASE_DIR / "cmb"                       # .../core/cmb


import pandas as pd

def load_and_process(filepath):
    df = pd.read_csv(filepath)
    x, y = df.iloc[:, 0].values, df.iloc[:, 1].values * 1e-12 * Kelvin**2
    y = 2 * np.pi * y / (x * (x + 1))
    return interp1d(x, y, kind='linear', bounds_error=False, fill_value="extrapolate")

# File paths for data points from fig 1 of 2108.02207
files = {
    "cmb_lensed":  DATA_DIR / "lensing.csv",
    "cmb_late_ksz": DATA_DIR / "late-ksz.csv",
    "cmb_reio_ksz": DATA_DIR / "reio-ksz.csv",
}

# Create interpolators
cmb_lensed, cmb_late_ksz, cmb_reio_ksz = (load_and_process(fp) for fp in files.values())

def cmb_combined(x):
    return (cmb_lensed(x) 
            + cmb_late_ksz(x) 
            + cmb_reio_ksz(x))




#### CMB EXPERIMENT ####

# class CMB_experiment:
#     def __init__(self, DeltaT, theta_FWHM):
#         self.DeltaT = DeltaT
#         self.theta_FWHM = theta_FWHM

#     def noise(self, l):
#         return self.DeltaT**2*np.exp((l*(l+1)*(self.theta_FWHM)**2) / (8 * np.log(2)))
    
#     def ClTT(self, l):
#         return cmb_combined(l)+self.noise(l)


class CMB_experiment:
    def __init__(self, DeltaT, theta_FWHM):
        """
            deltaT_uK : 1-D array  [μK·rad]
            theta_fwhm : 1-D array [rad]
        """

        self.DeltaT = np.atleast_1d(DeltaT)
        self.theta = np.atleast_1d(theta_FWHM) 

    def noise(self, ells):
        """
        Return combined N_ell with inverse sum over channels.
            ells : 1-D array of multipoles
        """

        # Broadcast: (n_chan, 1)  × (1, n_ell)
        expo = np.exp(np.outer(self.theta**2, ells*(ells+1)) / (8*np.log(2)))
        N_ell_array =  self.DeltaT[:, None]**2 * expo                            # μK²

        return 1 / np.sum(1 / N_ell_array, axis=0)
    
    def ClTT(self, l):
        return cmb_combined(l)+self.noise(l)

# CMB experiment parameters from    # 2207.07660
#freqs_GHz                 = np.array([39, 93, 145, 225, 280])

#SIMONS OBSERVATORY 
theta_fwhm_SO      = np.array([5.1, 2.2, 1.4, 1.0, 0.9])*arcmin
deltaT_uK_SO       = np.array([36 , 8 , 10 , 22 , 54])*arcmin*(10**-6*Kelvin)
#S4 
theta_fwhm_S4      = np.array([5.1, 2.2, 1.4, 1.0, 0.9])*arcmin
deltaT_uK_S4       = np.array([12.4 , 2 , 2 , 6.9 , 16.7])*arcmin*(10**-6*Kelvin)
#HD 
theta_fwhm_HD      = np.array([36.3, 15.3, 10.0, 6.6, 5.4])*arcsec
deltaT_uK_HD       = np.array([3.4 , 0.6 , 0.6 , 1.9 , 4.6])*arcmin*(10**-6*Kelvin)

CMB_SO = CMB_experiment(deltaT_uK_SO, theta_fwhm_SO)
CMB_S4 = CMB_experiment(deltaT_uK_S4, theta_fwhm_S4)
CMB_HD = CMB_experiment(deltaT_uK_HD, theta_fwhm_HD)



