import sys
import os

#parent directory
sys.path.insert(0, os.path.abspath('..'))

from core.preamble import *
from core.my_units import *
from scipy.interpolate import RegularGridInterpolator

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