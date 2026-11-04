import sys
import os

#parent directory
sys.path.insert(0, os.path.abspath('..'))

from core.preamble import *
from core.my_units import *
from scipy.interpolate import RegularGridInterpolator

import camb
import xarray as xr
from camb import model
from core.cosmology import (
    configure_camb_params,
    LITTLE_H,
    OMEGA_B,
    OMEGA_M,
)
from core.redshift_ordering import (
    align_redshift_axis,
    assert_redshift_alignment,
    redshift_axis_signature,
)

class Power_Spectra:
    def __init__(self):
        self.pars = configure_camb_params(camb.CAMBparams())
        self.camb_h = float(self.pars.H0) / 100.0

        if not (
            np.isclose(self.camb_h, LITTLE_H)
            and np.isclose(float(self.pars.omegam), OMEGA_M)
            and np.isclose(float(self.pars.omegab), OMEGA_B)
        ):
            raise RuntimeError("CAMB did not retain the canonical cosmology")

    @staticmethod
    def _requested_redshifts(zarray):
        redshifts = np.atleast_1d(np.asarray(zarray, dtype=float))
        assert_redshift_alignment(
            np.empty(redshifts.size),
            redshifts,
            convention="earliest_first",
        )
        return redshifts

    @staticmethod
    def _align_camb_rows(values, camb_redshifts, requested_redshifts, name):
        return align_redshift_axis(
            values,
            camb_redshifts,
            requested_redshifts,
            axis=0,
            name=name,
        )
    
    #Linear matter power spectrum
    def lin_spec(self, zarray, kmin, kmax, n=1000):
        zarray = self._requested_redshifts(zarray)
        kmin = kmin/self.camb_h*Mpc
        kmax = kmax/self.camb_h*Mpc
        # CAMB can abort when its transfer grid ends at extremely small k.
        self.pars.set_matter_power(redshifts=zarray, kmax=max(kmax, 0.01))
        self.pars.NonLinear = model.NonLinear_none
        results = camb.get_results(self.pars)
        kh, redshift, pk = results.get_matter_power_spectrum(minkh=kmin, maxkh=kmax, npoints=n)
        pk = self._align_camb_rows(pk, redshift, zarray, "linear_matter_power")
        karray = kh*self.camb_h*Mpc**-1
        parray = pk.values*(self.camb_h*Mpc**-1)**-3
        redshift_axis_signature(
            parray,
            zarray,
            convention="earliest_first",
            name="linear matter power",
        )
        return karray, parray
        
    #Non-linear matter power spectrum
    def nl_spec(self, zarray, kmin, kmax, n=1000):
        zarray = self._requested_redshifts(zarray)
        kmin = kmin/self.camb_h*Mpc
        kmax = kmax/self.camb_h*Mpc
        self.pars.set_matter_power(redshifts=zarray, kmax=kmax)
        self.pars.NonLinear = model.NonLinear_both
        results = camb.get_results(self.pars)
        results.calc_power_spectra(self.pars)
        kh_nonlin, redshift, pk_nonlin = results.get_matter_power_spectrum(minkh=kmin, maxkh=kmax, npoints = n)
        pk_nonlin = self._align_camb_rows(
            pk_nonlin,
            redshift,
            zarray,
            "nonlinear_matter_power",
        )
        karray = kh_nonlin*self.camb_h*Mpc**-1
        parray = pk_nonlin.values*(self.camb_h*Mpc**-1)**-3
        redshift_axis_signature(
            parray,
            zarray,
            convention="earliest_first",
            name="nonlinear matter power",
        )
        return karray, parray

    #Growth rate
    def f(self, zarray, kmin, kmax, n=1000):
        """Return the growth rate ``f(z) = (f sigma8) / sigma8`` from CAMB.

        The result has shape ``(Nz,)`` in the requested earliest-first
        redshift order. ``kmin`` and ``n`` are retained for compatibility
        with existing callers but are unused by this calculation.
        """
        zarray = self._requested_redshifts(zarray)
        camb_kmax = kmax/self.camb_h*Mpc
        self.pars.set_matter_power(redshifts=zarray, kmax=camb_kmax)
        self.pars.NonLinear = model.NonLinear_none
        results = camb.get_results(self.pars)
        camb_redshifts = np.asarray(results.Params.Transfer.PK_redshifts)
        s8 = self._align_camb_rows(
            results.get_sigma8(),
            camb_redshifts,
            zarray,
            "sigma8",
        )
        fs8 = self._align_camb_rows(
            results.get_fsigma8(),
            camb_redshifts,
            zarray,
            "fsigma8",
        )
        s8, fs8 = xr.align(s8, fs8, join="exact")
        growth_rate = (fs8/s8).values
        redshift_axis_signature(
            growth_rate,
            zarray,
            convention="earliest_first",
            name="growth rate",
        )
        return growth_rate
