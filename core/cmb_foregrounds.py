"""Small analytic extragalactic foreground + standard ILC noise model.

Uses szar's ACT-based fixed templates (Dunkley et al. 2013;
Madhavacheril et al. 2017) and the ILC prescription in Hotinli et al.
2021, Appendix A. Radio uses the simple szar power law, not Hotinli's
flux-cut-dependent source counts. No atmosphere, Galactic foregrounds,
tSZ-CIB correlation, spectral decorrelation, or foreground deprojection.
All foreground Cls below are in thermodynamic microkelvin squared.
"""
from pathlib import Path
import numpy as np
from scipy.interpolate import interp1d
from core.my_units import GHz, Kelvin, TCMB0, blackbody_dBdT, microKelvin

# The historical foreground model used different SI constants and CMB temperature.
LEGACY_FOREGROUND_RTOL = 1e-3

DATA = Path(__file__).parent/'cmb/foregrounds/sz_template_battaglia.csv'
PARAMETERS = dict(A_tsz=5.6, A_cib_clustered=4.9, A_cib_poisson=6.9,
                  A_radio=3.1, T_dust_K=24., beta_dust=1.2,
                  alpha_radio=-.5, pivot_GHz=150., pivot_ell=3000.)


def radio_sed(frequencies):
    """Radio spectrum relative to the foreground model's pivot frequency."""
    frequencies = np.asarray(frequencies, dtype=float)
    pivot = PARAMETERS['pivot_GHz']
    return ((frequencies / pivot)**PARAMETERS['alpha_radio']
            * blackbody_dBdT(pivot * GHz) / blackbody_dBdT(frequencies * GHz))


def foreground_covariance(ells, frequencies, amplitude=1.):
    """[ell,frequency,frequency] covariance; coherent SED per component."""
    ell = np.atleast_1d(np.asarray(ells, dtype=float))
    nu = np.asarray(frequencies, dtype=float)
    p = PARAMETERS
    nu0, ell0 = p['pivot_GHz'], p['pivot_ell']
    if np.any(ell <= 0) or np.any(nu <= 0) or amplitude < 0:
        raise ValueError('positive multipoles/frequencies and nonnegative amplitude required')

    def tsz(v):
        x = 2*np.pi*v*GHz/TCMB0
        return x/np.tanh(x/2) - 4

    def cib(v):
        x = 2*np.pi*v*GHz/(p['T_dust_K']*Kelvin)
        return v**(3+p['beta_dust'])/np.expm1(x)/blackbody_dBdT(v*GHz)

    t = tsz(nu)/tsz(nu0)
    c = cib(nu)/cib(nu0)
    r = radio_sed(nu)
    ls, shape = np.loadtxt(DATA, delimiter=',', unpack=True)
    template = interp1d(ls, shape, bounds_error=False,
                        fill_value=(shape[0], shape[-1]))(ell)
    dl = (p['A_tsz']*template[:, None, None]*np.outer(t, t)
          + (p['A_cib_clustered']*(ell/ell0)**.8
             + p['A_cib_poisson']*(ell/ell0)**2)[:, None, None]*np.outer(c, c)
          + p['A_radio']*(ell/ell0)[:, None, None]**2*np.outer(r, r))
    return amplitude*dl*(2*np.pi/(ell*(ell+1)))[:, None, None]


def minimum_variance_noise(channel_noise, foregrounds):
    """Return total residual noise and unit-CMB-response ILC weights.

    Diagonal preconditioning avoids overflow/ill-conditioning from large
    beam-deconvolved low-frequency noise at high ell.
    """
    noise=np.asarray(channel_noise,dtype=float)
    if np.any(noise<=0) or not np.all(np.isfinite(noise)):
        raise ValueError('finite positive channel noise required')
    scale=np.sqrt(noise)
    cov=np.eye(noise.shape[1])[None,:,:]+foregrounds/scale[:,:,None]/scale[:,None,:]
    response=1/scale
    solution=np.linalg.solve(cov,response[...,None])[...,0]
    precision=np.sum(response*solution,axis=1)
    weights=solution/scale/precision[:,None]
    return 1/precision,weights


class ForegroundCMB:
    """Wrap an existing instrument, replacing only its effective noise."""
    def __init__(self,instrument,frequencies,amplitude=1.):
        self.instrument=instrument
        self.frequencies=np.asarray(frequencies,dtype=float)
        self.amplitude=amplitude
        self.ell_min=instrument.ell_min;self.ell_max=instrument.ell_max
        if self.frequencies.shape!=instrument.DeltaT.shape:
            raise ValueError('one frequency per instrument channel required')

    def noise_and_weights(self,ells):
        unit=microKelvin**2
        noise=np.exp(self.instrument._log_channel_noise(np.atleast_1d(ells))).T/unit
        fg=foreground_covariance(ells,self.frequencies,self.amplitude)
        n,w=minimum_variance_noise(noise,fg)
        return n*unit,w

    def inverse_ClTT(self,ells):
        from core.surveyclass import cmb_combined,validate_cmb_multipoles
        ell=validate_cmb_multipoles(ells)
        return 1/(cmb_combined(ell)+self.noise_and_weights(ell)[0])

    def ClTT(self,ells):return 1/self.inverse_ClTT(ells)


def instruments():
    from core.surveyclass import CMB_SO, CMB_HD, CMB_experiment, ASO_GOAL_BEAMS, aso_goal_instrument
    from core.my_units import arcmin
    baseline=CMB_experiment(np.array([61,30,5.3,6.6,15,35])*microKelvin*arcmin,np.array(ASO_GOAL_BEAMS)*arcmin)
    return {n:ForegroundCMB(c,f) for n,c,f in [
        ('vro_so',CMB_SO,[39,93,145,225,280]),
        ('vro_aso_baseline',baseline,[27,39,93,145,225,280]),
        ('vro_aso',aso_goal_instrument(),[27,39,93,145,225,280]),
        ('mm_aso',aso_goal_instrument(),[27,39,93,145,225,280]),
        ('mm_hd',CMB_HD,[39,93,145,225,280])]}
