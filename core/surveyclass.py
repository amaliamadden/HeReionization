import sys
import os
from pathlib import Path

#parent directory
sys.path.insert(0, os.path.abspath('..'))


from core.preamble import *
from core.my_units import *
from core.kszfunctions import *
from core.redshift_ordering import (
    redshift_axis_signature,
    redshift_axis_signatures,
)
from scipy.special import logsumexp
from scipy.optimize import brentq
from core.hmf_wrapper import _mass_array, mass_function_interp
from core.kszfunctions import galaxy_occupation, log10_halo_mass_from_stellar, _occupied_mass_start


#### GALAXY SURVEYS ####

# Survey number densities and external biases are interpolated independently
# of the density-matched HOD. Direct source prescriptions are defined in
# core.survey_inputs; beta_g predicts the bias of our own HOD.

class GalaxySurvey:
    """Tabulated survey density and bias, with a density-matched HOD.

    ``z_min``/``z_max`` bound the source table: ``ng``, ``bg`` and the HOD
    accept any redshift inside it. ``forecast_range`` optionally restricts the
    redshifts a forecast uses (``valid_redshift_mask``) without changing the
    tabulated source inputs.
    """
    def __init__(self, z_values, ng_values, bg_values, fsky, *, density_model=None,
                 forecast_range=None):
        self.zarray = np.asarray(z_values, dtype=float)
        self.ngarray = np.asarray(ng_values, dtype=float)
        self.bgarray = np.asarray(bg_values, dtype=float)
        self.fsky = fsky
        if not (
            self.zarray.ndim == self.ngarray.ndim == self.bgarray.ndim == 1
            and len(self.zarray) == len(self.ngarray) == len(self.bgarray)
            and len(self.zarray) >= 2
        ):
            raise ValueError("survey z, number-density, and bias tables must be matching 1-D arrays")
        if not np.all(np.isfinite(self.zarray)) or not np.all(np.diff(self.zarray) > 0):
            raise ValueError("survey redshifts must be finite and strictly increasing")
        if not np.all(np.isfinite(self.ngarray)) or np.any(self.ngarray <= 0):
            raise ValueError("survey number densities must be finite and strictly positive")
        if not np.all(np.isfinite(self.bgarray)):
            raise ValueError("survey biases must be finite")
        self.z_min = float(self.zarray[0])
        self.z_max = float(self.zarray[-1])
        low, high = (self.z_min, self.z_max) if forecast_range is None else map(float, forecast_range)
        self.forecast_z_min = max(self.z_min, low)
        self.forecast_z_max = min(self.z_max, high)
        if not self.forecast_z_min < self.forecast_z_max:
            raise ValueError("forecast range must overlap the tabulated survey support")
        self.redshift_signatures = redshift_axis_signatures(
            self.zarray,
            convention="latest_first",
            ngarray=self.ngarray,
            bgarray=self.bgarray,
        )
        self._ng_interp = interp1d(self.zarray, self.ngarray, kind="linear", bounds_error=True)
        if density_model is not None:
            # A physical abundance model can be evaluated directly between
            # nodes, instead of interpolating densities of different samples.
            np.testing.assert_allclose(density_model(self.zarray), self.ngarray,
                                       rtol=1e-12, atol=0)
            self._ng_interp = density_model
        self._bg_interp = interp1d(self.zarray, self.bgarray, kind="linear", bounds_error=True)

        # Match the HOD stellar-mass threshold to n_g(z) on a fine redshift grid
        # (as in Smith et al. 2018), using the same interpolated mass function,
        # mass grid and quadrature as the halo-model integrals.  Interpolating
        # the threshold between the table redshifts separately from n_g would
        # give an HOD whose density differs from n_g(z).
        n_fine = int(round((self.z_max - self.z_min) / 0.01)) + 1
        self._hod_z_grid = np.linspace(self.z_min, self.z_max, n_fine)
        self._log10_mstellar_thr_grid = self._density_matched_threshold(self._hod_z_grid)
        self.mginterplist = self.Mg(self.zarray)
        self.redshift_signatures["mginterplist"] = redshift_axis_signature(
            self.mginterplist,
            self.zarray,
            convention="latest_first",
            name="mginterplist",
        )

    def _density_matched_threshold(self, z_values):
        """Solve n_g(z) = int dn/dM (<N_c> + <N_s>) dM for log10(m_*^thr/Msun)."""
        z_values = np.atleast_1d(np.asarray(z_values, dtype=float))
        mass = _mass_array
        dndm = mass_function_interp(z_values)
        targets = self._ng_interp(z_values)
        result = np.empty(len(z_values))
        for i, (z, target) in enumerate(zip(z_values, targets)):
            def log_density_mismatch(log10_mthr):
                start = _occupied_mass_start(mass, z, log10_mthr)
                density = simpson(dndm[i, start:] * galaxy_occupation(mass[start:], z, log10_mthr),
                                  x=mass[start:])
                return np.log(max(density, 1e-300) / target)
            # Stellar-mass bracket of hmvec's threshold search.
            result[i] = brentq(log_density_mismatch, 7.0, 14.0, xtol=1e-10)
        return result

    def valid_redshift_mask(self, z):
        """Return where redshifts lie inside the forecast range of the survey."""
        z = np.asarray(z, dtype=float)
        return np.isfinite(z) & (z >= self.forecast_z_min) & (z <= self.forecast_z_max)

    def validate_redshifts(self, z):
        """Reject redshifts that would require extrapolating survey inputs."""
        z = np.asarray(z, dtype=float)
        valid = np.isfinite(z) & (z >= self.z_min) & (z <= self.z_max)
        if not np.all(valid):
            invalid = np.atleast_1d(z)[~np.atleast_1d(valid)]
            raise ValueError(
                f"survey redshift(s) {invalid.tolist()} outside tabulated support "
                f"[{self.z_min}, {self.z_max}]"
            )
        return z

    def log10_mstellar_thr(self, z):
        """HOD stellar-mass threshold log10(m_*^thr/Msun) that reproduces n_g(z)."""
        z = self.validate_redshifts(z)
        result = np.interp(z, self._hod_z_grid, self._log10_mstellar_thr_grid)
        redshift_axis_signature(
            np.atleast_1d(result),
            np.atleast_1d(np.asarray(z, dtype=float)),
            name="GalaxySurvey.log10_mstellar_thr output",
        )
        return result

    def Mg(self, z):
        """Characteristic galaxy halo mass M_thr(z), where <N_c> = 1/2."""
        z = self.validate_redshifts(z)
        thresholds = np.atleast_1d(self.log10_mstellar_thr(z))
        result = MSolar * 10**np.array([
            log10_halo_mass_from_stellar(zi, ti) for zi, ti in zip(np.atleast_1d(z), thresholds)
        ])
        result = result.reshape(np.shape(z))
        redshift_axis_signature(
            np.atleast_1d(result),
            np.atleast_1d(np.asarray(z, dtype=float)),
            name="GalaxySurvey.Mg output",
        )
        return result
        
    def ng(self, z):
        z = self.validate_redshifts(z)
        ng = self._ng_interp(z)
        redshift_axis_signature(
            np.atleast_1d(ng),
            np.atleast_1d(np.asarray(z, dtype=float)),
            name="GalaxySurvey.ng output",
        )
        return ng
    
    def bg(self, z):
        z = self.validate_redshifts(z)
        result = self._bg_interp(z)
        redshift_axis_signature(
            np.atleast_1d(result),
            np.atleast_1d(np.asarray(z, dtype=float)),
            name="GalaxySurvey.bg output",
        )
        return result
    
from core.survey_inputs import (
    FORECAST_REDSHIFT_RANGE, MEGAMAPPER_SOURCE, RUBIN_SOURCE, RUBIN_LSST_SOURCE,
    megamapper_source_inputs, rubin_source_inputs, rubin_lsst_source_inputs,
)

# Chen et al. (2019), arXiv:1810.00911, Table 1: the idealized m_UV < 24.5
# dropout sample used as a MegaMapper-like tracer. No extrapolation below z=2
# or above z=5; number density and external bias use linear interpolation.
MM_z, MM_ngal, MM_bg = megamapper_source_inputs()

# Wilson & White Table 5 photometric BX and dropout samples, assigned to
# z=2,3,4,5; linearly interpolate density and bias, as in the adopted comparison.
VRO_z, VRO_ngal, VRO_bg = rubin_source_inputs()

megamapper = GalaxySurvey(MM_z, MM_ngal, MM_bg, 0.5, forecast_range=FORECAST_REDSHIFT_RANGE)
VRO_table5 = GalaxySurvey(VRO_z, VRO_ngal, VRO_bg, 0.5)
megamapper.source = MEGAMAPPER_SOURCE
VRO_table5.source = RUBIN_SOURCE


def rubin_luminosity_function_survey(magnitude_limit=24.5, *, completeness=1.0,
                                    fsky=0.5):
    """Controlled UV-population comparison over 2 <= z <= 5.

    S=1 is an ideal magnitude-limited population, not Rubin completeness.
    The external bias is ONLY an empirical diagnostic. Call SNR/Delta_Pge
    with the survey default to use beta_g on all scales.
    This was the previous VRO; it and VRO_table5 remain for comparisons.
    """
    from core.uv_luminosity_function import number_density, empirical_bias
    if callable(completeness):
        raise ValueError("This comparison factory requires a scalar completeness; "
                         "use number_density directly for a selection function")
    magnitude_limit = float(magnitude_limit)
    completeness = float(completeness)
    if not np.isfinite(completeness) or not 0 < completeness <= 1:
        raise ValueError("survey completeness must be in (0,1]")
    z = np.unique(np.r_[np.linspace(2., 5., 301), 3.8, 4.9])
    def density(redshift):
        return number_density(redshift, magnitude_limit,
                              completeness=completeness)
    survey = GalaxySurvey(z, density(z), empirical_bias(z, magnitude_limit),
                          fsky, density_model=density)
    survey.long_mode_halo_model_bias = True
    survey.source = dict(
        citation="Wilson & White (2019), Table 3 and Eqs. (2.5)--(2.7)",
        url="https://arxiv.org/abs/1904.13378",
        selection="Ideal apparent-UV-magnitude-limited population",
        magnitude_limit=magnitude_limit, completeness=completeness,
        redshift_range=[2., 5.],
        lf_interpolation="Linear M* and alpha; linear log(phi*) in redshift",
        density="Direct luminosity-function integral at each requested redshift",
        bias="Density-matched stellar-mass HOD beta_g(k) on all scales",
        diagnostic_bias="Eq. (2.7); z~2 extrapolation is not a BX calibration",
        caveat="Not calibrated to Rubin detection/color completeness or UV halo occupation; "
               "residual UV color correction, photo-z scatter and interlopers omitted.",
    )
    return survey



def rubin_lsst_survey():
    """Crenshaw et al. (2025) LSST Year-10 dropout sample, tabulated over 2.5 <= z <= 5.

    Linear interpolation of the tabulated density, as for MegaMapper. The HOD
    density-matched kernel sets the bias on all scales.
    """
    z, ngal, bias = rubin_lsst_source_inputs()
    survey = GalaxySurvey(z, ngal, bias, RUBIN_LSST_SOURCE["fsky"],
                          forecast_range=FORECAST_REDSHIFT_RANGE)
    survey.long_mode_halo_model_bias = True
    survey.source = RUBIN_LSST_SOURCE
    return survey


VRO = rubin_lsst_survey()
VRO_z, VRO_ngal, VRO_bg = VRO.zarray, VRO.ngarray, VRO.bgarray


#### CMB SPECTRUM NOISE ####

BASE_DIR = Path(__file__).resolve().parent        # .../core
DATA_DIR = BASE_DIR / "cmb"                       # .../core/cmb


import pandas as pd

def load_and_process(filepath):
    # These digitized files are headerless.  Reading the first row as a header
    # silently discarded a genuine data point at the low-ell boundary.
    df = pd.read_csv(filepath, header=None)
    x = df.iloc[:, 0].to_numpy(dtype=float)
    y = df.iloc[:, 1].to_numpy(dtype=float) * 1e-12 * Kelvin**2
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)) or not np.all(np.diff(x) > 0):
        raise ValueError(f"invalid CMB template table: {filepath}")
    y = 2 * np.pi * y / (x * (x + 1))
    if np.any(y <= 0):
        raise ValueError(f"CMB template must be strictly positive on its support: {filepath}")
    return interp1d(x, y, kind="linear", bounds_error=True)

# File paths for data points from fig 1 of 2108.02207
files = {
    "cmb_lensed":  DATA_DIR / "lensing.csv",
    "cmb_late_ksz": DATA_DIR / "late-ksz.csv",
    "cmb_reio_ksz": DATA_DIR / "reio-ksz.csv",
}

# Create interpolators
cmb_lensed, cmb_late_ksz, cmb_reio_ksz = (load_and_process(fp) for fp in files.values())

# Only the intersection is usable because the total needs all three templates.
CMB_ELL_MIN = max(float(interp.x[0]) for interp in (cmb_lensed, cmb_late_ksz, cmb_reio_ksz))
CMB_ELL_MAX = min(float(interp.x[-1]) for interp in (cmb_lensed, cmb_late_ksz, cmb_reio_ksz))


def cmb_support_mask(ells):
    ells = np.asarray(ells, dtype=float)
    return np.isfinite(ells) & (ells >= CMB_ELL_MIN) & (ells <= CMB_ELL_MAX)


def validate_cmb_multipoles(ells):
    ells = np.asarray(ells, dtype=float)
    valid = cmb_support_mask(ells)
    if not np.all(valid):
        invalid = np.atleast_1d(ells)[~np.atleast_1d(valid)]
        raise ValueError(
            f"multipole(s) outside common digitized CMB support "
            f"[{CMB_ELL_MIN}, {CMB_ELL_MAX}]: {invalid.tolist()}"
        )
    return ells

def cmb_combined(x):
    x = validate_cmb_multipoles(x)
    result = (cmb_lensed(x)
            + cmb_late_ksz(x) 
            + cmb_reio_ksz(x))
    if not np.all(np.isfinite(result)) or np.any(result <= 0):
        raise ValueError("combined CMB template is non-finite or non-positive within its support")
    return result



class CMB_experiment:
    def __init__(self, DeltaT, theta_FWHM):
        """
        DeltaT : float or 1-D array
            Channel noise in project temperature units times radians.
            Convert noise in μK arcmin with noise_uK_arcmin * 1e-6 * Kelvin * arcmin.
        theta_FWHM : float or 1-D array
            Channel beam full width at half maximum in radians.
        """

        self.DeltaT = np.atleast_1d(DeltaT)
        self.theta = np.atleast_1d(theta_FWHM)
        if self.DeltaT.shape != self.theta.shape:
            raise ValueError("DeltaT and theta_FWHM must have the same channel shape")
        if (
            not np.all(np.isfinite(self.DeltaT))
            or not np.all(np.isfinite(self.theta))
            or np.any(self.DeltaT <= 0)
            or np.any(self.theta < 0)
        ):
            raise ValueError("CMB channel noise must be positive and beam widths non-negative")
        self.ell_min = CMB_ELL_MIN
        self.ell_max = CMB_ELL_MAX

    def valid_ell_mask(self, ells):
        return cmb_support_mask(ells)

    def _log_channel_noise(self, ells):
        ells = np.asarray(ells, dtype=float)
        if not np.all(np.isfinite(ells)) or np.any(ells < 0):
            raise ValueError("multipoles must be finite and non-negative")
        return (
            2 * np.log(self.DeltaT)[:, None]
            + np.outer(self.theta**2, ells * (ells + 1)) / (8 * np.log(2))
        )

    def log_noise(self, ells):
        """Log of inverse-variance-combined channel noise, without overflow."""
        return -logsumexp(-self._log_channel_noise(ells), axis=0)

    def noise(self, ells):
        """
        Return combined N_ell with inverse sum over channels.
            ells : 1-D array of multipoles
        """

        with np.errstate(over="ignore"):
            return np.exp(self.log_noise(ells))

    def inverse_ClTT(self, ells):
        """Return 1/C_ell^TT stably, only where all CMB templates exist."""
        ells = validate_cmb_multipoles(ells)
        cmb = cmb_combined(ells)
        log_total = np.logaddexp(np.log(cmb), self.log_noise(ells))
        result = np.exp(-log_total)
        if not np.all(np.isfinite(result)) or np.any(result <= 0):
            raise ValueError("inverse CMB TT power is non-finite or non-positive")
        return result
    
    def ClTT(self, l):
        inverse = self.inverse_ClTT(l)
        return 1 / inverse

# CMB experiment parameters from    # 2207.07660

#SIMONS OBSERVATORY 
theta_fwhm_SO      = np.array([5.1, 2.2, 1.4, 1.0, 0.9])*arcmin
deltaT_uK_SO       = np.array([36 , 8 , 10 , 22 , 54])*arcmin*(10**-6*Kelvin)
#S4 
theta_fwhm_S4      = np.array([5.1, 2.2, 1.4, 1.0, 0.9])*arcmin
deltaT_uK_S4       = np.array([12.4 , 2 , 2 , 6.9 , 16.7])*arcmin*(10**-6*Kelvin)
#HD 
theta_fwhm_HD      = np.array([36.3, 15.3, 10.0, 6.6, 5.4])*arcsec
deltaT_uK_HD       = np.array([3.4 , 0.6 , 0.6 , 1.9 , 4.6])*arcmin*(10**-6*Kelvin)

ASO_GOAL_DEPTHS = [44, 23, 3.8, 4.1, 10, 25]
ASO_GOAL_BEAMS = [7.4, 5.1, 2.2, 1.4, 1., .9]


def aso_goal_instrument():
    return CMB_experiment(np.array(ASO_GOAL_DEPTHS) * microKelvin * arcmin,
                          np.array(ASO_GOAL_BEAMS) * arcmin)


CMB_SO = CMB_experiment(deltaT_uK_SO, theta_fwhm_SO)
CMB_S4 = CMB_experiment(deltaT_uK_S4, theta_fwhm_S4)
CMB_HD = CMB_experiment(deltaT_uK_HD, theta_fwhm_HD)
