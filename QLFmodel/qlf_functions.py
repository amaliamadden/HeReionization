
from core.preamble import *
from core.my_units import *
from core.hmf_wrapper import *
from core.hmf_wrapper import _mass_array
from core.camb_wrapper import *
from core.kszfunctions import *
from core.kszfunctions import _occupied_mass_start
from core.kszfunctions import _array_cache_key as _shared_array_cache_key
from core.kszfunctions import _survey_cache_key as _shared_survey_cache_key
from core.mass_integrals import integrate_above_mass
import csv
import os
import QLFmodel.bubble_pdf as bubble_pdf
import QLFmodel.bubble_profiles as bubble_profiles
import scipy
from scipy.interpolate import RegularGridInterpolator
import QLFmodel.qlf_interpolated as qlfi 
from core.redshift_ordering import (
    redshift_axis_signature,
    redshift_axis_signatures,
)

DEFAULT_SED_ALPHA = 1.7

# Quasar SED of Furlanetto & Oh, updated below 2500 A with Lusso et al. (2015):
#   L_nu ~ nu^-0.3 (2500-4400 A), nu^-0.61 (912-2500 A), nu^-alpha (< 912 A).
SED_OPTICAL_SLOPE = 0.3
SED_NEAR_UV_SLOPE = 0.61
HEII_EDGE_ANGSTROM = 228.0


def photon_rate(L, alpha=DEFAULT_SED_ALPHA):
    """He II-ionizing photon rate for B-band luminosity L = nu L_nu(4400 A).

    N = L_nu(228 A) / (h alpha), with L_nu(4400 A) = L * 4400 A / c and the
    piecewise power-law SED above.  Natural units: h = 2 pi, c = 1.
    """
    sed_ratio = (
        (HEII_EDGE_ANGSTROM / 912.0)**alpha
        * (912.0 / 2500.0)**SED_NEAR_UV_SLOPE
        * (2500.0 / 4400.0)**SED_OPTICAL_SLOPE
    )
    return sed_ratio * L * 4400 * Angstrom / (2 * np.pi) / alpha


# Case-B HeIII recombination coefficient at T = 1e4 K (Storey & Hummer 1995).
alpha_B_HeIII = 1.53*10**(-12)*CentiMeter**3*Second**-1
alpha_a = alpha_B_HeIII  # compatibility alias; this is the case-B value

nbins=100
Lmin = L_sun
Lmax = 10**16*L_sun
L_vals = np.logspace(np.log10(Lmin), np.log10(Lmax), nbins+1)
dlogL = np.diff(np.log(L_vals/L_sun))
L_mid = np.sqrt(L_vals[:-1]*L_vals[1:]).copy()
Ndot = photon_rate(L_mid, alpha=DEFAULT_SED_ALPHA).copy()

def ion_rate(zvals, x_HeIII, C, sed_alpha=DEFAULT_SED_ALPHA):
    ne = mean_free_electron_density_today(x_HeIII) * (1+zvals)**3
    # Integrate phibol
    phi = (qlfi.dndlogL(zvals, L_mid).copy()[0])
    Ndot_alpha = Ndot if sed_alpha == DEFAULT_SED_ALPHA else photon_rate(L_mid, alpha=sed_alpha)
    integral = np.dot(phi * Ndot_alpha, dlogL)
    recomb = C * alpha_B_HeIII * ne * x_HeIII
    sol = (dt2dz(zvals))**-1 * (integral/nHe - recomb)
    return sol
    

## SOLVE ODE TO GET IONISATION HISTORY ###

x_HeIII_initial = 0.0

z_vals = np.linspace(6.0, 2.0, 100)

C_values = [0, 1, 2, 3, 4, 5]

x_HeIII_solutions = [
    solve_ivp(
        ion_rate,
        (6, 2),
        [x_HeIII_initial],
        args=(C, DEFAULT_SED_ALPHA),
        t_eval=z_vals,
    ).y[0]
    for C in C_values
]
ionization_history_redshift_signature = redshift_axis_signature(
    np.asarray(x_HeIII_solutions),
    z_vals,
    axis=1,
    convention="earliest_first",
    name="x_HeIII_solutions",
)

x_HeIII_history = scipy.interpolate.RegularGridInterpolator(
    (C_values, z_vals), x_HeIII_solutions
)
_x_HeIII_history_cache = {DEFAULT_SED_ALPHA: x_HeIII_history}

# Compatibility aliases for older notebooks.  Both names contain the HeIII
# fraction, not the HeII fraction or the number of electrons per hydrogen.
x_solutions = x_HeIII_solutions
xe_history = x_HeIII_history


def get_x_HeIII_history(sed_alpha=DEFAULT_SED_ALPHA):
    sed_alpha = float(sed_alpha)
    if sed_alpha not in _x_HeIII_history_cache:
        x_HeIII_alpha_solutions = [
            solve_ivp(
                ion_rate,
                (6, 2),
                [x_HeIII_initial],
                args=(C, sed_alpha),
                t_eval=z_vals,
            ).y[0]
            for C in C_values
        ]
        redshift_axis_signature(
            np.asarray(x_HeIII_alpha_solutions),
            z_vals,
            axis=1,
            convention="earliest_first",
            name=f"x_HeIII_solutions(alpha={sed_alpha})",
        )
        _x_HeIII_history_cache[sed_alpha] = scipy.interpolate.RegularGridInterpolator(
            (C_values, z_vals), x_HeIII_alpha_solutions
        )
    return _x_HeIII_history_cache[sed_alpha]


def get_xe_history(sed_alpha=DEFAULT_SED_ALPHA):
    """Compatibility alias; the returned history is the HeIII fraction."""

    return get_x_HeIII_history(sed_alpha)


def x_HeIII_capped(C, z_values, sed_alpha=DEFAULT_SED_ALPHA):
    """Return the physical fraction at every requested redshift, earliest first.

    Saturation caps the fraction, not the redshift coordinate. Dropping completed
    samples would relabel an earlier fraction as the requested final epoch.
    """
    z_unsorted=np.atleast_1d(z_values)
    z_sorted = np.sort(z_unsorted)[::-1] #redshift ordered to earliest first, just in case
    x_HeIII_values = np.clip(get_x_HeIII_history(sed_alpha)((C, z_sorted)), 0.0, 1.0)
    redshift_axis_signature(
        x_HeIII_values,
        z_sorted,
        convention="earliest_first",
        name="x_HeIII_capped HeIII fraction",
    )
    return z_sorted, x_HeIII_values


def overlap_factor(x_HeIII):
    """Return -x/log(1-x), including F(0)=1 and F(1)=0."""
    fraction = np.asarray(x_HeIII, dtype=float)
    if not np.all(np.isfinite(fraction)) or np.any((fraction < 0) | (fraction > 1)):
        raise ValueError("HeIII fractions must be finite and between zero and one")
    result = np.ones_like(fraction)
    interior = (fraction > 0) & (fraction < 1)
    result[interior] = -fraction[interior] / np.log1p(-fraction[interior])
    result[fraction == 1] = 0.0
    return result


def xe_capped(C, z_values, sed_alpha=DEFAULT_SED_ALPHA):
    """Compatibility alias; the returned fraction is ``x_HeIII``."""

    return x_HeIII_capped(C, z_values, sed_alpha=sed_alpha)




### GENERATE N(M,V): ###


def episode_recombination_exponent(z, x_HeIII, C):
    """Return the recombination depth from each epoch to the final epoch.

    Use the same evolving mean electron density as ``ion_rate``.  This is
    the shared mean-density approximation, not a local ionization-profile
    calculation.  Both arrays are ordered from high to low redshift.
    """
    z = np.asarray(z, dtype=float)
    x_HeIII = np.asarray(x_HeIII, dtype=float)
    redshift_axis_signature(
        x_HeIII, z, convention="earliest_first",
        name="episode recombination HeIII fraction",
    )
    ne = mean_free_electron_density_today(x_HeIII)
    # dt/dz = -1/[(1+z)H(z)]; ne is comoving and must remain
    # inside the integral because it evolves during the episode's decay.
    integrand = -ne * (1 + z)**2 / H(z)
    segments = 0.5 * (integrand[1:] + integrand[:-1]) * np.diff(z)
    integral = np.concatenate(([0.0], np.cumsum(segments[::-1])))[::-1]
    exponent = C * alpha_B_HeIII * integral
    redshift_axis_signatures(
        z, convention="earliest_first", electron_density=ne,
        recombination_integrand=integrand, cumulative_integral=integral,
        recombination_exponent=exponent,
    )
    return exponent


def N_M_V(
    Vmin,
    Vmax,
    nbins,
    zi,
    zf,
    t_q,
    Me,
    C=0,
    sed_alpha=DEFAULT_SED_ALPHA,
    mass_function=None,
):  # bubble number per halo per bubble volume
    
    zlist = np.linspace(zi, zf, 100)
    z, x_HeIII = x_HeIII_capped(C, zlist, sed_alpha=sed_alpha)
    redshift_axis_signature(
        x_HeIII,
        z,
        convention="earliest_first",
        name="N_M_V HeIII fraction",
    )
    y_t = episode_recombination_exponent(z, x_HeIII, C)
    exp_factor = np.exp(y_t)
    redshift_axis_signatures(
        z,
        convention="earliest_first",
        recombination_exponent=y_t,
        exponential_factor=exp_factor,
    )

    Z = np.tile(z.reshape(-1, 1), (1, nbins))
    Vedges = np.logspace(np.log10(Vmin), np.log10(Vmax), nbins+1)
    V_center_geo = np.sqrt(Vedges[:-1] * Vedges[1:])
    reference_luminosity = 10**12 * L_sun
    reference_photon_rate = photon_rate(reference_luminosity, alpha=sed_alpha)
    L = (
        exp_factor[:, np.newaxis]
        * V_center_geo[np.newaxis, :]
        * nHe
        / t_q
        * reference_luminosity
        / reference_photon_rate
    )
    integrand_matrix = qlfi.dndlogL(Z, L) / t_q  * 1 / V_center_geo[np.newaxis,:]  * (dt2dz(Z))**-1 
    redshift_axis_signatures(
        z,
        convention="earliest_first",
        redshift_mesh=Z,
        luminosity=L,
        luminosity_integrand=integrand_matrix,
    )
    z_integral = simps(integrand_matrix, Z, axis=0) # Integrate over z

    mf = Mass_Function() if mass_function is None else mass_function
    mf.update(z=zf)
    i = int(np.argmin(np.abs(mf.m - Me)))
    n_h =  simps(mf.dndm[i:], mf.m[i:])

    Nq = 1/n_h * z_integral

    Nq = np.clip(Nq, 0, None) #set any negative values to 0 (this can happen from recombs)


    return V_center_geo, Nq, x_HeIII[-1]


def write_N_M_V_file(
    file_path,
    zf_list,
    t_q,
    Me,
    C=0,
    sed_alpha=DEFAULT_SED_ALPHA,
    Vmin=0.001*Mpc**3,
    Vmax=10**9*Mpc**3,
    nbins=1200,
    zi=6,
):
    """Generate the bubble-distribution CSV used by QLF_model for one SED slope."""
    directory = os.path.dirname(file_path)
    if directory:
        os.makedirs(directory, exist_ok=True)

    zf_values = np.sort(np.atleast_1d(np.asarray(zf_list, dtype=float)))[::-1]
    redshift_axis_signature(
        np.empty(zf_values.size),
        zf_values,
        convention="earliest_first",
        name="write_N_M_V_file redshifts",
    )

    with open(file_path, mode='w', newline='') as file:
        writer = csv.writer(file)
        # Keep the legacy ``xe`` column label so existing distribution files and
        # readers remain compatible; its values are explicitly x_HeIII.
        writer.writerow(['tq', 'Me', 'zf', 'C', 'xe', 'bubble radius', 'N_b(V)'])
        stored_C = int(C) if float(C).is_integer() else C

        mass_function = Mass_Function()
        for zf in zf_values:
            Vbins, Nb, x_HeIII = N_M_V(
                Vmin,
                Vmax,
                nbins,
                zi,
                zf,
                t_q,
                Me,
                C=C,
                sed_alpha=sed_alpha,
                mass_function=mass_function,
            )
            bubble_radius = (3 / (4 * np.pi) * Vbins) ** (1 / 3) / Mpc
            bubble_count = Nb * Mpc**3
            for radius, count in zip(bubble_radius, bubble_count):
                writer.writerow(
                    [t_q / Year, Me / MSolar, zf, stored_C, x_HeIII, radius, count]
                )

    return file_path


### QLF BUBBLE MODEL ####

# Fallback cap for tables whose automatic volume grid exceeds bubble_pdf's
# default. Only Nb_tq_4_Me_10.0_C_5_alpha_2.0.csv needs it (2**24 bins).
EXTENDED_GRID_MAX_NV = 2**24


def _extract_with_grid_fallback(data_file, dV, nV):
    """Extract the bubble PDF, raising the volume-grid cap only when required.

    Other tables keep the same automatic grid, because the cap only decides
    whether the chooser gives up. The standard grid always fails for a table
    that needs the fallback, so a bubble-cache entry for it can only hold the
    extended result.
    """
    try:
        return bubble_pdf.extract_bubble_pdf(data_file, dV=dV, nV=nV, verbose=False)
    except ValueError as error:
        if dV is not None or nV is not None or "beyond the supported" not in str(error):
            raise
    default = bubble_pdf.GRID_MAX_NV
    bubble_pdf.GRID_MAX_NV = max(default, EXTENDED_GRID_MAX_NV)
    try:
        return bubble_pdf.extract_bubble_pdf(data_file, dV=dV, nV=nV, verbose=False)
    finally:
        bubble_pdf.GRID_MAX_NV = default


class QLF_model:
    @property
    def xe(self):
        """Backward-compatible alias for the helium HeIII fraction."""

        return self.x_HeIII

    @xe.setter
    def xe(self, value):
        self.x_HeIII = value

    def __init__(
        self,
        data_file,
        dV=None,
        nV=None,
        bubble_profile="tanh",
        profile_alpha=DEFAULT_SED_ALPHA,
        profile_n_r=2048,
        profile_n_interp=128,
        profile_adaptive=True,
    ):
        # dV is the numeric bin width in Mpc^3; nV is the bin count.
        # By default, the fine FFT volume grid is chosen from the table and
        # the resulting PDF is checked against explicit truncation, aliasing
        # and mean-volume error tolerances in bubble_pdf.
        (self.Me, self.z, self.C, self.x_HeIII,
         self.V_edges, self.V_values, self.PV0) = _extract_with_grid_fallback(data_file, dV, nV)
        self.redshift_signatures = redshift_axis_signatures(
            self.z,
            convention="earliest_first",
            x_HeIII=self.x_HeIII,
            xe=self.x_HeIII,
            PV0=self.PV0,
        )
        # Volume bins are shared by all redshifts; each redshift has its own
        # probability-weighted mean volume inside every bin.
        self.dV = np.diff(self.V_edges)
        self.R_edges = (3*self.V_edges / (4*np.pi))**(1/3)
        self.R_values = (3*self.V_values/ (4*np.pi))**(1/3)
        self.dR  = np.diff(self.R_edges)                 # width per bin
        self.PR0  = self.PV0 * (self.dV / self.dR)

        self.F = overlap_factor(self.x_HeIII)
        # At completion there is no finite-bubble fluctuation distribution.
        # Keep finite placeholder coordinates and zero its density/kernels;
        # the homogeneous, fully ionized background is carried by x_HeIII.
        finite_F = np.where(self.F > 0, self.F, 1.0)
        self.R_eff = self.R_values / finite_F[:,np.newaxis]**(1/3)
        self.V_eff = self.V_values / finite_F[:,np.newaxis]
        self.dR_eff = np.diff(self.R_edges[np.newaxis,:] / finite_F[:,np.newaxis]**(1/3), axis=1)
        # Radius probability density, indexed by (redshift, radius bin).
        self.PR = self.F[:,np.newaxis]**(1/3) * self.PR0
        self.redshift_signatures.update(
            redshift_axis_signatures(
                self.z,
                convention="earliest_first",
                F=self.F,
                PR0=self.PR0,
                R_eff=self.R_eff,
                V_eff=self.V_eff,
                dR_eff=self.dR_eff,
                PR=self.PR,
            )
        )

        self.ps = Power_Spectra()
        self.dndm = deepcopy(mass_function_interp(self.z))
        self.dndlogm = deepcopy(log_mass_function_interp(self.z))
        self.m = deepcopy(_mass_array)
        self.log10m = deepcopy(np.log10(_mass_array))
        self.b = halo_bias(self.z, self.m)
        self.redshift_signatures.update(
            redshift_axis_signatures(
                self.z,
                convention="earliest_first",
                dndm=self.dndm,
                dndlogm=self.dndlogm,
                halo_bias=self.b,
            )
        )
        # Quasar hosts are halos with M >= M_e.  Mass integrals start exactly
        # at that threshold; the mass grid and mass function stay intact.
        self.helium_electron_fraction = helium_electron_fraction
        self.eps = self.helium_electron_fraction  # compatibility alias
        self.xtot = (
            (1-self.helium_electron_fraction)
            + self.helium_electron_fraction*self.x_HeIII
        )

        self.n_m = self._host_mass_integral(self.dndm)
        self.X_poisson =  self.n_m * np.sum(self.PR * self.V_eff * self.dR_eff, axis=1)
        # The Poisson covering depth diverges in the homogeneous completion
        # limit; this explicit infinity yields x_HeIII_poisson=1 without 0/0.
        self.X_poisson[self.x_HeIII == 1] = np.inf
        self.x_HeIII_poisson = 1-np.exp(-self.X_poisson)
        self.xe_poisson = self.x_HeIII_poisson  # compatibility alias
        self.redshift_signatures.update(
            redshift_axis_signatures(
                self.z,
                convention="earliest_first",
                xtot=self.xtot,
                number_density=self.n_m,
                X_poisson=self.X_poisson,
                x_HeIII_poisson=self.x_HeIII_poisson,
                xe_poisson=self.x_HeIII_poisson,
            )
        )

        if bubble_profile not in {"top_hat", "tanh"}:
            raise ValueError(f"Unknown bubble_profile={bubble_profile!r}. Expected 'top_hat' or 'tanh'.")
        self.bubble_profile = bubble_profile
        self.profile_alpha = profile_alpha
        self.profile_n_r = profile_n_r
        self.profile_n_interp = profile_n_interp
        self.profile_adaptive = profile_adaptive
        self._window_cache = {}
        self._r_integral_cache = {}
        self._beta_he_cache = {}
        self._pge1h_cache = {}
        self._pge2h_cache = {}
        self._galaxy_kernel_cache = {}
        self._bubble_R_norm = np.sum(self.V_eff * self.PR * self.dR_eff, axis=1)
        self.redshift_signatures["bubble_R_norm"] = redshift_axis_signature(
            self._bubble_R_norm,
            self.z,
            convention="earliest_first",
            name="bubble_R_norm",
        )

    def _host_mass_integral(self, values):
        """Integrate values[z, m(, ...)] over host masses M >= M_e at each redshift."""
        return np.array([integrate_above_mass(self.m, row, self.Me) for row in values])

    _array_cache_key = staticmethod(_shared_array_cache_key)
    _experiment_cache_key = staticmethod(_shared_survey_cache_key)

    def _record_redshift_signature(self, name, values, axis=0):
        self.redshift_signatures[name] = redshift_axis_signature(
            values,
            self.z,
            axis=axis,
            convention="earliest_first",
            name=name,
        )
        return values

    def _bubble_window_for_z(self, karray, iz):
        if self.x_HeIII[iz] == 1:
            return np.zeros((len(karray), self.R_eff.shape[1]))
        if self.bubble_profile == "top_hat":
            window = W(karray[np.newaxis, :], self.R_eff[iz, :, np.newaxis])
            return window.T

        window = bubble_profiles.tanh_window_interpolated(
            karray,
            self.R_eff[iz],
            z=float(self.z[iz]),
            alpha=self.profile_alpha,
            n_r=self.profile_n_r,
            n_interp=self.profile_n_interp,
            adaptive=self.profile_adaptive,
        )
        return window.T

    def _bubble_R_integral(self, karray):
        karray = np.atleast_1d(np.asarray(karray, dtype=float))
        cache_key = self._array_cache_key(karray)
        if cache_key in self._r_integral_cache:
            return self._r_integral_cache[cache_key]

        r_integral = np.zeros((len(self.z), len(karray)), dtype=float)
        for iz in range(len(self.z)):
            if self.x_HeIII[iz] == 1:
                continue
            window = self._bubble_window_for_z(karray, iz)
            weights = self.V_eff[iz] * self.PR[iz] * self.dR_eff[iz]
            r_integral[iz] = window @ weights

        self._record_redshift_signature("bubble_R_integral", r_integral)

        self._r_integral_cache[cache_key] = r_integral
        return r_integral

    def _bubble_window(self, karray):
        karray = np.atleast_1d(np.asarray(karray, dtype=float))
        cache_key = tuple(karray.tolist())
        if cache_key in self._window_cache:
            return self._window_cache[cache_key]

        if self.bubble_profile == "top_hat":
            window = W(karray[np.newaxis, np.newaxis, :], self.R_eff[:, :, np.newaxis])
            window = np.transpose(window, (0, 2, 1))
            window[self.x_HeIII == 1] = 0.0
        else:
            nz, n_r = self.R_eff.shape
            window = np.empty((nz, len(karray), n_r), dtype=float)
            for iz in range(len(self.z)):
                window[iz] = self._bubble_window_for_z(karray, iz)

        self._record_redshift_signature("bubble_window", window)

        self._window_cache[cache_key] = window
        return window

    
    def Pge1h(self, karray, experiment, intpoints=1000):

        prefactor = (
            self.helium_electron_fraction / self.xtot
            * (1-self.x_HeIII)
        )

        karray=np.atleast_1d(np.asarray(karray, dtype=float))
        cache_key = (self._array_cache_key(karray), self._experiment_cache_key(experiment))
        if cache_key in self._pge1h_cache:
            return self._pge1h_cache[cache_key].copy()

        # Survey quantities are defined only on their tabulated redshift
        # support.  Preserve the model's full redshift shape, but mark rows
        # outside that support as unavailable instead of extrapolating them.
        survey_mask = (
            experiment.valid_redshift_mask(self.z)
            if hasattr(experiment, "valid_redshift_mask")
            else np.ones_like(self.z, dtype=bool)
        )
        survey_z = self.z[survey_mask]
        galaxy_kernel = self._host_galaxy_kernel(karray, experiment, survey_mask)
        redshift_axis_signatures(
            survey_z,
            convention="earliest_first",
            prefactor=prefactor[survey_mask],
            host_galaxy_kernel=galaxy_kernel,
        )

        ### Now for the integral over R!
        R_integral = self._bubble_R_integral(karray)

        result = np.full((len(self.z), len(karray)), np.nan, dtype=float)
        result[survey_mask] = (
            prefactor[survey_mask, np.newaxis]
            * galaxy_kernel
            * R_integral[survey_mask]
        )
        self._record_redshift_signature("Pge1h", result)
        self._pge1h_cache[cache_key] = result
        return result.copy()

    def _host_galaxy_kernel(self, karray, experiment, survey_mask):
        """Galaxy weight of the 1-halo term on (survey redshift, k).

        (1/n_g^HOD) int_{M >= M_e} dM n(M) [<N_c> + <N_s> u_g(M, k)]: the
        galaxies that live in quasar-host halos, centrals at the halo centre
        and satellites with the NFW profile.
        """
        cache_key = (self._array_cache_key(karray), self._experiment_cache_key(experiment))
        if cache_key in self._galaxy_kernel_cache:
            return self._galaxy_kernel_cache[cache_key]
        survey_indices = np.flatnonzero(survey_mask)
        thresholds = np.atleast_1d(experiment.log10_mstellar_thr(self.z[survey_mask]))
        kernel = np.empty((len(survey_indices), len(karray)))
        for row, (iz, thr) in enumerate(zip(survey_indices, thresholds)):
            z = self.z[iz]
            occupied = _occupied_mass_start(self.m, z, thr)
            ng_hod = simpson(self.dndm[iz, occupied:] * galaxy_occupation(self.m[occupied:], z, thr),
                             x=self.m[occupied:])
            start = max(int(np.searchsorted(self.m, self.Me)) - 1, occupied)
            galaxy_profile = NFW_FT(karray, self.m[start:], z)[0]
            kernel[row] = integrate_above_mass(
                self.m[start:],
                self.dndm[iz, start:, np.newaxis] * galaxy_occupation(self.m[start:], z, thr, galaxy_profile),
                max(self.Me, self.m[start]),
            ) / ng_hod
        self._galaxy_kernel_cache[cache_key] = kernel
        return kernel

    def beta_He(self, karray, intpoints=100):
        karray=np.atleast_1d(np.asarray(karray, dtype=float))
        cache_key = self._array_cache_key(karray)
        if cache_key in self._beta_he_cache:
            return self._beta_he_cache[cache_key].copy()

        M_numerator = self._host_mass_integral(self.dndm * self.b)
        M_denominator = self._host_mass_integral(self.dndm)

        b_b = M_numerator / M_denominator

        R_integral = self._bubble_R_integral(karray)
        W_average = np.divide(
            R_integral,
            self._bubble_R_norm[:, np.newaxis],
            out=np.zeros_like(R_integral),
            where=self._bubble_R_norm[:, np.newaxis] != 0,
        )
        redshift_axis_signatures(
            self.z,
            convention="earliest_first",
            mass_numerator=M_numerator,
            mass_denominator=M_denominator,
            bubble_bias=b_b,
            bubble_R_integral=R_integral,
            average_window=W_average,
        )

        result = (
            -scipy.special.xlogy(1-self.x_HeIII, 1-self.x_HeIII)*b_b
        )[:,np.newaxis]*W_average
        self._record_redshift_signature("beta_He", result)
        self._beta_he_cache[cache_key] = result
        return result.copy()
    

    def Pge2h(self, karray, experiment):
        karray=np.atleast_1d(karray)
        cache_key = (self._array_cache_key(karray), self._experiment_cache_key(experiment))
        if cache_key in self._pge2h_cache:
            return self._pge2h_cache[cache_key].copy()

        survey_mask = (
            experiment.valid_redshift_mask(self.z)
            if hasattr(experiment, "valid_redshift_mask")
            else np.ones_like(self.z, dtype=bool)
        )
        survey_z = self.z[survey_mask]
        betag = beta_g(survey_z, karray, experiment)
        betaHe = self.beta_He(karray)
        # Evaluate P_lin at exactly these wavenumbers, whatever their spacing:
        # CAMB returns a logarithmic grid, so interpolate a dense one in log k.
        k_grid, p_grid = self.ps.lin_spec(
            survey_z, np.min(karray) / 1.001, np.max(karray) * 1.001,
            n=max(8 * len(karray), 128),
        )
        linear_power = np.exp(np.array([
            np.interp(np.log(karray), np.log(k_grid), np.log(row)) for row in p_grid
        ]))
        redshift_axis_signatures(
            survey_z,
            convention="earliest_first",
            galaxy_kernel=betag,
            helium_kernel=betaHe[survey_mask],
            linear_power=linear_power,
        )
        result = np.full((len(self.z), len(karray)), np.nan, dtype=float)
        result[survey_mask] = (
            self.helium_electron_fraction / self.xtot[survey_mask, np.newaxis]
            * betaHe[survey_mask]
            * betag
            * linear_power
        )
        self._record_redshift_signature("Pge2h", result)
        self._pge2h_cache[cache_key] = result
        return result.copy()
