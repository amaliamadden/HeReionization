
from core.preamble import *
from core.my_units import *
from core.hmf_wrapper import *
from core.hmf_wrapper import _mass_array, _dndlog10m_arrays
from core.camb_wrapper import *
from core.kszfunctions import *
import QLFmodel.bubble_pdf as bubble_pdf
import QLFmodel.bubble_profiles as bubble_profiles
import scipy
from scipy.interpolate import RegularGridInterpolator
import QLFmodel.qlf_interpolated as qlfi 


def photon_rate(L, alpha=1.9):
    #for B band
    prefactor = 0.421644* 8.48349*10**56 * Second**-1 * 1/alpha * (228/1050)**alpha
    return prefactor*(L/(10**12*L_sun)) # per second  

alpha_a = 2.18*10**(-12)*CentiMeter**3*Second**-1
OmegaB = 0.0457
nHe = OmegaB*Yp*RhoCrit / (4*amu)
nH = OmegaB*(1-Yp)*RhoCrit / (amu)

nbins=100
Lmin = L_sun
Lmax = 10**16*L_sun
L_vals = np.logspace(np.log10(Lmin), np.log10(Lmax), nbins+1)
dlogL = np.diff(np.log(L_vals/L_sun))
L_mid = np.sqrt(L_vals[:-1]*L_vals[1:]).copy()
Ndot = photon_rate(L_mid).copy()

def ion_rate(zvals, xe, C):
    ne = ((1+xe)*nHe + nH) * (1+zvals)**3
    # Integrate phibol
    phi = (qlfi.dndlogL(zvals, L_mid).copy()[0])
    integral = np.dot(phi * Ndot, dlogL) 
    recomb = C * alpha_a * ne * xe
    sol = (dt2dz(zvals))**-1 * (integral/nHe - recomb)
    return sol
    

## SOLVE ODE TO GET IONISATION HISTORY ###

xe0 = 0.0   # Initial condition

z_vals = np.linspace(6.0, 2.0, 100)

C_values = [0, 1, 2, 3, 4, 5]

x_solutions = [solve_ivp(ion_rate, (6, 2), [xe0], args=(C,), t_eval=z_vals).y[0] for C in C_values]

xe_history = scipy.interpolate.RegularGridInterpolator((C_values, z_vals), x_solutions)


def xe_capped(C, z_values):
    #Find the redshift where xe (from solving ODE) hits 1 and cap there
    #Stops us from evaluating unecessary N(M,V)'s later.
    z_unsorted=np.atleast_1d(z_values)
    z_sorted = np.sort(z_unsorted)[::-1] #redshift ordered to earliest first, just in case
    xe_vals = xe_history((C, z_sorted))
    #Create a boolean mask where elements are <= 1
    mask = xe_vals <= 1

    #Apply the mask to filter the array
    filtered_xe = xe_vals[mask]
    filtered_z = z_sorted[mask]

    return filtered_z, filtered_xe




### GENERATE N(M,V): ###


def N_M_V(Vmin, Vmax, nbins, zi, zf, t_q, Me, C=0): #bubble number per halo per bubble volume
    
    zlist = np.linspace(zi, zf, 100)
    z, xe = xe_capped(C, zlist)
    ne = ((1)*nHe + nH) # we are going to ignore the correction from HeII reionization for now

    #chat gpt made this very smart and fast version of my for loop code. 
    # the code below does the integral from t_0 to t_f for all t_0
    f   = -(1 + z)**2 / H(z)            # integrand
    dz  = np.diff(z)                    # Δz between grid points
    trap_seg = 0.5 * (f[1:] + f[:-1]) * dz   # area of each trapezoid
    # cumulative sum from the right:
    I = np.concatenate(([0], np.cumsum(trap_seg[::-1])))[::-1]

    y_t = alpha_a * ne * C * I
    exp_factor = np.exp(y_t)

    Z = np.tile(z.reshape(-1, 1), (1, nbins))
    Vedges = np.logspace(np.log10(Vmin), np.log10(Vmax), nbins+1)
    dV = np.diff(Vedges)
    V_center_geo = np.sqrt(Vedges[:-1] * Vedges[1:])
    L =  exp_factor[:,np.newaxis]*(3/(4*np.pi) * V_center_geo * (14*Mpc)**-3 * (10**12*L_sun) * 1/(t_q/(10**7*Year)))[np.newaxis,:]
    integrand_matrix = qlfi.dndlogL(Z, L) / t_q  * 1 / V_center_geo[np.newaxis,:]  * (dt2dz(Z))**-1 
    z_integral = simps(integrand_matrix, Z, axis=0) # Integrate over z

    mf = Mass_Function()
    mf.update(z=zf)
    i = int(find_closest_index(Me, mf.m))
    n_h =  simps(mf.dndm[i:], mf.m[i:])

    Nq = 1/n_h * z_integral

    Nq = np.clip(Nq, 0, None) #set any negative values to 0 (this can happen from recombs)


    return V_center_geo, Nq, xe[-1]


### QLF BUBBLE MODEL ####

class QLF_model:
    def __init__(
        self,
        data_file,
        dV=0.01,
        nV=10**6,
        bubble_profile="tanh",
        profile_alpha=1.7,
        profile_n_r=2048,
        profile_n_interp=128,
        profile_adaptive=True,
    ):
        
        self.Me, self.z, self.C, self.xe, self.V_values, self.PV0 = bubble_pdf.extract_bubble_pdf(data_file, dV=dV, nV=nV, verbose=False)
        self.dV = dV * Mpc**3
        self.V_edges = np.arange(self.PV0.shape[1] + 1) * self.dV
        self.R_edges = (3*self.V_edges / (4*np.pi))**(1/3)
        self.R_values = (3*self.V_values/ (4*np.pi))**(1/3)
        self.dR  = np.diff(self.R_edges)                 # width per bin
        self.PR0  = self.PV0 * (self.dV / self.dR)

        self.F = (-self.xe / np.log(1-self.xe))
        # R_values = (1-d array indexed by R0)
        # PR0 = (2-d indexed by z, P_0(R0))
        # F = (1-d indexed by redshift)
        # 2d array indexed by (z, R)
        self.R_eff = self.R_values[np.newaxis,:] / self.F[:,np.newaxis]**(1/3)
        self.V_eff = self.V_values[np.newaxis,:] / self.F[:,np.newaxis]
        self.dR_eff = np.diff(self.R_edges / self.F[:,np.newaxis]**(1/3))
        # PR = (2d indexed by z, P(R))
        self.PR = self.F[:,np.newaxis]**(1/3) * self.PR0

        self.ps = Power_Spectra()
        self.dndm = deepcopy(mass_function_interp(self.z))
        self.dndlogm = deepcopy(log_mass_function_interp(self.z))
        self.m = deepcopy(_mass_array)
        self.log10m = deepcopy(np.log10(_mass_array))
        self.b = halo_bias(self.z, self.m)
        i_Me = int(find_closest_index(self.Me, self.m))
        if i_Me > 0:
            self.dndm[:, :i_Me] = 0
            self.dndlogm[:, :i_Me] = 0
            self.m[:i_Me] = 0
            self.log10m[:i_Me] = 0
    
        self.eps = 0.068
        self.xtot = (1-self.eps)+self.eps*self.xe

        self.n_m = simpson(y=self.dndm, x=self.m, axis=1)
        self.X_poisson =  self.n_m * np.sum(self.PR * self.V_eff * self.dR_eff, axis=1)
        self.xe_poisson = 1-np.exp(-self.X_poisson)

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
        self._bubble_R_norm = np.sum(self.V_eff * self.PR * self.dR_eff, axis=1)

    @staticmethod
    def _array_cache_key(values):
        arr = np.ascontiguousarray(np.atleast_1d(np.asarray(values, dtype=float)))
        return (arr.shape, arr.dtype.str, arr.tobytes())

    @staticmethod
    def _experiment_cache_key(experiment):
        key = [type(experiment).__name__, float(getattr(experiment, "fsky", np.nan))]
        for attr in ("zarray", "ngarray", "bgarray", "mginterplist"):
            if hasattr(experiment, attr):
                arr = np.ascontiguousarray(np.atleast_1d(np.asarray(getattr(experiment, attr), dtype=float)))
                key.append((attr, arr.shape, arr.dtype.str, arr.tobytes()))
        return tuple(key)

    def _bubble_window_for_z(self, karray, iz):
        if self.bubble_profile == "top_hat":
            window = W(karray[np.newaxis, :], self.R_eff[iz, :, np.newaxis])
            return window.T

        window = bubble_profiles.tanh_window_interpolated_mpc(
            karray * Mpc,
            self.R_eff[iz] / Mpc,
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

        r_integral = np.empty((len(self.z), len(karray)), dtype=float)
        for iz in range(len(self.z)):
            window = self._bubble_window_for_z(karray, iz)
            weights = self.V_eff[iz] * self.PR[iz] * self.dR_eff[iz]
            r_integral[iz] = window @ weights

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
        else:
            nz, n_r = self.R_eff.shape
            window = np.empty((nz, len(karray), n_r), dtype=float)
            for iz, z in enumerate(self.z):
                window_interp = bubble_profiles.tanh_window_interpolated_mpc(
                    karray * Mpc,
                    self.R_eff[iz] / Mpc,
                    z=float(z),
                    alpha=self.profile_alpha,
                    n_r=self.profile_n_r,
                    n_interp=self.profile_n_interp,
                    adaptive=self.profile_adaptive,
                )
                window[iz] = window_interp.T

        self._window_cache[cache_key] = window
        return window

    
    def Pge1h(self, karray, experiment, intpoints=1000):

        prefactor = self.eps / self.xtot * (1-self.xe)

        karray=np.atleast_1d(np.asarray(karray, dtype=float))
        cache_key = (self._array_cache_key(karray), self._experiment_cache_key(experiment))
        if cache_key in self._pge1h_cache:
            return self._pge1h_cache[cache_key].copy()

        ### First lets do the integral over M:
        Ng = experiment.ng(self.z)
        Mg = experiment.Mg(self.z)

        #Make all fge entries 1 for now, since this is the case if Me < Mg
        fge = np.ones_like(Mg)

        # Identify the indices where Mg <= Me (only these will require performing the integration)
        valid_indices = Mg <= self.Me

        if np.any(valid_indices):  # Check if there are any valid indices
            integrand = (
                self.dndm[valid_indices]
                * self.m[np.newaxis, :]
                / (Mg[valid_indices, np.newaxis] * Ng[valid_indices, np.newaxis])
            )
            fge[valid_indices] = simpson(y=integrand, x=self.m, axis=1)
        
        ### Now for the integral over R!
        R_integral = self._bubble_R_integral(karray)
        
        result = prefactor[:, np.newaxis]*fge[:, np.newaxis]*R_integral
        self._pge1h_cache[cache_key] = result
        return result.copy()
    
    
    def beta_He(self, karray, intpoints=100):
        karray=np.atleast_1d(np.asarray(karray, dtype=float))
        cache_key = self._array_cache_key(karray)
        if cache_key in self._beta_he_cache:
            return self._beta_he_cache[cache_key].copy()

        M_numerator = simpson(y=self.dndm * self.b, x=self.m, axis=1)
        M_denominator = simpson(y=self.dndm, x=self.m, axis=1)

        b_b = M_numerator / M_denominator

        R_integral = self._bubble_R_integral(karray)
        W_average = np.divide(
            R_integral,
            self._bubble_R_norm[:, np.newaxis],
            out=np.zeros_like(R_integral),
            where=self._bubble_R_norm[:, np.newaxis] != 0,
        )

        result = (-(1-self.xe)*np.log(1-self.xe)*b_b)[:,np.newaxis]*W_average
        self._beta_he_cache[cache_key] = result
        return result.copy()
    

    def Pge2h(self, karray, experiment):
        karray=np.atleast_1d(karray)
        cache_key = (self._array_cache_key(karray), self._experiment_cache_key(experiment))
        if cache_key in self._pge2h_cache:
            return self._pge2h_cache[cache_key].copy()

        betag = beta_g(self.z, karray, experiment)
        betaHe = self.beta_He(karray)
        ps = self.ps.lin_spec(self.z, np.min(karray), np.max(karray), n=len(karray))
        result = self.eps/ self.xtot[:,np.newaxis] *betaHe * betag*ps[1]
        self._pge2h_cache[cache_key] = result
        return result.copy()

