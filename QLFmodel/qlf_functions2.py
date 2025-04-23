
from core.preamble import *
from core.my_units import *
from core.hmf_wrapper import *
from core.hmf_wrapper import _mass_array, _dndlog10m_arrays
from core.camb_wrapper import *
from core.kszfunctions import *
import QLFmodel.bubble_pdf_func as bubble_pdf_func
import scipy
from scipy.interpolate import RegularGridInterpolator

def read_qlf(filename):
    """Returns pair of 1-d numpy arrays (L_B/Lsol, dPhi/d(log L_B)."""

    a = np.loadtxt(filename)
    LB = 10**a[:,0] * (erg/Second)           # convert ergs/sec -> L
    dPhi_dlogLB = a[:,4] / np.log(10.) * Mpc**-3   # convert dPhi/d(log10 L) -> dPhi/d(ln L)
    return LB, dPhi_dlogLB

def plot_qlf(filename, label):
    LB, dPhi_dlogLB = read_qlf(filename)
    plt.plot(LB, LB * dPhi_dlogLB, label=label)

redshifts = [2, 3, 4, 5, 6]  # etc...
#filenames = ["QLFmodel/qc/qlf_z2.txt", "QLFmodel/qc/qlf_z3.txt", "QLFmodel/qc/qlf_z4.txt", "QLFmodel/qc/qlf_z5.txt", "QLFmodel/qc/qlf_z6.txt"]
filenames = [
    f"qc/qlf_z{z}.txt"
    for z in redshifts
]

# Read everything into Python
all_LB   = []
all_dPhi = []
for fn in filenames:
    LB, dPhi = read_qlf(fn)
    all_LB.append(LB)
    all_dPhi.append(dPhi)

all_LB   = np.array(all_LB)     # shape = (N, ?) 
all_dPhi = np.array(all_dPhi)   # shape = (N, ?)
redshifts = np.array(redshifts)

# Define the grid points
LB_points = (redshifts, all_LB[0])
dPhi_interpolator = RegularGridInterpolator(LB_points, all_dPhi, bounds_error=False, fill_value=None)

def photon_rate(L):
    #for B band
    return 2*10**55*Second**-1*(L/(10**12*L_sun)) # per second 

alpha_a = 2.18*10**(-12)*CentiMeter**3*Second**-1
OmegaB = 0.0457
nHe = OmegaB*Yp*RhoCrit / (4*amu)
nH = OmegaB*(1-Yp)*RhoCrit / (amu)

nbins=100
Lmin = L_sun
Lmax = 10**16*L_sun
L_vals = np.logspace(np.log10(Lmin), np.log10(Lmax), nbins+1)
dlogL = np.diff(np.log(L_vals/L_sun)) #I think the output of the black box is dphi/dlogL... hence the log here
L_mid = np.sqrt(L_vals[:-1]*L_vals[1:])
Ndot = photon_rate(L_mid)

def ion_rate(z, xe, C, abs):
    ne = ((1+xe)*nHe + nH) * (1+z)**3
    # Integrate phibol
    phi = dPhi_interpolator((z, L_mid))
    integral = np.dot(phi * Ndot, dlogL) 
    recomb = C * alpha_a * ne * xe
    return (dt2dz(z))**-1 * (integral/nHe - recomb)
    

### SOLVE ODE TO GET IONISATION HISTORY ###

xe0 = 0.0   # Initial condition

z_vals = np.linspace(6, 2.0, 1000)

C_values = [0, 1, 2, 3, 4, 5]

x_solutions = [solve_ivp(ion_rate, [z_vals[0], z_vals[-1]], [xe0], args=(C,1), t_eval=z_vals).y[0] for C in C_values]
 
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




### GENERATE N_b(V): ###

#L in solar luminosity, R in Mpc
def R_ion_0(L,tq=10**7*Year, x_uni=1): #for B band at time t=0
    return 14*((t_q/(10**7*Year)) * 1/x_uni * L/(10**12*L_sun))**(1/3)*Mpc

def V_ion_0(L, tq=10**7*Year, x_uni=1): #for B band at time t=0
    return 4/3 * np.pi * (14*Mpc)**3*((t_q/(10**7*Year))*1/x_uni * L/(10**12*L_sun))

def y(C, zi, zf):
    ne = ((1+xe)*nHe + nH) * (1+z)**3
    def integrand(z):
        return -(1+z)**2*C / H(z)
    integral, error = quad(integrand, zi, zf)
    return alpha_a * ne * integral

def V_ion_t(L, C, xe, zi, zf, tq=10**7*Year): #time dependent version, for B band
    exp_factor = np.exp(-y(C, xe, zi, zf))
    return exp_factor * 4/3 * np.pi * (14*Mpc)**3*((t_q/(10**7*Year)) * L/(10**12*L_sun))

def V_to_L(V_ion, t_q):
    Lb =  (3/(4*np.pi) * V_ion * (14*Mpc)**-3 * (10**12*L_sun) * 1/(t_q/(10**7*Year)))[np.newaxis,:]
    return Lb

def V_to_L_t(V_ion, t_q, zi, zf, xe, C): #time dependent version
    exp_factor = np.exp(y(C, xe, zi, zf))
    Lb =  exp_factor*(3/(4*np.pi) * V_ion * (14*Mpc)**-3 * (10**12*L_sun) * 1/(t_q/(10**7*Year)))[np.newaxis,:]
    return Lb

def N_M_V(Vmin, Vmax, nbins, zi, zf, t_q, Me, C=0): #bubble number per halo per bubble volume
    
    zlist = np.linspace(zi, zf, 100)
    xe = xe_capped(C, zlist)

    ne = ((1+xe[1])*nHe + nH)
    y_integral = simps(-(1+xe[0])**2 / H(xe[0]), xe[0])
    y_t = alpha_a * ne * C * y_integral
    exp_factor = np.exp(y_t)

    Z = np.tile(xe[0].reshape(-1, 1), (1, nbins))
    Vedges = np.logspace(np.log10(Vmin), np.log10(Vmax), nbins+1)
    dV = np.diff(Vedges)
    V_center_geo = np.sqrt(Vedges[:-1] * Vedges[1:])
    L =  exp_factor[:,np.newaxis]*(3/(4*np.pi) * V_center_geo * (14*Mpc)**-3 * (10**12*L_sun) * 1/(t_q/(10**7*Year)))[np.newaxis,:]

    integrand_matrix = dPhi_interpolator((Z, L)) / t_q  * 1 / V_center_geo[np.newaxis,:]  * (dt2dz(Z))**-1 
    z_integral = simps(integrand_matrix, Z, axis=0) # Integrate over z

    mf = Mass_Function()
    mf.update(z=zf)
    i = int(find_closest_index(Me, mf.m))
    n_h =  simps(mf.dndm[i:], mf.m[i:])

    Nq = 1/n_h * z_integral

    #print(np.sum(z_integral*V_center_geo*dV)) #for testing purposes

    return V_center_geo, Nq, xe[1][-1]


### QLF BUBBLE MODEL ####

class QLF_model:
    def __init__(self, data_file, dV=0.01, nV=10**6):
        
        self.Me, self.z, self.C, self.xe, self.V_values, self.PV0 = bubble_pdf_func.extract_bubble_pdf(data_file, dV=dV, nV=nV, verbose=False)
        self.dV = dV * Mpc**3
        self.V_edges = np.arange(self.PV0.shape[1] + 1) * self.dV
        self.R_edges = (3*self.V_edges / (4*np.pi))**(1/3)
        self.R_values = (3*self.V_values/ (4*np.pi))**(1/3)
        self.dR  = np.diff(self.R_edges)                 # width per bin
        self.PR0  = self.PV0 * (self.dV / self.dR)
        #print('V Normalization =', self.dV * np.sum(self.PV0, axis=1)) #for testing
        #print('R Normalization =', np.sum(self.PR0 * self.dR0, axis=1)) #for testing
        self.F = -self.xe / np.log(1-self.xe)
        self.R_eff = self.F[:,np.newaxis] * self.R_values[np.newaxis,:]
        self.R_eff_edges = self.F[:,np.newaxis] * self.R_edges[np.newaxis,:]
        self.dR_eff = np.diff(self.R_eff_edges)   
        
        self.PR = np.empty_like(self.PR0)    # shape (z, R)
        for im in range(self.PR0.shape[0]):
            # 1D interp along radius for each redshift
            P0_slice   = self.PR0[im, :]
            P0_eff     = np.interp(self.R_eff[im,:], self.R_values, P0_slice, left=0.0, right=0.0)
            self.PR[im,:] = self.F[im] * P0_eff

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
        self.X_poisson =  self.n_m * np.sum(self.PR * self.V_values * self.dR, axis=1)
        self.xe_poisson = 1-np.exp(-self.X_poisson)

    
    def Pge1h(self, karray, experiment, intpoints=1000):

        prefactor = self.eps / self.xtot * (1-self.xe)

        karray=np.atleast_1d(karray)

        ### First lets do the integral over M:
        Ng = experiment.ng(self.z)
        Mg = experiment.Mg(self.z)

        #Make all fge entries 1 for now, since this is the case if Me < Mg
        fge = np.ones_like(Mg)

        # Identify the indices where Mg <= Me (only these will require performing the integration)
        valid_indices = Mg <= self.Me

        if np.any(valid_indices):  # Check if there are any valid indices
            fge[valid_indices] = simpson(y=self.dndm * self.m[np.newaxis, :] / (Mg[valid_indices, np.newaxis] * Ng[valid_indices, np.newaxis]), x=self.m, axis=1)
        
        ### Now for the integral over R!
        R_integral = np.zeros((len(self.z),len(karray)))
        for i, k in enumerate(karray):
            integrand_values = 4/3 * np.pi * W(k, self.R_values) * self.R_values**3 * self.PR
            integral = simpson(y=integrand_values, x=self.R_values, axis=1)
            R_integral[:,i] = integral
        
        return prefactor[:, np.newaxis]*fge[:, np.newaxis]*R_integral
    
    
    def beta_He(self, karray, intpoints=1000):
        karray=np.atleast_1d(karray)
        M_numerator = simpson(y=self.dndm * self.b, x=self.m, axis=1)
        M_denominator = simpson(y=self.dndm, x=self.m, axis=1)

        b_b = M_numerator / M_denominator

        W_average = np.zeros((len(self.z),len(karray)))
        for i, k in enumerate(karray):
            n_b = M_denominator[:, np.newaxis] * self.PR
            numerator_integrand = self.V_values * W(k, self.R_values) * n_b
            denominator_integrand = self.V_values * n_b
            numerator = simpson(y=numerator_integrand, x=self.R_values, axis=1)
            denominator = simpson(y=denominator_integrand, x=self.R_values, axis=1)
            W_average[:,i] = numerator / denominator 

        return  (-(1-self.xe)*np.log(1-self.xe)*b_b)[:,np.newaxis]*W_average
    

    def Pge2h(self, karray, experiment):
        karray=np.atleast_1d(karray)
        betag = beta_g(self.z, karray, experiment)
        betaHe = self.beta_He(karray)
        ps = self.ps.lin_spec(self.z, np.min(karray), np.max(karray), n=len(karray))
        return self.eps/ self.xtot[:,np.newaxis] *betaHe * betag*ps[1] 




