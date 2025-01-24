from core.preamble import *
from core.my_units import *
from core.hmf_wrapper import *
from core.hmf_wrapper import _mass_array, _dndlog10m_arrays
from core.camb_wrapper import *
from core.kszfunctions import *
import QLFmodel.bubble_pdf_func as bubble_pdf_func
import scipy
from scipy.interpolate import RegularGridInterpolator


L_sun = 3.828*10**26*Watt

def read_qlf(filename):
    """Returns pair of 1-d numpy arrays (L_B/Lsol, dPhi/d(log L_B)."""

    a = np.loadtxt(filename)
    LB = 10**a[:,0] * (erg/Second)           # convert ergs/sec -> L
    dPhi_dlogLB = a[:,4] / np.log(10.) * Mpc**-3   # convert dPhi/d(log10 L) -> dPhi/d(ln L)
    return LB, dPhi_dlogLB

redshifts = [2, 3, 4, 5, 6]  # etc...
filenames = ["QLFmodel/qc/qlf_z2.txt", "QLFmodel/qc/qlf_z3.txt", "QLFmodel/qc/qlf_z4.txt", "QLFmodel/qc/qlf_z5.txt", "QLFmodel/qc/qlf_z6.txt"]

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
dPhi_interpolator = RegularGridInterpolator(LB_points, all_dPhi)

#L in solar luminosity, R in Mpc
def R_ion(L, x_uni=1): #for B band
    return 14*(1/x_uni * L/(10**12*L_sun))**(1/3)*Mpc

def V_ion(L, x_uni=1): #for B band
    return 4/3 * np.pi * (14*Mpc)**3*(1/x_uni * L/(10**12*L_sun))

def photon_rate(L):
    #for B band
    return 2*10**55*Second**-1*(L/(10**12*L_sun)) # per second 

alpha_a = 2.18*10**(-12)*CentiMeter**3*Second**-1
OmegaB = 0.0457
nHe = OmegaB*Yp*RhoCrit / (4*amu)
nH = OmegaB*(1-Yp)*RhoCrit / (amu)

def ion_rate(z, xe, C, abs):
    ne = ((1+xe)*nHe + nH) * (1+z)**3
    # Integrate phibol
    def integrand(Lbol):        
        return dPhi_interpolator((z, Lbol))*photon_rate(Lbol)
    L_vals = np.logspace(np.log10(all_LB[0][0]), np.log10(all_LB[0][-1]), 1000)
    dL = np.diff(np.log(L_vals/L_sun))
    L_mid = 0.5 * (L_vals[:-1] + L_vals[1:])
    integral = np.sum(integrand(L_mid) * dL)
    dz_conv = -(1+z)*H(z)
    recomb = C * alpha_a * ne * xe
    return dz_conv**-1 * (integral/nHe - recomb)


### SOLVE ODE TO GET IONISATION HISTORY ###

xe0 = 0.0   # Initial condition

z_vals = np.linspace(6, 2.0, 100)

C_values = [0, 1, 2, 3]

x_solutions = [solve_ivp(ion_rate, [z_vals[0], z_vals[-1]], [xe0], args=(C,1), t_eval=z_vals).y[0] for C in C_values]

xe_history = scipy.interpolate.RegularGridInterpolator((C_values, z_vals), x_solutions)

def xe_capped(C, z_values):
    z_unsorted=np.atleast_1d(z_values)
    z_sorted = np.sort(z_unsorted)[::-1]
    print("redshift ordered to earliest first")
    xe_vals = xe_history((C, z_sorted))
    # Create a boolean mask where elements are <= 1
    mask = xe_vals <= 1

    # Apply the mask to filter the array
    filtered_xe = xe_vals[mask]
    filtered_z = z_sorted[mask]

    return filtered_z, filtered_xe

### GENERATE N_b(V): ###

def V_to_L(V_ion, t_q, x_uni=1, L_threshold = 10**8*L_sun):
    Lbol =  3/(4*np.pi) * V_ion * (14*Mpc)**-3 * x_uni * (10**12*L_sun) * 1/(t_q/(10**7*Year))
    #L = L_band2bol(L)
    return Lbol

def Nb_V(Vmin, Vmax, nbins, zi, zf, t_q, Me, C=0): #bubble number per halo per bubble volume

    Vbins = np.logspace(np.log10(Vmin), np.log10(Vmax), nbins+1)
    Lbins = V_to_L(Vbins, t_q)
    zlist = np.linspace(zi, zf, 50)
    zlist_capped = xe_capped(C, zlist)[0]
    #dLogLdV = 1 / V_ion(L)
    Z, L = np.meshgrid(zlist_capped, Lbins, indexing='ij')
    integrand_matrix = dPhi_interpolator((Z, L)) / t_q  * 1 / V_ion(L)  * (dt2dz(Z))**-1 

    mf = Mass_Function()
    nh_list = []
    for z in zlist_capped:
        mf.update(z=z)
        i = int(find_closest_index(Me, mf.m))
        Nthreshold2 =  simps(mf.dndm[i:], mf.m[i:])
        nh_list.append(Nthreshold2)
    nh_list = np.array(nh_list)
    
    N_b_z = integrand_matrix / nh_list[:, np.newaxis]

    # Integrate over z
    z_integral = simps(N_b_z, zlist_capped, axis=0)

    return Vbins, z_integral




### QLF BUBBLE MODEL ####

class QLF_model:
    def __init__(self, data_file, Me, zarray, cluster_coeff, dV=0.1, nV=10**6):
        self.Me = Me #CONSIDER SELECTING THIS FROM DATA FILE
        z_unsorted=np.atleast_1d(zarray)
        self.zarray = np.sort(z_unsorted)[::-1]
        print("redshift ordered to earliest first")
        self.xe = xe_history((cluster_coeff, self.zarray))
        self.ps = Power_Spectra()
        self.dndm = deepcopy(mass_function_interp(self.zarray))
        self.dndlogm = deepcopy(log_mass_function_interp(self.zarray))
        self.m = deepcopy(_mass_array)
        self.log10m = deepcopy(np.log10(_mass_array))
        self.b = halo_bias(self.zarray, self.m)
        i_Me = np.argmin(np.abs(self.m- self.Me))
        if i_Me > 0:
            self.dndm[:, :i_Me-1] = 0
            self.dndlogm[:, :i_Me-1] = 0
            self.m[:i_Me-1] = 0
            self.log10m[:i_Me-1] = 0
    
        self.eps = 0.068
        self.xtot = (1-self.eps)+self.eps*self.xe

        self.interp_PV = bubble_pdf_func.extract_bubble_pdf(data_file, dV=dV, nV=nV, verbose=False)
        

    def x_e_2(self):
        R_values = np.logspace(np.log10(0.01*Mpc), np.log10(30*Mpc), num=1000)
        P_Rb = bubble_pdf_func.P_R(self.interp_PV, R_values, self.zarray)
        n_m = simpson(y=self.dndm, x=self.m, axis=1)
        integ = n_m * simpson(P_Rb * 4/3*np.pi*R_values**3, x=R_values, axis=1)
        print(integ)
        return 1-np.exp(-integ)

    
    def Pge1h(self, karray, experiment, intpoints=1000):

        prefactor = self.eps / self.xtot * (1-self.xe)

        karray=np.atleast_1d(karray)

        ### First lets do the integral over M:
        Ng = experiment.ng(self.zarray)
        Mg = experiment.Mg(self.zarray)

        #Make all fge entries 1 for now, since this is the case is Me < Mg
        fge = np.ones_like(Mg)

        # Identify the indices where Mg <= Me (only these will require performing the integration)
        valid_indices = Mg <= self.Me

        if np.any(valid_indices):  # Check if there are any valid indices
            fge[valid_indices] = simpson(y=self.dndm * self.m[np.newaxis, :] / (Mg[valid_indices, np.newaxis] * Ng[valid_indices, np.newaxis]), x=self.m, axis=1)
        
        ### Now for the integral over R!
        R_integral = np.zeros((len(self.zarray),len(karray)))
        for i, k in enumerate(karray):
            R_values = np.logspace(np.log10(0.01*Mpc), np.log10(10*Mpc), num=intpoints) 
            integrand_values = 4/3 * np.pi * W(k, R_values) * R_values**3 * bubble_pdf_func.P_R(self.interp_PV, R_values, self.zarray)
            integral = simpson(y=integrand_values, x=R_values, axis=1)
            R_integral[:,i] = integral
        
        return prefactor[:, np.newaxis]*fge[:, np.newaxis]*R_integral
    
    
    def beta_He(self, karray, intpoints=1000):
        karray=np.atleast_1d(karray)
        M_numerator = simpson(y=self.dndm * self.b, x=self.m, axis=1)
        M_denominator = simpson(y=self.dndm, x=self.m, axis=1)

        b_b = M_numerator / M_denominator

        W_average = np.zeros((len(self.zarray),len(karray)))
        for i, k in enumerate(karray):
            R_values = np.logspace(np.log10(0.01*Mpc), np.log10(30*Mpc), num=intpoints)
            V = 4/3 * np.pi * R_values**3 
            P_Rb = bubble_pdf_func.P_R(self.interp_PV, R_values, self.zarray)
            n_b = M_denominator[:, np.newaxis] * P_Rb
            numerator_integrand = V * W(k, R_values) * n_b
            denominator_integrand = V* n_b
            numerator = simpson(y=numerator_integrand, x=R_values, axis=1)
            denominator = simpson(y=denominator_integrand, x=R_values, axis=1)
            W_average[:,i] = numerator / denominator 

        return  (-(1-self.xe)*np.log(1-self.xe)*b_b)[:,np.newaxis]*W_average
    

    def Pge2h(self, karray, experiment):
        karray=np.atleast_1d(karray)
        betag = beta_g(self.zarray, karray, experiment)
        betaHe = self.beta_He(karray)
        ps = self.ps.lin_spec(self.zarray, np.min(karray), np.max(karray), n=len(karray))
        return self.eps/ self.xtot[:,np.newaxis] *betaHe * betag*ps[1] 




