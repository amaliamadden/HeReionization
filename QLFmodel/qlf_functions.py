from core.preamble import *
from core.my_units import *
from core.hmf_wrapper import *
from core.hmf_wrapper import _mass_array, _dndlog10m_arrays
from core.camb_wrapper import *
import scipy


L_sun = 3.828*10**26*Watt

L_0 = 78.3359* L_sun #solar luminosity units

def Mbol(L):
    return -2.5 * np.log10(L/L_0)

def apparent_mag(L, z): #apparent magnitude as a function of luminosity and redshift
    M = Mbol(L)
    dl = (1+z)*chi(z)/Mpc
    return M + 5*np.log10(dl)+25
    
def invert_mag(m, z): #invert apparent magnitude to get luminosity back
    dl = (1+z)*chi(z)/Mpc 
    Mbol = m - 5*np.log10(dl)-25
    return L_0 *10**(-Mbol/2.5)   


### QLF PARAMETERS: ###

#Best fit A: coeffs from hopkins fit to QLF;

a0 = 0.8569; a1 = -0.2614; a2 = 0.0200; 
b0 = 2.5375; b1 = -1.0425; b2 = 1.1201; 
c0 = 13.0088; c1 = -0.5759; c2 = 0.4554; 
d0 = -3.5426; d1 = -0.3936; 
zref = 2; 


# #Best fit B: coeffs from hopkins fit to QLF;

# a0 = 0.3563; a1 = -0.6006; a2 = 0; 
# b0 = 2.4709; b1 = -0.9963; b2 = 1.0716; 
# c0 = 12.9656; c1 = -0.5758; c2 = 0.4698; 
# d0 = -3.6276; d1 = -0.3444; 
# zref = 2; 


def gamma1(z, a0, a1, a2):
    return a0 + a1*(1+z) + a2*(2*(1+z)**2-1)

def gamma2(z, zref, b0, b1, b2):
    return 2 * b0 / (((1+z)/(1+zref))**b1 + ((1+z) / (1+zref))**b2)

def Log10Lstar(z, zref, c0, c1, c2):
    return 2 * c0 / (((1+z)/(1+zref))**c1 + ((1+z) / (1+zref))**c2)

def Log10phistar(z, d0, d1):
    return d0+d1*(1+z)

def phibol_log(z, L):
    phistar = 10**(Log10phistar(z,d0,d1)) / Mpc**3
    Lstar = 10**(Log10Lstar(z, zref, c0, c1, c2)) * L_sun
    return phistar / ((L/Lstar)**gamma1(z,a0,a1,a2)+(L/Lstar)**gamma2(z, zref, b0, b1, b2))

def phibol(z, L):
    phistar = 10**(Log10phistar(z,d0,d1)) / Mpc**3
    phistar_prime = phistar/np.log(10)
    alpha = -(gamma1(z,a0,a1,a2)+1)
    beta = -(gamma2(z, zref, b0, b1, b2)+1)
    Lstar = 10**(Log10Lstar(z, zref, c0, c1, c2)) * L_sun
    return (phistar_prime/Lstar) / ((L/Lstar)**(-alpha)+(L/Lstar)**(-beta))

#Convert bolometric luminosity to B-band luminosity, following eq.5 in Shen et al. 2020
def L_bol2band(Lbol, C1=1.862, C2=4.870, K1=-0.361, K2=-0.0063):
    return (C1*(Lbol/(10**10*L_sun))**K1+ C2*(Lbol/(10**10*L_sun))**K2)**(-1) * Lbol

def dLbol_dLband(Lbol, C1=3.759, C2=9.830, K1=-0.361, K2=-0.0063):
    Lref = 10**10*L_sun
    term1 = C1 * (Lbol / Lref)**K1
    term2 = C2 * (Lbol / Lref)**K2

    numerator = -(term1 + term2)**2
    denominator = C1 * (-1 + K1) * (Lbol / Lref)**K1 + C2 * (-1 + K2) * (Lbol / Lref)**K2

    return numerator / denominator

#L in solar luminosity, R in Mpc
def R_ion(L, x_uni=1):
    Lbband = L_bol2band(L)
    return 14*(1/x_uni * Lbband/(10**12*L_sun))**(1/3)*Mpc

def V_ion(L, x_uni=1):
    Lbband = L_bol2band(L)
    4/3 * np.pi * (14*Mpc)**3*(1/x_uni * L/(10**12*L_sun))

def photon_rate(L):
    #L = L_bol2band(L)
    return 1.4*10**55*Second**-1*(L/(10**12*L_sun)) # per second 

def dLbol_dLband(Lbol, C1=3.759, C2=9.830, K1=-0.361, K2=-0.0063):
    Lref = 10**10*L_sun
    term1 = C1 * (Lbol / Lref)**K1
    term2 = C2 * (Lbol / Lref)**K2

    numerator = -(term1 + term2)**2
    denominator = C1 * (-1 + K1) * (Lbol / Lref)**K1 + C2 * (-1 + K2) * (Lbol / Lref)**K2

    return numerator / denominator

alpha_a = 2.18*10**(-12)*CentiMeter**3*Second**-1
OmegaB = 0.0457
nHe = OmegaB*Yp*RhoCrit / (4*amu)
nH = OmegaB*(1-Yp)*RhoCrit / (amu)

def ion_rate(z, xe, C, abs):
    ne = ((1+xe)*nHe + nH) * (1+z)**3
    # Integrate phibol
    def integrand(Lbol):        
        Lband = L_bol2band(Lbol)
        return phibol(z, Lbol)*photon_rate(Lband)
    L_vals = np.logspace(0, np.log10(10**20*L_sun), 100)
    dL = np.diff(L_vals)
    L_mid = 0.5 * (L_vals[:-1] + L_vals[1:])
    integral = np.sum(integrand(L_mid) * dL)
    dz_conv = -(1+z)*H(z)
    recomb = C * alpha_a * ne * xe
    return dz_conv**-1 * (integral/nHe - recomb)


### SOLVE ODE TO GET IONISATION HISTORY ###

xe0 = 0.0   # Initial condition

z_vals = np.linspace(7, 2.0, 100)

C_values = [0, 1, 2, 3]

x_solutions = [solve_ivp(ion_rate, [z_vals[0], z_vals[-1]], [xe0], args=(C,1), t_eval=z_vals).y[0] for C in C_values]

xe_history = scipy.interpolate.RegularGridInterpolator((C_values, z_vals), x_solutions)


### GENERATE N_b(V): ###

L_bolvalues=np.logspace(np.log10(10**1*L_sun),np.log10(10**30*L_sun), 1000)
L_bandvalues = L_bol2band(L_bolvalues)

#invert to get Lband from Lbol
L_band2bol = interp1d(L_bandvalues, L_bolvalues, kind='linear', fill_value="extrapolate")

def V_to_L(V_ion, t_q, x_uni=1, L_threshold = 10**8*L_sun):
    L =  3/(4*np.pi) * V_ion * (14*Mpc)**-3 * x_uni * (10**12*L_sun) * 1/(t_q/(10**7*Year))
    L = L_band2bol(L)
    # #L THRESHOLD is the minimum possible quasar luminosity. Bubbles can't exist below this!
    #L[L < L_threshold] = 0
    return L

def Nb_V(Vmin, Vmax, nbins, zi, zf, t_q, Me): #bubble number per halo per bubble volume

    Vbins = np.logspace(np.log10(Vmin), np.log10(Vmax), nbins+1)
    Lbins = V_to_L(Vbins, t_q)
    zlist = np.linspace(zi, zf, 50)

    dLdV = 10**12*L_sun * 10**7*Year / (t_q*14*Mpc**3)

    Z, L = np.meshgrid(zlist, Lbins, indexing='ij')
    integrand_matrix = phibol(Z, L) / t_q  * dLdV  * (dt2dz(Z))**-1 


    mf = Mass_Function()
    nh_list = []
    for z in zlist:
        mf.update(z=z)
        i = int(find_closest_index(Me, mf.m))
        Nthreshold2 =  simps(mf.dndm[i:], mf.m[i:])
        nh_list.append(Nthreshold2)
    nh_list = np.array(nh_list)
    
    N_b_z = integrand_matrix / nh_list[:, np.newaxis]

    # Integrate over z
    z_integral = simps(N_b_z, zlist, axis=0)

    return Vbins, z_integral



