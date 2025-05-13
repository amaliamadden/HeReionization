import numpy as np
import numpy.testing as npt
import scipy
from scipy import stats
from scipy.interpolate import interp1d
from scipy.interpolate import RegularGridInterpolator
import matplotlib.pyplot as plt
#from tqdm import tqdm, tqdm_notebook
import random
from time import time as tictoc
from scipy.optimize import fmin
from scipy.optimize import minimize
from scipy.optimize import brentq
from scipy.integrate import quad
from scipy.integrate import simps
from scipy.integrate import simpson
from scipy.integrate import odeint
from scipy.integrate import solve_ivp
import csv
from copy import deepcopy

from IPython.core.display import display, HTML
from IPython.display import display, clear_output
display(HTML("<style>.container { width:100% !important; }</style>"))
np.set_printoptions(edgeitems=3, linewidth=200) 

plt.rcdefaults()
fontsize = 12
from matplotlib import font_manager
from matplotlib import rcParams
from matplotlib import rc
rcParams['font.family'] = 'sans-serif'
font_manager.findfont('serif', rebuild_if_missing=True)
rcParams.update({'font.size':fontsize})
#rc('text', usetex=True)

from hmf import MassFunction 
import camb
from camb import model

from core.my_units import *

#COLORS (from https://tsitsul.in/blog/coloropt/):
xgfs = [(0.25098039215686274, 0.3254901960784314, 0.8274509803921568), (0.8666666666666667, 0.7019607843137254, 0.06274509803921569), (0.7098039215686275, 0.11372549019607843, 0.0784313725490196), (0.0, 0.7450980392156863, 1.0), (0.984313725490196, 0.28627450980392155, 0.6901960784313725), (0.0, 0.6980392156862745, 0.36470588235294116), (0.792156862745098, 0.792156862745098, 0.792156862745098)]


#### GENERAL COSMOLOGY FUNCTIONS ####

h=0.7

#Hubble parameter
def H(z):
    return Hubble0 * (OmegaM * (1 + z)**3 + (1-OmegaM-OmegaLambda)*(1+z)**2+ OmegaLambda)**0.5

#comoving distance
def chi(z):
    integrand = lambda x: 1 / H(x)
    int2 = lambda z: quad(integrand, 0, z)[0]
    vec_int = np.vectorize(int2)
    return vec_int(z)

#Inverse of comoving distance:
# Calculate chi(z) for a range of z values:
z_values = np.linspace(0, 10, 1000)
chi_values = []
for z in z_values:
    integrand = lambda zp: 1 / H(zp)
    result, _ = quad(integrand, 0, z)
    chi_values.append(result)
    
#Invert chi to get a redshift back:
chi_inverse = interp1d(chi_values, z_values, kind='linear', bounds_error=False, fill_value=None)

def D0_integrand(x):
    return  H(x)**(-3)*(1+x)
D0, D0_error = (quad(D0_integrand, 0, np.infty))

def growth_factor(z):
    def integrand(x):
        return  H(x)**(-3)*(1+x)
    integral = np.vectorize(lambda z0: quad(integrand, z0, np.infty)[0])(z)
    return H(z)/Hubble0 * integral * D0**(-1)

def growth_factor2(z): #alternative code check?
    def integrand(zp): 
        return (1+zp)*(H(0)**3)/(H(zp)**3)
    E_z = H(z)/H(0)
    results = 5 * OmegaM / 2 * E_z * np.vectorize(lambda z0: quad(integrand, z0, np.inf)[0])(z)
    return results

#Window function
def W(k, R):
    x = k * R
    # compute the generic expression safely (we'll never actually use the x==0 slots)
    numer = 3 * (np.sin(x) - x * np.cos(x))
    denom = x**3
    
    # temporarily ignore divide-by-zero and invalid-value warnings
    with np.errstate(divide='ignore', invalid='ignore'):
        W_full = numer / denom
    
    # now override exactly the entries where x==0
    return np.where(x == 0,
                    1,        # value of W at x==0
                    W_full)   # the usual formula everywhere else

#find closest index to a target number in an array
def find_closest_index(targets, arr):
    closest_indices = np.abs(arr[:, None] - targets).argmin(axis=0)
    return closest_indices

#average total electron density
def ne_tot(z):
    OmegaB = 0.046
    return (1-Yp/2)*OmegaB/OmegaM * RhoCrit *(1+z)**3 / MProton

epsHe = (Yp/4) / (1-Yp/2)

#convert between dz and dt during MD:
def dt2dz(z):
    return -(1+z)*H(z)