from core.preamble import *
from core.my_units import *
import scipy
from scipy.interpolate import RegularGridInterpolator

import sys
import os

#parent directory
sys.path.insert(0, os.path.abspath('..'))

def read_qlf(filename):
    """Returns pair of 1-d numpy arrays (L_B/Lsol, dPhi/d(log L_B)."""

    a = np.loadtxt(filename)
    LB = 10**a[:,0] * (erg/Second)           # convert ergs/sec -> L
    dPhi_dlogLB = a[:,4] / np.log(10.) / Mpc**3   # convert dPhi/d(log10 L) -> dPhi/d(ln L)
    return LB, dPhi_dlogLB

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

# These parameters are just used to fit the low-V and high-V
# tails to power laws (see below)
Lpow0 = 10**8
Lpow1 = 10**13

def find_exponents(Lvals, Phivals):
    # These parameters are just used to fit the low-V and high-V
    # tails to power laws (see below)
    Lpow0 = 10**7 * L_sun
    Lpow1 = 10**16 * L_sun

    is_sorted = np.all(Lvals[:-1] < Lvals[1:])
    assert is_sorted

    Lmin, Lmax = Lvals[0], Lvals[-1]

    #print(f'{Lmin=} {Lpow0=} {Lpow1=} {Lmax=}')
    assert Lmin < Lpow0 < Lpow1 < Lmax 

    # Power law fits
    i0 = np.searchsorted(Lvals, Lpow0)
    i1 = np.searchsorted(Lvals, Lpow1)-1
    assert 0 < i0 < i1 < len(Lvals)

    alpha = (np.log(Phivals[i0]) - np.log(Phivals[0])) / (np.log(Lvals[i0]) - np.log(Lvals[0]))
    beta = (np.log(Phivals[-1]) - np.log(Phivals[i1])) / (np.log(Lvals[-1]) - np.log(Lvals[i1]))
    #print(f'{alpha=}')
    #print(f'{beta=}')

    #assert alpha > -2    # nontrivial check! ensures that int V N(V) converges on low end
    #assert beta < -2     # nontrivial check! ensures that int V N(V) converges on high end

    return alpha, beta

alphas = []
betas = []

for i, Lb in enumerate(all_LB):
    alpha, beta = find_exponents(all_LB[i], all_dPhi[i])
    alphas.append(alpha)
    betas.append(beta)

alphas = np.array(alphas)
betas = np.array(betas)

z_vals = np.array([2, 3, 4, 5, 6])

interp_alpha = interp1d(z_vals, alphas,
                        kind='linear',
                        bounds_error=False,       # don’t crash outside the z‐range
                        fill_value='extrapolate') # linearly extrapolate beyond

interp_beta  = interp1d(z_vals, betas,
                        kind='linear',
                        bounds_error=False,
                        fill_value='extrapolate')


Lmin, Lmax = all_LB[1][0], all_LB[1][-1]


def dndlogL(zvals, Lvals):
    """
    Deterministic φ(L, z) covering three regimes:
      L < Lmin : power-law with slope α(z)
      Lmin ≤ L ≤ Lmax : 2-D interpolation
      L > Lmax : power-law with slope β(z)
    """
    zvals = np.atleast_1d(zvals).astype(float)
    Lvals = np.atleast_1d(Lvals).astype(float)

    if zvals.ndim == 1 and Lvals.ndim == 1:          # two 1-D vectors
        Z, L = np.meshgrid(zvals, Lvals, indexing='ij')
    else:                                            # already 2-D (or higher)
        Z, L = np.broadcast_arrays(zvals, Lvals)

    # Interpolated φ at the luminosity bounds (n_z, 1) → broadcast later
    phi_Lmin = dPhi_interpolator((Z[:, 0], Lmin))[:, None]
    phi_Lmax = dPhi_interpolator((Z[:, 0], Lmax))[:, None]

    # Masks
    low    = L <  Lmin
    high   = L >  Lmax
    within = ~(low | high)

    # Allocate output — initialise with zeros so every cell is valid
    phi = np.zeros_like(L, dtype=float)

    # 1. below Lmin: broadcast first, mask afterwards
    if np.any(low):
        alpha = interp_alpha(Z)                 # same (n_z, n_L) shape
        phi_low = phi_Lmin * (L / Lmin) ** alpha
        phi[low] = phi_low[low]

    # 2. above Lmax
    if np.any(high):
        beta = interp_beta(Z)
        phi_high = phi_Lmax * (L / Lmax) ** beta
        phi[high] = phi_high[high]

    # 3. inside the tabulated range
    if np.any(within):
        phi[within] = dPhi_interpolator((Z[within], L[within]))

    return phi