from core.preamble import *
from core.my_units import *
import scipy
from scipy.interpolate import RegularGridInterpolator
from core.redshift_ordering import (
    redshift_axis_signature,
    redshift_axis_signatures,
)

import sys
import os

#parent directory
sys.path.insert(0, os.path.abspath('..'))

def read_qlf(filename):
    """Return luminosity and ``dPhi/dln(L_B)`` from a generated QLF table."""

    a = np.loadtxt(filename)
    LB = 10**a[:,0] * (erg/Second)           # convert ergs/sec -> L
    dPhi_dlogLB = a[:,4] / np.log(10.) / Mpc**3   # convert dPhi/d(log10 L) -> dPhi/d(ln L)
    return LB, dPhi_dlogLB

from pathlib import Path

# The bundled calculator output is available every Delta-z=0.2.  Using every
# supplied slice avoids inventing the strongly curved high-redshift evolution
# by interpolation between integer-redshift tables alone.
redshifts = np.round(np.arange(2.0, 6.0 + 0.1, 0.2), 1)

_data_dir = Path(__file__).resolve().parent / "qc"
filenames = [_data_dir / f"qlf_z{z:.1f}.txt" for z in redshifts]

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
if not np.all(all_LB == all_LB[0]):
    raise ValueError("all QLF tables must use the same luminosity grid")
qlf_table_redshift_signatures = redshift_axis_signatures(
    redshifts,
    convention="latest_first",
    luminosity_grid=all_LB,
    luminosity_function=all_dPhi,
)

# Define the grid points
LB_points = (redshifts, all_LB[0])
dPhi_interpolator = RegularGridInterpolator(
    LB_points,
    all_dPhi,
    bounds_error=True,
)

# Reference luminosities used to fit the faint- and bright-end tails.
Lpow0 = 10**8
Lpow1 = 10**13

def find_exponents(Lvals, Phivals):
    # Reference luminosities used to fit the faint- and bright-end tails.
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

z_vals = redshifts
qlf_slope_redshift_signatures = redshift_axis_signatures(
    z_vals,
    convention="latest_first",
    faint_end_slope=alphas,
    bright_end_slope=betas,
)

interp_alpha = interp1d(z_vals, alphas,
                        kind='linear',
                        bounds_error=True)

interp_beta  = interp1d(z_vals, betas,
                        kind='linear',
                        bounds_error=True)


Lmin, Lmax = all_LB[0][0], all_LB[0][-1]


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

    z_coordinate = None
    if Z.ndim == 1:
        z_coordinate = Z
    elif Z.ndim >= 2 and np.all(Z == Z[:, [0]]):
        z_coordinate = Z[:, 0]
    if z_coordinate is not None:
        redshift_axis_signatures(
            z_coordinate,
            redshift_mesh=Z,
            luminosity_mesh=L,
            phi_at_Lmin=phi_Lmin,
            phi_at_Lmax=phi_Lmax,
            below_range_mask=low,
            above_range_mask=high,
            within_range_mask=within,
        )

    # Allocate output — initialise with zeros so every cell is valid
    phi = np.zeros_like(L, dtype=float)

    # 1. below Lmin: broadcast first, mask afterwards
    if np.any(low):
        alpha = interp_alpha(Z)                 # same (n_z, n_L) shape
        phi_low = phi_Lmin * (L / Lmin) ** alpha
        if z_coordinate is not None:
            redshift_axis_signatures(
                z_coordinate,
                faint_end_slope=alpha,
                faint_end_phi=phi_low,
            )
        phi[low] = phi_low[low]

    # 2. above Lmax
    if np.any(high):
        beta = interp_beta(Z)
        phi_high = phi_Lmax * (L / Lmax) ** beta
        if z_coordinate is not None:
            redshift_axis_signatures(
                z_coordinate,
                bright_end_slope=beta,
                bright_end_phi=phi_high,
            )
        phi[high] = phi_high[high]

    # 3. inside the tabulated range
    if np.any(within):
        phi[within] = dPhi_interpolator((Z[within], L[within]))

    if z_coordinate is not None:
        redshift_axis_signature(
            phi,
            z_coordinate,
            axis=0,
            name="dndlogL output",
        )

    return phi
