import csv
import numpy as np
import scipy.special
import scipy.integrate
import scipy.interpolate
import matplotlib.pyplot as plt
from core.my_units import *
from core.redshift_ordering import redshift_axis_signatures


def _cumulative_volume_interpolator(tvec, Gvec, Vmin, Vmax, alpha):
    """Return a monotone interpolator for the cumulative bubble volume G(V)."""

    tvec = np.asarray(tvec, dtype=float)
    Gvec = np.asarray(Gvec, dtype=float)
    if np.any(~np.isfinite(Gvec)) or np.any(Gvec <= 0.0):
        raise ValueError("The cumulative bubble volume must be finite and positive")
    if np.any(np.diff(Gvec) < 0.0):
        raise ValueError("The cumulative bubble volume returned by the ODE is not monotone")

    # Interpolating the auxiliary quantity g=G/V**(alpha+2) with an
    # unconstrained cubic spline can overshoot once G becomes nearly flat.  At
    # the million-bin resolution used by the paper notebook, that made many
    # adjacent cumulative differences spuriously negative.  PCHIP applied to
    # log(G) preserves the physical monotonicity of the cumulative integral.
    log_G_interp = scipy.interpolate.PchipInterpolator(tvec, np.log(Gvec), extrapolate=False)
    low_power = alpha + 2.0

    def G(V, check=True):
        values = np.asarray(V, dtype=float)
        if check:
            assert np.all(values >= 0.0)
            assert np.all(values <= 1.0001 * Vmax)

        result = np.zeros_like(values)
        low = (values > 0.0) & (values < Vmin)
        result[low] = Gvec[0] * (values[low] / Vmin) ** low_power
        tabulated = values >= Vmin
        result[tabulated] = np.exp(log_G_interp(np.log(np.minimum(values[tabulated], Vmax))))
        return result.item() if result.ndim == 0 else result

    return G


def bubble_PDF(rows, dV, nV, nfft=None, regulate=True, verbose=False):
    # These parameters are just used to fit the low-V and high-V
    # tails to power laws (see below)
    Vpow0 = 10.0
    Vpow1 = 10**6

    Rfile = rows[:,5]
    Nfile = rows[:,6]
    is_sorted = np.all(Rfile[:-1] < Rfile[1:])
    assert is_sorted
    
    Vfile = (4*np.pi/3) * Rfile**3
    Vmin, Vmax = Vfile[0], Vfile[-1]

    if verbose:
        print(f'{Vmin=} {Vpow0=} {Vpow1=} {Vmax=}')
    assert Vmin < Vpow0 < Vpow1 < Vmax

    # Power law fits
    i0 = np.searchsorted(Vfile, Vpow0)
    i1 = np.searchsorted(Vfile, Vpow1)-1
    assert 0 < i0 < i1 < len(Vfile)

    alpha = (np.log(Nfile[i0]) - np.log(Nfile[0])) / (np.log(Vfile[i0]) - np.log(Vfile[0]))
    beta = (np.log(Nfile[-1]) - np.log(Nfile[i1])) / (np.log(Vfile[-1]) - np.log(Vfile[i1]))
    if verbose:
        print(f'{alpha=}')
        print(f'{beta=}')

    assert alpha > -2    # nontrivial check! ensures that int V N(V) converges on low end
    assert beta < -2     # nontrivial check! ensures that int V N(V) converges on high end

    # We define f(V) = V^(-alpha) N_b(V).
    # Since f(V)->constant as V->0, we extend the definition of f(V) to V < Vmin, 
    # by defining f(V) = f(Vmin) for V < Vmin.

    # f_interp: interpolate (log V) -> (log f)
    logV, logN = np.log(Vfile), np.log(Nfile)
    f_interp = scipy.interpolate.InterpolatedUnivariateSpline(logV, logN - alpha*logV)

    # f(V) is defined for V >= 0 (not just V >= Vmin)
    def f(V, check=True):
        if check:
            assert np.all(V >= 0)
            assert np.all(V <= 1.0001*Vmax)
        V = np.maximum(V, Vmin)  # handle case V < Vmin
        return np.exp(f_interp(np.log(V)))

    # Nb(V) is defined for V > 0 (strict inequality)
    def Nb(V, check=True):
        if check:
            assert np.all(V > 0)   # strict inequality
            assert np.all(V <= 1.0001*Vmax)
        return V**alpha * f(V,check=False)
    
    def volume_integrand(logV):
        """Returns V^2 N_b(V). There is an extra power of V, since integration variable will be log(V)."""
        V = np.exp(logV)
        return V**(alpha+2) * f(V)

    Vbar = scipy.integrate.quad(volume_integrand, -np.infty, np.log(Vmax), epsrel=1.0e-3)[0]
    Vbar2 = scipy.integrate.quad(volume_integrand, -np.infty, np.log(Vmin), epsrel=1.0e-3)[0]
    Vbar3 = f(0) * Vmin**(alpha+2) / (alpha+2)   # should be equal to Vbar2

    if verbose:
        print(f'Mean volume: {Vbar}')
        print(f'Mean volume below Vmin of file (not negligible): {Vbar2}')
        print(f'Should be equal to previous line: {Vbar3}')

    # To compute G(V), we integrate an ODE with "time" t = log(V).

    # tvec = t-values where G will be computed by the ODE solver.
    tmin = np.log(Vmin)
    tmax = np.log(Vmax)
    tvec = np.linspace(tmin, tmax, 1000)

    # G is the cumulative integral of a non-negative function.  Building it
    # with a cumulative quadrature preserves that mathematical monotonicity.
    # The former default-tolerance ODE solve could undershoot in a nearly flat
    # tail (about 0.7 percent in the failing C=5 case), which is not roundoff.
    Gvec = Vbar2 + scipy.integrate.cumulative_trapezoid(
        volume_integrand(tvec), tvec, initial=0.0
    )

    # Check: G(Vmax) should agree with volume integral computed above with quad().
    if verbose:
        print(f'G(Vmax) = {Gvec[-1]}')
        print(f'This should be roughly equal to the mean volume {Vbar=} computed above.')

    # Interpolate the cumulative integral itself with a shape-preserving
    # interpolator.  G(V) must be monotone because its derivative is V*N_b(V)
    # and the bubble abundance is non-negative.
    G = _cumulative_volume_interpolator(tvec, Gvec, Vmin, Vmax, alpha)
    
    
    """
    Computes P(V) from N_b(V).

    Idea: "quantize" the bubble volume, by replacing N_b(V) by a sum of 
    delta functions at volumes which are integer multiples of (dV). We
    also truncate the bubble volume distribution so that (dV*nV) is the
    maximum allowed volume. Then the integrals which go from N_b(V) to P(V)
    can be efficiently computed with FFTs.
    
    This is an approximation, but should converge to the true P(V) in the 
    limit dV->0 and (dV*nV)->infty. See below for convergence experiments.

    The return value is a pair of arrays (Vvec, Pvec), where Vvec contains
    values of V, and Pvec contains corresponding values of P(V).
    
    In this notebook, N_b(V) is represented by the global variables Vmax, G). 
    If this code is incorporated elsewhere, you'll probably want a better way 
    of representing N_b(V).
    """

    if nfft is None:
        nfft = 2*nV   # overkill, but this function should be fast enough anyway

    if verbose:
        print(f'compute_P(): start! {dV=} {nV=} {nfft=}\n')
        print(f'Last populated bin will be at V={dV*nV:g}')
        print(f'Bin array will be zero-padded to V={dV*nfft:g} before taking FFT')

    assert nV >= 100
    assert nfft > nV
    
    # Define some V-bins.
    # The nominal center of the i-th bin is at i*dV (for i=0,...,nV-1).
    # The i-th bin goes from Vbin_edges[i] <= V < Vbin_edges[i+1].
    
    Vbin_centers = dV * np.arange(nV,dtype=float)
    Vbin_edges = dV * np.arange(nV+1,dtype=float) - (dV/2)

    # Special logic for first/last bins.
    #   Bin 0 = [0,0]                    not [-dV/2, dV/2]
    #   Bin 1 = [0,(3/2)dV]              not [dV/2, (3/2)dV]
    #   Last bin = [(nV-3/2)dV,Vmax]     not [(nV-3/2)dV, (nV-1/2)dV]
    
    Vbin_edges[0] = Vbin_edges[1] = 0 
    Vbin_edges[-1] = Vmax

    # Vtot = total bubble volume in each bin (length-nV array).
    #
    # To compute this efficiently, we difference the precomputed
    # antiderviative G(V) between bin edges, rather than doing
    # an integral for each bin. This procedure should ensure that
    # the total volume in all bins (np.sum(Vtot)) agrees with the
    # previously computed volume integral (Vbar) above.
    
    G_edges = G(Vbin_edges)
    Vtot = (G_edges[1:] - G_edges[:-1])

    # Shape-preserving interpolation is monotone analytically, but subtracting
    # adjacent, nearly equal floating-point values can still produce a tiny
    # negative zero-scale residue.  Reject anything larger than roundoff and
    # clip only those machine-precision residues.
    cumulative_scale = max(1.0, float(np.max(np.abs(G_edges))))
    monotonic_tolerance = 64.0 * np.finfo(float).eps * cumulative_scale
    if np.any(Vtot < -monotonic_tolerance):
        raise ValueError("Interpolated cumulative bubble volume is not monotone")
    Vtot[Vtot < 0.0] = 0.0

    if verbose:
        print(f'\nThis should agree with previously computed value of Vbar: {np.sum(Vtot)=}')
        print(f'First bin: total bubble volume = {Vtot[1]}')
        print(f'Last bin: total bubble volume = {Vtot[nV-1]}')
        
    if regulate:
        
        # Take bubble volume in the last bin, and divide it evenly between
        # the upper half of the bins. This regulates a delta function artifact
        # in P(V) at high V. It's easiest to explain with a plot, so please
        # refer to "An explanation of the 'regulate' parameter" at the end
        # of the notebook.
        
        m = nV//2
        v = Vtot[-1] / m
        Vtot[(nV-m):(nV-1)] += v
        Vtot[-1] = v

    assert Vtot[0] == 0.0
    assert np.all(Vtot >= 0.0)
    
    # "Effective" number of bubbles in each bin, treating all bubbles in the i-th
    # bin as having volume V=Vbin_centers[i]. Note that these are dimensionless bubble 
    # counts, not bubbles per unit volume (with units Mpc^{-3}).
    
    Neff = np.zeros(nfft)  # padded from length-nV to length-nfft
    Neff[1:nV] = Vtot[1:] / Vbin_centers[1:]
    
    # From this point on, we treat 'Neff' as a "quantization" of the
    # original distribution N_b(V), with quantized bubble volumes
    # given by the 'Vbin_centers' array. We've quantized the
    # distribution in such a way that total volume is preserved,
    # i.e. np.sum(Vbin_centers * Neff) agrees with the
    # previously computed volume integral (Vbar) above.
    
    if verbose:
        print(f'Should agree with previously computed Vbar: {np.sum(Vbin_centers*Neff[:nV])=}')
        print(f'\nFirst bin: number of bubbles = {Neff[1]}')
        print(f'Last bin: number of bubbles = {Neff[nV-1]}')
        
    # Compute:
    #
    #  I(mu) = int dV Nb(V) (e^{i mu V} - 1)
    #        ~ sum(Neff * (exp(1j * mu * Vbin_centers) - 1)
    #
    # This can be computed efficiently using an FFT as follows.
    # (Sorting out the sign and normalization conventions is nontrivial!)
    #
    # The FFT computes I(mu) at mu = {0, dmu, ..., (nfft-1)*dmu}
    # where dmu = 2*pi/(dV*nfft)
    
    I = np.fft.ifft(Neff, norm='forward')
    I -= I[0]   # accounts for "-1" in definition of I(mu)

    # Compute:
    #
    #   P(V) = int dmu exp(I(mu)) exp(-i*mu*V)
    #
    # The FFT computes P(V) at V = {0, dV, ..., (nfft-1)*dV}

    P = np.fft.fft(np.exp(I), norm='forward') / dV
    V = dV * np.arange(nfft, dtype=float)

    P = P.real            # roundoff error can produce small imaginary part
    P = np.maximum(P, 0)  # roundoff error can produce slightly negative values
    
    if verbose:
        # Check that P(V) is correctly normalized to be a probability distribution
        print(f'\n{dV * np.sum(P) = }')
        print(f'{np.min(P)=}')
        print(f'{np.max(P)=}')

    return V*Mpc**3, P/Mpc**3



def extract_bubble_pdf(filename, dV, nV, nfft=None, regulate=True, verbose=False):
    if verbose:
        print(f'Reading file')
    with open(filename) as f:
        rows = list(csv.reader(f))

    row_names = rows[0]
    if verbose:
        print(f'Row names: {row_names}')
    # ``xe`` is the legacy on-disk label for the HeIII fraction.
    assert row_names == ['tq', 'Me', 'zf', 'C', 'xe', 'bubble radius', 'N_b(V)']

    rows = np.array(rows[1:], dtype=float)
    if verbose:
        print(f'{rows.shape = }')

    M_e = rows[0, 1] * MSolar
    C = rows[0, 3]

    z_switch=[]
    z_list = []
    x_HeIII = []
    z_list.append(rows[0,2])
    x_HeIII.append(rows[0, 4])
    for i in range(len(rows)-1):
        if rows[i,2] != rows[i+1,2]:
            z_switch.append(i+1)
            z_list.append(rows[i+1,2])
            x_HeIII.append(rows[i + 1, 4])
        else:
            continue

    z_split = np.split(rows, z_switch)

    # Initialize lists to store V and P for each z_split
    V_list = []
    P_list = []

    # Loop through each z_split and call bubble_PDF function
    for i, z in enumerate(z_split):
        if verbose:
            print("start z={z}")
        if x_HeIII[i] == 1.0:
            # Completed helium reionization is homogeneous. There is no
            # finite-bubble fluctuation density; retain the row and volume
            # grid while representing that density by zeros.
            V = dV * np.arange(2*nV if nfft is None else nfft, dtype=float) * Mpc**3
            P = np.zeros_like(V)
        else:
            V, P = bubble_PDF(z, dV=dV, nV=nV, nfft=nfft, regulate=regulate, verbose=verbose)
        V_list.append(V)
        P_list.append(P)

    P_values = np.array(P_list)
    z_values = np.array(z_list)
    V_values = np.array(V_list[0])
    redshift_axis_signatures(
        z_values,
        convention="earliest_first",
        x_HeIII=np.asarray(x_HeIII),
        bubble_probability=P_values,
    )

    #return scipy.interpolate.RegularGridInterpolator((z_values, V_values), P_values, bounds_error=False, fill_value=0.0)
    return M_e, z_values, C, np.array(x_HeIII), V_values, P_values
