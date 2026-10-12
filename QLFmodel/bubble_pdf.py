import csv
import numpy as np
import scipy.special
import scipy.integrate
import scipy.interpolate
import matplotlib.pyplot as plt
from core.my_units import *
from core.redshift_ordering import redshift_axis_signatures


# The FFT method below represents single-bubble volumes up to dV*nV and
# per-halo totals up to 2*dV*nV (the zero-padded period).  Bubble volume
# beyond dV*nV is folded into the last bins, and totals beyond the period
# alias onto small volumes.  The grid is therefore chosen from each table's
# own volume moments, and every PDF is validated after it is computed.
GRID_TAIL_TOLERANCE = 1.0e-4   # single-bubble volume allowed beyond dV*nV
# Bubbles larger than 250 Mpc have |W(kR)| < 0.005 at every scale with CMB
# support (k > 0.13/Mpc), so the grid never needs to extend beyond them.  When
# the bin budget is tight, the grid may stop at 100 Mpc instead: the excess
# volume is folded (volume-conservingly) into bubbles >= 79 Mpc in radius,
# whose windows are still below 0.03 at those scales.
LARGE_BUBBLE_VOLUME = (4 * np.pi / 3) * 250.0**3
FOLDABLE_BUBBLE_VOLUME = (4 * np.pi / 3) * 100.0**3
GRID_TOTAL_SPREAD = 12.0       # per-halo totals must fit below mean + 12 sigma
GRID_LOW_VOLUME_FRACTION = 0.01
GRID_MIN_NV = 4096
GRID_MAX_NV = 2**23
TRUNCATION_TOLERANCE = 1.0e-3  # validated fraction of volume beyond dV*nV
ALIAS_TOLERANCE = 1.0e-6       # validated probability near the FFT period
MEAN_TOLERANCE = 1.0e-3        # validated relative error of the mean volume


def volume_moments(rows):
    """Volume statistics of one redshift block of a bubble-distribution table.

    Returns the mean total volume per halo, sqrt of its compound-Poisson
    variance, the single-bubble volume above which only GRID_TAIL_TOLERANCE of
    the bubble volume remains, and the volume below which the smallest
    GRID_LOW_VOLUME_FRACTION of the bubble volume lies (all in Mpc^3).
    """
    radius, count = rows[:, 5], rows[:, 6]
    volume = (4 * np.pi / 3) * radius**3
    dlnV = np.log(volume[1] / volume[0])
    content = volume * count * volume * dlnV          # V N(V) dV per bin
    mean = float(np.sum(content))
    if not mean > 0:
        return 0.0, 0.0, float(volume[0]), float(volume[0])
    # Volume beyond LARGE_BUBBLE_VOLUME is folded below it, so it adds at most
    # that size per bubble to the variance of the per-halo total.
    spread = float(np.sqrt(np.sum(np.minimum(volume, LARGE_BUBBLE_VOLUME) * content)))
    above = np.cumsum(content[::-1])[::-1] - content  # volume above each bin
    tail_index = int(np.argmax(above <= GRID_TAIL_TOLERANCE * mean))
    below = np.cumsum(content)
    low_index = int(np.argmax(below >= GRID_LOW_VOLUME_FRACTION * mean))
    tail_volume = min(float(volume[tail_index]), LARGE_BUBBLE_VOLUME)
    return mean, spread, tail_volume, float(volume[low_index])


def volume_fraction_above(rows, volume_limit):
    """Fraction of a block's bubble volume in single bubbles larger than volume_limit."""
    radius, count = rows[:, 5], rows[:, 6]
    volume = (4 * np.pi / 3) * radius**3
    content = volume * count * volume
    total = float(np.sum(content))
    return float(np.sum(content[volume > volume_limit]) / total) if total > 0 else 0.0


def choose_volume_grid(blocks):
    """Return a fine volume grid (dV, nV) for every redshift block of a table.

    ``dV`` is the numeric bin width in Mpc^3; ``nV`` is the dimensionless
    number of populated bins.

    The populated range must contain the single-bubble tail and the bulk of
    the per-halo total.  The bin width resolves either the smallest bubbles
    that carry volume or, when many bubbles add up, the width of the total.
    """
    totals, tails, widths, coarsest = [], [], [], []
    for rows in blocks:
        mean, spread, tail_volume, low_volume = volume_moments(rows)
        if mean <= 0:
            continue
        totals.append(mean + GRID_TOTAL_SPREAD * spread)
        tails.append(tail_volume)
        widths.append(max(low_volume / 20.0, spread / 1000.0))
        coarsest.append(max(low_volume, spread / 100.0))
    if not totals:
        return 1.0, GRID_MIN_NV
    # Per-halo totals must always fit (otherwise the FFT aliases).  Single
    # bubbles should reach their 1e-4 tail, but the grid may stop at
    # FOLDABLE_BUBBLE_VOLUME when the strict bin width allows no more.
    core = max(totals)
    width = min(widths)
    top = max(core, max(tails))
    if top / width > GRID_MAX_NV:
        width_limited = max(core, GRID_MAX_NV * width)
        # Below the folding radius, accept the bin-limited grid only if the
        # bubble volume beyond it is negligible (bubble_PDF still validates).
        if max(volume_fraction_above(rows, width_limited) for rows in blocks) <= 0.5 * TRUNCATION_TOLERANCE:
            top = width_limited
        else:
            top = max(core, min(top, max(FOLDABLE_BUBBLE_VOLUME, width_limited)))
    nV = int(2 ** np.ceil(np.log2(top / width)))
    if nV > GRID_MAX_NV:
        # The largest grid may still be adequate: its bins must stay below the
        # volume quantile holding the smallest 1% of the bubble volume (or 1%
        # of the spread of the per-halo total).
        if top / GRID_MAX_NV > min(coarsest):
            raise ValueError(
                f"bubble table needs bins of {min(coarsest):.3g} Mpc^3 up to "
                f"{top:.3g} Mpc^3, beyond the supported {GRID_MAX_NV} bins"
            )
        nV = GRID_MAX_NV
    nV = max(nV, GRID_MIN_NV)
    return top / nV, nV


def coarse_volume_groups(nfft, bins_per_decade=400):
    """Start indices of logarithmic groups of the fine FFT volume cells.

    Cells below 1/(ratio-1) stay individual; above it, each group spans a
    constant volume ratio.  Cell 0 (zero volume) is always its own group.
    """
    ratio = 10.0 ** (1.0 / bins_per_decade)
    switch = min(int(np.ceil(1.0 / (ratio - 1.0))), nfft)
    starts = list(range(switch))
    start = switch
    while start < nfft:
        starts.append(start)
        start = max(start + 1, int(np.ceil(start * ratio)))
    return np.asarray(starts)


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


def bubble_PDF(rows, dV, nV, nfft=None, regulate=True, verbose=False, validate=True):
    """Compute the probability density of total bubble volume in a halo.

    ``rows`` is one redshift block of a bubble-distribution table. Column 5
    contains bubble radii in numeric Mpc, in increasing order; column 6
    contains N_b(V), the number of bubbles per halo per unit volume in
    numeric Mpc^-3. The preceding columns contain the table's model metadata.

    ``dV`` is the numeric volume-bin width in Mpc^3. ``nV`` is the number of
    populated bins and ``nfft`` is the number of FFT bins, including padding;
    both are dimensionless counts. By default, ``nfft`` is twice ``nV``.

    The calculation approximates the continuous bubble distribution by
    counts at volumes that are integer multiples of ``dV``, preserving the
    volume assigned to the bins. It then uses FFTs to obtain the distribution
    of the summed bubble volume. Finer bins and a larger FFT volume range
    control the discretization and finite-range approximations. The existing
    truncation, aliasing and mean-volume checks apply when ``validate=True``.

    Return ``(V, P)``: two arrays of length ``nfft``, containing total-volume
    coordinates and their probability densities. These outputs use project
    units: divide ``V`` by ``Mpc**3`` for numeric Mpc^3, and multiply ``P`` by
    ``Mpc**3`` for numeric Mpc^-3.
    """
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

    # Tabulate the cumulative volume integral on the coordinate t = log(V).

    # tvec gives the log-volume samples for cumulative quadrature.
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

    total_volume = float(np.sum(Vtot))
    if (validate and total_volume > 0 and Vtot[-1] > TRUNCATION_TOLERANCE * total_volume
            and dV * nV < FOLDABLE_BUBBLE_VOLUME):
        raise ValueError(
            f"{Vtot[-1]/total_volume:.3g} of the bubble volume lies beyond the populated "
            f"grid dV*nV={dV*nV:g} Mpc^3; increase the volume grid"
        )

    if regulate:
        
        # Distribute the last populated bin's volume equally across the upper
        # nV//2 bins, preserving total volume. This smooths the high-volume
        # spike caused by folding the single-bubble tail into the last bin.
        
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

    if validate and total_volume > 0:
        # Totals beyond the FFT period wrap onto small volumes.  Probability
        # near the top of the period, or a mean that disagrees with the
        # quantized volume, signals that wrap-around.
        near_period = V >= 0.9 * nfft * dV
        alias_mass = float(np.sum(P[near_period]) * dV)
        mean_error = abs(float(np.sum(P * V) * dV) - total_volume) / total_volume
        if alias_mass > ALIAS_TOLERANCE or mean_error > MEAN_TOLERANCE:
            raise ValueError(
                f"bubble PDF aliased (probability near period {alias_mass:.3g}, "
                f"mean error {mean_error:.3g}) for FFT period {nfft*dV:g} Mpc^3; "
                "increase the volume grid"
            )

    if verbose:
        # Check that P(V) is correctly normalized to be a probability distribution
        print(f'\n{dV * np.sum(P) = }')
        print(f'{np.min(P)=}')
        print(f'{np.max(P)=}')

    return V*Mpc**3, P/Mpc**3



def extract_bubble_pdf(filename, dV=None, nV=None, nfft=None, regulate=True, verbose=False,
                       bins_per_decade=400):
    """Return (M_e, z, C, x_HeIII, V_edges, V_values, P) for a bubble table.

    ``dV`` is the numeric bin width in Mpc^3 and ``nV`` is the dimensionless
    number of populated bins in the fine FFT grid. By default, both are
    chosen from the table by :func:`choose_volume_grid`. Every PDF is
    validated against truncation and aliasing.  The fine PDF is then summed
    into logarithmic volume bins shared by all redshifts: ``V_edges`` are the
    bin edges, ``V_values[z, bin]`` the probability-weighted mean volume in each
    bin (so the volume moment is exact), and ``P[z, bin]`` the probability
    density.  Bin 0 holds exactly zero volume (halos without a bubble).
    """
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

    if (dV is None) != (nV is None):
        raise ValueError("specify both dV and nV, or neither for an automatic grid")
    if dV is None:
        dV, nV = choose_volume_grid(
            [block for block, x in zip(z_split, x_HeIII) if x < 1.0]
        )
    if nfft is None:
        nfft = 2 * nV

    starts = coarse_volume_groups(nfft, bins_per_decade)
    stops = np.append(starts[1:], nfft)
    edges_in_cells = np.append(starts - 0.5, nfft - 0.5)
    edges_in_cells[0] = 0.0
    V_edges = dV * edges_in_cells * Mpc**3
    nominal = dV * 0.5 * (starts + stops - 1) * Mpc**3
    widths = np.diff(V_edges)

    V_list = []
    P_list = []
    for i, block in enumerate(z_split):
        if verbose:
            print(f"start z={z_list[i]}")
        if x_HeIII[i] == 1.0:
            # Completed helium reionization is homogeneous. There is no
            # finite-bubble fluctuation density; retain the row and volume
            # grid while representing that density by zeros.
            V_list.append(nominal.copy())
            P_list.append(np.zeros_like(nominal))
            continue
        V, P = bubble_PDF(block, dV=dV, nV=nV, nfft=nfft, regulate=regulate, verbose=verbose)
        probability = P * dV * Mpc**3
        group_probability = np.add.reduceat(probability, starts)
        group_volume = np.add.reduceat(probability * V, starts)
        mean_volume = np.divide(group_volume, group_probability,
                                out=nominal.copy(), where=group_probability > 0)
        V_list.append(mean_volume)
        P_list.append(group_probability / widths)

    P_values = np.array(P_list)
    V_values = np.array(V_list)
    z_values = np.array(z_list)
    redshift_axis_signatures(
        z_values,
        convention="earliest_first",
        x_HeIII=np.asarray(x_HeIII),
        bubble_volumes=V_values,
        bubble_probability=P_values,
    )
    return M_e, z_values, C, np.array(x_HeIII), V_edges, V_values, P_values
