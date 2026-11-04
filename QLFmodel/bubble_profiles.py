"""Bubble profiles in the natural-unit convention of ``core.my_units``.

Lengths are comoving, wavenumbers are inverse comoving lengths, volumes are
length cubed, and profile values and windows are dimensionless.
"""
import numpy as np
from scipy.integrate import simpson
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import expit
from core.my_units import CentiMeter, Mpc, nHe
from core.redshift_ordering import redshift_axis_signature

# He II photoionization cross-section at the 54.4 eV threshold: the hydrogenic
# 6.30e-18 cm^2 / Z^2 (Verner et al. 1996 give 1.58e-18 cm^2).
SIGMA_HEII_THRESHOLD_CM2 = 1.58e-18

# Comoving mean free path at threshold at z=3, for helium that is entirely He II
# at the mean density: 1 / (n_He,comoving sigma (1+z)^2).
LAMBDA0_Z3 = 1.0 / (nHe * SIGMA_HEII_THRESHOLD_CM2 * CentiMeter**2 * 16.0)


def lambda0(z):
    z = np.asarray(z, dtype=float)
    result = LAMBDA0_Z3 * (4.0 / (1.0 + z)) ** 2
    if z.ndim <= 1:
        redshift_axis_signature(
            np.atleast_1d(result),
            np.atleast_1d(z),
            name="lambda0 output",
        )
    return result


def lambda_half(z, alpha=1.7):
    result = lambda0(z) * 2.0 ** (3.0 / alpha)
    z_array = np.asarray(z, dtype=float)
    if z_array.ndim <= 1:
        redshift_axis_signature(
            np.atleast_1d(result),
            np.atleast_1d(z_array),
            name="lambda_half output",
        )
    return result


def xb_tanh(r, r_t, delta_r):
    # (1 - tanh u)/2 = 1/(1 + exp(2u)), written to keep relative precision in
    # the exponential tail of diffuse (R_t < 0) profiles.
    return expit(-2.0 * (np.asarray(r) - r_t) / delta_r)


def spherical_sinc(x):
    x = np.asarray(x, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.sin(x) / x
    return np.where(np.abs(x) < 1.0e-12, 1.0, ratio)


def effective_volume(r_eff):
    return 4.0 * np.pi * r_eff**3 / 3.0


def profile_rmax(r_t, delta_r, r_eff):
    scale = max(abs(r_t), delta_r, r_eff)
    return max(r_t + 20.0 * delta_r, 8.0 * scale, 20.0 * delta_r)


def _odd_at_least(n_value):
    n_value = max(3, int(np.ceil(n_value)))
    return n_value if n_value % 2 == 1 else n_value + 1


def adaptive_window_n_r(
    r_t,
    delta_r,
    r_eff,
    karray,
    n_r_min=2048,
    points_per_transition=12,
    points_per_oscillation=24,
    max_n_r=65537,
):
    r_max = profile_rmax(r_t, delta_r, r_eff)
    k = np.atleast_1d(np.asarray(karray, dtype=float))
    k_max = float(np.max(np.abs(k))) if k.size else 0.0

    dr_targets = []
    if delta_r > 0.0:
        dr_targets.append(delta_r / max(points_per_transition, 1))
    if k_max > 0.0:
        wavelength = 2.0 * np.pi / k_max
        dr_targets.append(wavelength / max(points_per_oscillation, 1))

    if dr_targets:
        dr_target = min(dr_targets)
        n_required = int(np.ceil(r_max / dr_target)) + 1
    else:
        n_required = n_r_min

    return _odd_at_least(min(max(n_r_min, n_required), max_n_r))


def tanh_volume(r_t, delta_r, r_eff_guess=None, n_r=2048):
    if r_eff_guess is None:
        r_eff_guess = max(abs(r_t), delta_r)

    r = np.linspace(0.0, profile_rmax(r_t, delta_r, r_eff_guess), n_r)
    profile = xb_tanh(r, r_t, delta_r)
    return 4.0 * np.pi * simpson(r**2 * profile, x=r)


def rt_from_reff(r_eff, delta_r, n_r=2048):
    target = effective_volume(r_eff)

    def residual(r_t):
        return tanh_volume(
            r_t,
            delta_r,
            r_eff_guess=r_eff,
            n_r=n_r,
        ) - target

    lower = -4.0 * max(r_eff, delta_r, Mpc)
    upper = max(r_eff + 8.0 * delta_r, 4.0 * delta_r, Mpc)

    while residual(lower) > 0.0:
        lower *= 2.0
    while residual(upper) < 0.0:
        upper *= 2.0

    return brentq(residual, lower, upper, xtol=2e-12 * Mpc)


def tanh_window(
    karray,
    r_eff,
    z,
    alpha=1.7,
    n_r=2048,
    adaptive=True,
    points_per_transition=12,
    points_per_oscillation=24,
    max_n_r=65537,
):
    delta_r = lambda_half(z, alpha)
    r_t = rt_from_reff(r_eff, delta_r, n_r=n_r)
    if adaptive:
        n_window = adaptive_window_n_r(
            r_t,
            delta_r,
            r_eff,
            karray,
            n_r_min=n_r,
            points_per_transition=points_per_transition,
            points_per_oscillation=points_per_oscillation,
            max_n_r=max_n_r,
        )
    else:
        n_window = _odd_at_least(n_r)

    r = np.linspace(0.0, profile_rmax(r_t, delta_r, r_eff), n_window)
    profile = xb_tanh(r, r_t, delta_r)
    v_eff = effective_volume(r_eff)

    k = np.atleast_1d(np.asarray(karray, dtype=float))
    integrand = r[:, None] ** 2 * profile[:, None] * spherical_sinc(r[:, None] * k[None, :])
    window = 4.0 * np.pi / v_eff * simpson(integrand, x=r, axis=0)

    if np.ndim(karray) == 0:
        return window[0]
    return window


def tanh_window_interpolated(
    karray,
    r_eff,
    z,
    alpha=1.7,
    n_r=2048,
    n_interp=128,
    adaptive=True,
    points_per_transition=12,
    points_per_oscillation=24,
    max_n_r=65537,
):
    """Tanh windows for many effective radii at one redshift.

    Interpolating the window itself in R would undersample its oscillations
    in R for large bubbles at high k.  Instead, only the smooth profile
    midpoint is interpolated (R_t - R_eff, splined in ln R_eff from
    ``n_interp`` exact solutions), and every window is integrated directly on
    one shared radial grid that resolves both the transition width and the
    shortest requested wavelength.  Each window is divided by its own
    numerically integrated profile volume, so W(k=0) = 1 exactly.
    """
    k = np.atleast_1d(np.asarray(karray, dtype=float))
    scalar_radius = np.ndim(r_eff) == 0
    r_eff = np.atleast_1d(np.asarray(r_eff, dtype=float))

    windows = np.ones((r_eff.size, k.size), dtype=float)
    positive = r_eff > 0.0
    if not np.any(positive):
        return windows[0] if scalar_radius else windows

    delta_r = float(lambda_half(z, alpha))
    r_positive = r_eff[positive]
    r_min = r_positive.min()
    r_max = r_positive.max()
    n_nodes = max(int(n_interp), 16)
    if r_positive.size <= n_nodes or np.isclose(r_min / Mpc, r_max / Mpc):
        r_t = np.array([rt_from_reff(r, delta_r, n_r=n_r) for r in r_positive])
    else:
        nodes = np.geomspace(r_min, r_max, n_nodes)
        offsets = np.array([rt_from_reff(r, delta_r, n_r=n_r) - r for r in nodes])
        r_t = r_positive + CubicSpline(np.log(nodes), offsets)(np.log(r_positive))

    # The profile falls as exp(-2(r-R_t)/DeltaR); 25 widths leave < e^-50.
    r_outer = max(float(r_t.max()), 0.0) + 25.0 * delta_r
    if adaptive:
        spacing = delta_r / max(points_per_transition, 1)
        k_max = float(np.max(np.abs(k)))
        if k_max > 0:
            spacing = min(spacing, 2.0 * np.pi / k_max / max(points_per_oscillation, 1))
        n_grid = _odd_at_least(min(r_outer / spacing + 1, max_n_r))
    else:
        n_grid = _odd_at_least(n_r)
    r = np.linspace(0.0, r_outer, n_grid)
    simpson_weights = np.ones(n_grid)
    simpson_weights[1:-1:2] = 4.0
    simpson_weights[2:-1:2] = 2.0
    simpson_weights *= (r[1] - r[0]) / 3.0

    radial_weights = simpson_weights * r**2
    profiles = xb_tanh(r[np.newaxis, :], r_t[:, np.newaxis], delta_r)
    volumes = profiles @ radial_weights
    windows[positive] = (
        (profiles * radial_weights) @ spherical_sinc(r[:, np.newaxis] * k[np.newaxis, :])
    ) / volumes[:, np.newaxis]

    if scalar_radius:
        return windows[0]
    return windows
