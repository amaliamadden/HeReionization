"""Galaxy forecast inputs taken directly from their survey-model sources.

Densities returned here are comoving, without residual powers of little h,
and expressed in the project's natural units: multiply by ``Mpc**3`` to
obtain numerical values in physical ``Mpc**-3``.  The galaxy biases describe
the source samples' large-scale clustering; they are distinct from any
scale-dependent galaxy kernel computed by the halo model.
"""

from math import gamma

import numpy as np

from core.cosmology import LITTLE_H
from core.my_units import Mpc, arcmin


MEGAMAPPER_SOURCE = {
    "citation": "Chen et al., arXiv:1810.00911, Table 1 and Section 2.2",
    "url": "https://arxiv.org/pdf/1810.00911#page=6",
    "selection": "Idealized spectroscopic Lyman-break galaxies, m_UV < 24.5",
    "redshift_range": (2.0, 5.0),
    "tabulated_density_unit": "1e-3 h^3 Mpc^-3",
    "interpolation": "Linear interpolation of density and bias between source nodes",
    "caveat": (
        "A hypothetical, magnitude-limited, central-only HOD sample obtained by "
        "abundance matching UV luminosity functions; not a measured MegaMapper "
        "catalog or a model of spectroscopic completeness. No source nodes "
        "are supplied outside 2 <= z <= 5."
    ),
}

# Read from the middle pair of columns (m < 24.5) in Chen et al. Table 1.
MEGAMAPPER_REDSHIFTS = (2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0)
MEGAMAPPER_NGAL_MILLI_H3 = (3.1, 1.5, 0.60, 0.31, 0.16, 0.084, 0.040)
MEGAMAPPER_BIAS = (2.5, 3.2, 4.1, 4.9, 5.7, 6.5, 7.4)


LSST_Y10_SOURCE = {
    "citation": "LSST DESC SRD, arXiv:1809.01669, Appendices D1.1, F1, and F3",
    "url": "https://arxiv.org/pdf/1809.01669#page=54",
    "density_calibration_url": "https://arxiv.org/pdf/1809.01669#page=86",
    "redshift_calibration_url": "https://arxiv.org/pdf/1809.01669#page=89",
    "ksz_method_reference": "https://arxiv.org/pdf/1810.13423#page=17",
    "ksz_method_note": (
        "Smith et al. (2018), Section V and Table I, use the DESC Y10 gold "
        "sample with 48 arcmin^-2, mean redshift 1.1, and rounded bias 1.6. "
        "The functions here supply the redshift dependence from Smith's "
        "survey reference, rather than extrapolating that one snapshot."
    ),
    "selection": "Y10 photometric gold clustering sample, i < 25.3",
    "surface_density_arcmin2": 48.0,
    "z0": 0.28,
    "alpha": 0.90,
    "bias_amplitude": 0.95,
    "source_forecast_photoz_range": (0.2, 1.2),
    "empirical_redshift_comparison_max": 1.4,
    "caveat": (
        "The analytic high-redshift tail is an extrapolation: the DEEP2 "
        "comparison reaches z approximately 1.4, while the source's clustering "
        "forecast uses 0.2 <= photo-z <= 1.2. The 48 arcmin^-2 normalization "
        "already includes the source's 12 percent masking correction. Bias "
        "follows the intended 0.95/D(z) prescription with D(0)=1, rather than "
        "the different per-bin values used in the SRD v1 data vectors "
        "(Appendix D1.1, footnote 32)."
    ),
}

LSST_Y10_SURFACE_DENSITY_ARCMIN2 = 48.0
LSST_Y10_Z0 = 0.28
LSST_Y10_ALPHA = 0.90
LSST_Y10_BIAS_AMPLITUDE = 0.95


def megamapper_source_inputs():
    """Return fresh ``(z, ngal, bg)`` arrays from Chen et al. Table 1.

    ``ngal`` includes the conversion from the table's ``h^3 Mpc^-3`` to
    physical comoving density. Interpolation belongs to the survey object.
    """

    redshifts = np.asarray(MEGAMAPPER_REDSHIFTS, dtype=float)
    ngal = np.asarray(MEGAMAPPER_NGAL_MILLI_H3) * 1e-3 * LITTLE_H**3 / Mpc**3
    bias = np.asarray(MEGAMAPPER_BIAS, dtype=float)
    return redshifts, ngal, bias


def lsst_y10_redshift_pdf(z):
    """Return the DESC Y10 redshift PDF, normalized on ``0 <= z < infinity``.

    This is Eq. (5) of the DESC SRD with its analytic normalization supplied.
    The input may be a scalar or an array of finite, nonnegative redshifts.
    """

    redshifts = np.asarray(z, dtype=float)
    if np.any(~np.isfinite(redshifts)) or np.any(redshifts < 0):
        raise ValueError("LSST redshifts must be finite and nonnegative")
    alpha = LSST_Y10_ALPHA
    z0 = LSST_Y10_Z0
    normalization = alpha / (z0**3 * gamma(3.0 / alpha))
    return normalization * redshifts**2 * np.exp(-(redshifts / z0)**alpha)


def lsst_y10_source_inputs(z):
    """Return ``(ngal, bg)`` for finite, positive redshifts, preserving shape.

    Convert the angular selection to comoving density using
    ``ngal = (dN/dz/dOmega) H(z) / chi(z)**2``. The project's Hubble rate
    and comoving distance use natural units with c=1, so no additional speed
    of light or little-h conversion is needed. No survey-area factor enters
    this local number density. Applying the formula in the helium-era
    redshift range uses the explicitly documented high-z extrapolation.
    """

    redshifts = np.asarray(z, dtype=float)
    if np.any(~np.isfinite(redshifts)) or np.any(redshifts <= 0):
        raise ValueError("LSST source redshifts must be finite and positive")

    # Keep the table/PDF helpers usable without importing the numerical
    # cosmology stack, and avoid cycles during surveyclass initialization.
    from core.preamble import H, chi, growth_factor

    density_per_steradian = LSST_Y10_SURFACE_DENSITY_ARCMIN2 / arcmin**2
    ngal = density_per_steradian * lsst_y10_redshift_pdf(redshifts)
    ngal = ngal * H(redshifts) / chi(redshifts)**2
    bias = LSST_Y10_BIAS_AMPLITUDE / growth_factor(redshifts)
    return ngal, bias
