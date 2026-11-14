"""Galaxy forecast inputs taken directly from their survey-model sources.

Densities returned here are comoving, without residual powers of little h,
and expressed in the project's natural units: multiply by ``Mpc**3`` to
obtain numerical values in physical ``Mpc**-3``.  The galaxy biases describe
the source samples' large-scale clustering; they are distinct from any
scale-dependent galaxy kernel computed by the halo model.
"""

import numpy as np

from core.cosmology import LITTLE_H
from core.my_units import Mpc


# Both surveys forecast over the same redshifts. The Rubin dropout samples
# carry no galaxies below z~2.5, and the first bubble-model redshift node above
# 2.5 is 2.557, so the shared range starts at z=2.6.
FORECAST_REDSHIFT_RANGE = (2.6, 5.0)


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


RUBIN_SOURCE = {
    "citation": "Wilson & White (2019), arXiv:1904.13378, Table 5 and Section 3.4",
    "url": "https://arxiv.org/pdf/1904.13378#page=32",
    "selection": "Photometric BX, u-, g-, and r-dropout samples",
    "redshift_range": (2.0, 5.0),
    "tabulated_density_unit": "h^3 Mpc^-3",
    "interpolation": "Linear in density and bias between approximate z=2,3,4,5 sample nodes",
    "caveat": (
        "Idealized high-redshift samples with different magnitude and color cuts, "
        "not a single observed Rubin catalog. The source does not give the BX "
        "photometric bias: b_g(2)=2.277410548513136 is an assumed endpoint. "
        "The stellar-mass-selected HOD is density matched, not calibrated to UV "
        "selection. Photometric-redshift scatter and interlopers are omitted."
    ),
}
RUBIN_REDSHIFTS = (2.0, 3.0, 4.0, 5.0)
RUBIN_LOG10_NGAL_H3 = (-2.06, -3.15, -2.45, -3.00)
RUBIN_BIAS = (2.277410548513136, 4.0, 3.2, 5.4)


RUBIN_LSST_SOURCE = {
    "citation": ("Crenshaw et al. (2025), arXiv:2503.06016, Sec. IV and Table 3; "
                 "lbg_tools v1.7.0, https://github.com/jfcrenshaw/lbg_tools"),
    "url": "https://arxiv.org/abs/2503.06016",
    "selection": ("LSST Year-10 u-, g- and r-dropout Lyman-break galaxies in the "
                  "deepest 75% of the wide-fast-deep footprint"),
    "redshift_range": (2.5, 5.0),
    "fsky": 0.32,
    "tabulated_density_unit": "1e-4 Mpc^-3",
    "construction": (
        "lbg_tools TomographicBin n(z) per dropout band, with the Year-10 cuts of "
        "Crenshaw Eq. 21 and median detection-band depths; each band normalized "
        "to its Table 3 WFD density, summed, divided by dV/dz in the project "
        "cosmology, and sampled every 0.25 in redshift"
    ),
    "interpolation": "Linear in density between nodes; bias from the density-matched HOD",
    "caveat": (
        "Low-redshift interlopers are omitted. Overlapping dropout samples are "
        "summed, which can double count near z=3.3 and 4.5. The tabulated bias "
        "is the HOD large-scale bias at each node and is diagnostic only; it "
        "rises at the incomplete window edges. Photo-z scatter is set separately."
    ),
}
RUBIN_LSST_REDSHIFTS = (2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0, 4.25, 4.5, 4.75, 5.0)
RUBIN_LSST_NGAL_1E4 = (0.330, 1.12, 5.27, 4.47, 9.40, 6.05, 3.90, 1.65, 0.399, 0.375, 0.194)
RUBIN_LSST_HOD_BIAS = (4.39, 4.08, 3.54, 3.75, 3.54, 3.87, 4.23, 4.87, 5.89, 6.10, 6.68)


def rubin_lsst_source_inputs():
    """Return the Crenshaw et al. Year-10 dropout nodes in natural units.

    Densities are tabulated in physical-h comoving 1e-4 Mpc^-3 (no little h).
    The bias column reproduces the density-matched HOD and is not an input
    to forecasts that use the HOD kernel on all scales.
    """
    return (np.asarray(RUBIN_LSST_REDSHIFTS, dtype=float),
            np.asarray(RUBIN_LSST_NGAL_1E4) * 1e-4 / Mpc**3,
            np.asarray(RUBIN_LSST_HOD_BIAS, dtype=float))


def megamapper_source_inputs():
    """Return fresh ``(z, ngal, bg)`` arrays from Chen et al. Table 1.

    ``ngal`` includes the conversion from the table's ``h^3 Mpc^-3`` to
    physical comoving density. Interpolation belongs to the survey object.
    """

    redshifts = np.asarray(MEGAMAPPER_REDSHIFTS, dtype=float)
    ngal = np.asarray(MEGAMAPPER_NGAL_MILLI_H3) * 1e-3 * LITTLE_H**3 / Mpc**3
    bias = np.asarray(MEGAMAPPER_BIAS, dtype=float)
    return redshifts, ngal, bias


def rubin_source_inputs():
    """Return fresh Wilson--White photometric sample nodes in natural units.

    Table 5 densities are in h^3 Mpc^-3; apply little h exactly once.
    GalaxySurvey performs linear interpolation and rejects extrapolation.
    The BX bias at z=2 is an explicit assumption, not a tabulated measurement.
    """
    return (np.asarray(RUBIN_REDSHIFTS, dtype=float),
            10.0**np.asarray(RUBIN_LOG10_NGAL_H3)*LITTLE_H**3/Mpc**3,
            np.asarray(RUBIN_BIAS, dtype=float))
