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
