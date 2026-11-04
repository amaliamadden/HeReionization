"""Lagache radio shot noise at the flux cuts adopted by Hotinli et al.

Uses Lagache et al. (2020), Eqs. 2--3 and the fit tables distributed by
orphics.  Cross-frequency intensity spectra are converted to temperature
using one conversion factor for each frequency.  The 225/280 GHz radio
contribution is omitted, as in Hotinli et al. Appendix A.
"""
from functools import lru_cache
from pathlib import Path
import numpy as np
from core.my_units import GHz, Jansky, milliJansky, microKelvin, blackbody_dBdT
from core.cmb_foregrounds import (
    ForegroundCMB,
    foreground_covariance,
    minimum_variance_noise,
    PARAMETERS,
    radio_sed,
)

DATA = Path(__file__).parent / "cmb/hotinli_radio"
MODEL_FREQUENCIES = np.array([30.0, 44.0, 70.0, 100.0, 143.0, 217.0, 353.0, 545.0, 857.0])
FLUX_LIMITS_MJY = {
    "aso": {39.0: 10.0, 93.0: 7.0, 145.0: 10.0},
    "hd": {39.0: 2.0, 93.0: 1.0, 145.0: 1.0},
}


@lru_cache(maxsize=1)
def _fits():
    autos = np.loadtxt(DATA / "auto_fit_vals.dat", delimiter=",")
    cross = {}
    with (DATA / "Para_6degPol_XPS_Scut.dat").open() as handle:
        for line in handle:
            values = line.split()
            if len(values) == 2:
                key = tuple(map(int, values))
                cross[key] = []
            else:
                cross[key].append([float(v) for v in values])
    cross = {key: np.asarray(value) for key, value in cross.items()}
    if autos.shape != (9, 5) or any(value.shape != (7, 7) for value in cross.values()):
        raise ValueError("invalid published radio fit tables")
    return autos, cross


def _auto_intensity(nu, cut, autos):
    _, log_a, log_s0, alpha, beta = autos[np.argmin(abs(autos[:, 0] - nu))]
    flux = cut * milliJansky / Jansky
    return flux * 2 * 10**log_a / ((flux / 10**log_s0) ** alpha + (flux / 10**log_s0) ** beta)


def _cross_intensity(nu1, nu2, cut1, cut2, tables):
    f1, f2 = [int(MODEL_FREQUENCIES[np.argmin(abs(MODEL_FREQUENCIES - nu))]) for nu in (nu1, nu2)]
    if f1 == f2:
        raise ValueError("cross channels map to the same Lagache fit frequency")
    if (f1, f2) not in tables:
        f1, f2 = f2, f1
        cut1, cut2 = cut2, cut1
    t1, t2 = [np.log10(cut) / 0.2 for cut in (cut1, cut2)]
    log_power = np.polynomial.polynomial.polyval2d(t2, t1, tables[(f1, f2)])
    return 10**log_power


def radio_covariance(frequencies, experiment):
    """Return symmetric [frequency,frequency] radio C_ell in microkelvin² sr."""
    frequencies = np.asarray(frequencies, dtype=float)
    if experiment not in FLUX_LIMITS_MJY:
        raise ValueError("experiment must be aso or hd")
    if (frequencies.ndim != 1 or not np.all(np.isfinite(frequencies))
            or np.any(frequencies <= 0)):
        raise ValueError("frequencies must be a finite positive 1-D array")
    cuts = FLUX_LIMITS_MJY[experiment]
    autos, cross = _fits()
    to_temperature = Jansky / (microKelvin * blackbody_dBdT(frequencies * GHz))
    result = np.zeros((len(frequencies), len(frequencies)))
    for i, nu1 in enumerate(frequencies):
        if nu1 not in cuts:
            if nu1 <= 200:
                raise ValueError(f"no Hotinli flux cut for {nu1:g} GHz")
            continue
        for j in range(i, len(frequencies)):
            nu2 = frequencies[j]
            if nu2 not in cuts:
                if nu2 <= 200:
                    raise ValueError(f"no Hotinli flux cut for {nu2:g} GHz")
                continue
            if i == j:
                intensity = _auto_intensity(nu1, cuts[nu1], autos)
            else:
                intensity = _cross_intensity(nu1, nu2, cuts[nu1], cuts[nu2], cross)
            result[i, j] = result[j, i] = (
                intensity * to_temperature[i] * to_temperature[j]
            )
    if np.min(np.linalg.eigvalsh(result)) < -1e-12 * np.max(np.diag(result)):
        raise ValueError("radio covariance is not positive semidefinite")
    return result


class HotinliRadioCMB(ForegroundCMB):
    """Existing analytic foregrounds with only the radio template replaced."""

    def __init__(self, instrument, frequencies, experiment):
        super().__init__(instrument, frequencies)
        self.radio = radio_covariance(self.frequencies, experiment)

    def noise_and_weights(self, ells):
        ell = np.atleast_1d(np.asarray(ells, dtype=float))
        unit = microKelvin**2
        noise = np.exp(self.instrument._log_channel_noise(ell)).T / unit
        foreground = foreground_covariance(ell, self.frequencies)
        p = PARAMETERS
        spectrum = radio_sed(self.frequencies)
        default_dl = p["A_radio"] * (ell / p["pivot_ell"]) ** 2
        default_radio = (default_dl * 2 * np.pi / (ell * (ell + 1)))[:, None, None] * np.outer(
            spectrum, spectrum
        )
        foreground = foreground - default_radio + self.radio[None, :, :]
        n, weights = minimum_variance_noise(noise, foreground)
        return n * unit, weights
