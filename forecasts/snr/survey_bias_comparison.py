"""Compare external survey bias with beta_g(k) in the full kSZ forecast.

The legacy definitions are frozen here so changes to the production survey
inputs do not change the comparison baseline. Small-scale spectra already use
the HOD galaxy kernel in both cases. The comparison switches both long-mode
spectra together, and reuses their survey-dependent weights across histories.

Reproduce from the repository root, using the installed base environment::

    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MPLBACKEND=Agg \
        MPLCONFIGDIR=/tmp/survey-bias-mpl python \
        -m forecasts.snr.survey_bias_comparison --surveys legacy --models headline --verify

``--surveys current`` reads the current production survey definitions and
evaluates both their original overlap with the legacy forecast and the full
adopted 2--5 forecast interval. The ``native`` output key denotes this full
interval: it is Chen's source support for MegaMapper and the adopted ideal
UV-luminosity-function population with a density-matched HOD for VRO. It leaves fsky
and CMB instruments fixed. Output includes every
input table, model, source-file digest, per-bin SNR squared, and exact checks
against core.kszfunctions.SNR for full-interval forecasts. Overlap results
slice those same verified weights on the common redshift grid.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from copy import copy
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output/forecasts/survey_bias_comparison"
ALLOWED = [(2.3, 2), (2.0, 2), (2.0, 3), (2.0, 4), (2.0, 5), (2.3, 1)]


class SurveySupportSubset:
    """Use the same physical sample over a smaller forecast interval.

    A distinct class keeps the bubble model's survey cache separate from the
    full-support survey: its cached P_ge arrays contain unavailable NaN rows.
    """

    def __init__(self, survey, z_min, z_max):
        self.survey = survey
        self.z_min = max(float(z_min), survey.z_min)
        self.z_max = min(float(z_max), survey.z_max)

    def __getattr__(self, name):
        return getattr(self.survey, name)

    def valid_redshift_mask(self, z):
        z = np.asarray(z, dtype=float)
        return np.isfinite(z) & (z >= self.z_min) & (z <= self.z_max)


def survey_cases(selection):
    from core.my_units import Mpc
    from core.surveyclass import GalaxySurvey, megamapper, VRO

    selected = {}
    if selection in ("legacy", "both"):
        z = np.array([1.9, 2.6, 3.45, 4.45])
        selected["legacy_mm"] = GalaxySurvey(
            z, np.array([11.7, 3.4, 1.0, 0.2])*1e-4/Mpc**3,
            np.array([1.92, 3.18, 4.71, 6.51]), 0.5)
        selected["legacy_vro"] = GalaxySurvey(
            z, np.array([14.9, 2.9, 0.34, 0.02])*1e-4/Mpc**3,
            np.array([1.81, 2.47, 3.28, 4.23]), 0.5)
    if selection in ("current", "both"):
        for key, survey in (("mm", megamapper), ("vro", VRO)):
            native = copy(survey)
            native.fsky = 0.5
            selected[f"current_{key}_native"] = native
            selected[f"current_{key}_overlap"] = SurveySupportSubset(native, 2.0, 4.45)
    return selected


def survey_weights(survey, model_z, cmb_cases, nbins):
    """Factor out the exact survey/CMB weights in SNR, independent of history."""
    from scipy.integrate import simpson
    from core.my_units import Mpc
    from core.kszfunctions import (
        _build_short_mode_grid, _integrate_supported_short_modes,
        Pgg1h, Pgg2h, Pgv2h, beta_g,
    )

    mask = survey.valid_redshift_mask(model_z)
    z = model_z[mask]
    kmin, kmax = 1e-2/Mpc, 3/Mpc
    k, bins, edges = _build_short_mode_grid(kmin, kmax, nbins, 30)
    kmean = np.mean(bins, axis=1)
    kshort1, pshort1 = Pgg1h(kmin, kmax, survey, z, n=len(k))
    kshort2, pshort2 = Pgg2h(kmin, kmax, survey, z, n=len(k), halo_model_bias=True)
    np.testing.assert_allclose(k, kshort1)
    np.testing.assert_allclose(k, kshort2)
    short_weights = {
        name: _integrate_supported_short_modes(bins, z, pshort1+pshort2, cmb)[0]
        for name, cmb in cmb_cases.items()
    }

    long_max = edges[:-1]/3
    klmin, klmax = 1e-3/Mpc, max(long_max)
    kl, plong1 = Pgg1h(klmin, klmax, survey, z, n=50)
    long_weights = {}
    for name, halo_bias in (("external_bg", False), ("hod_beta_g", True)):
        _, plong2 = Pgg2h(klmin, klmax, survey, z, n=50, halo_model_bias=halo_bias)
        _, pgv = Pgv2h(klmin, klmax, survey, z, n=50, halo_model_bias=halo_bias)
        integrand = kl[None, :]**2*pgv**2/(plong1+plong2)
        masked = np.tile(integrand[:, None, :], (1, nbins, 1))
        masked *= (kl < long_max[:, None])[None, :, :]
        long_weights[name] = simpson(masked, x=kl, axis=2)

    diagnostics = dict(
        redshifts=z.tolist(), external_bg=survey.bg(z).tolist(),
        beta_g_zero=beta_g(z, np.array([0.0]), survey)[:, 0].tolist(),
        number_density_mpc3=(survey.ng(z)*Mpc**3).tolist(),
        k_short_centers_mpc=(kmean*Mpc).tolist(),
        k_short_edges_mpc=(edges*Mpc).tolist(),
        model_z_mask=mask.tolist(),
    )
    return dict(z=z, mask=mask, kmean=kmean, short=short_weights,
                long=long_weights, diagnostics=diagnostics)


def restrict_weights(weights, survey, model_z):
    """Reuse identical Fourier integrals on the common redshift rows."""
    keep = survey.valid_redshift_mask(weights["z"])
    diagnostics = dict(weights["diagnostics"])
    for name in ("redshifts", "external_bg", "beta_g_zero", "number_density_mpc3"):
        diagnostics[name] = np.asarray(diagnostics[name])[keep].tolist()
    mask = survey.valid_redshift_mask(model_z)
    diagnostics["model_z_mask"] = mask.tolist()
    return dict(z=weights["z"][keep], mask=mask, kmean=weights["kmean"],
                short={name: values[keep] for name, values in weights["short"].items()},
                long={name: values[keep] for name, values in weights["long"].items()},
                diagnostics=diagnostics)


def factored_snr(survey, model, weights):
    from core.kszfunctions import KSZ_coeff
    from core.preamble import H

    np.testing.assert_array_equal(model.z[weights["mask"]], weights["z"])
    pge = (model.Pge1h(weights["kmean"], survey)
           + model.Pge2h(weights["kmean"], survey))[weights["mask"]]
    coefficient = KSZ_coeff(model)[weights["mask"]]
    common = coefficient[:, None]**2/H(weights["z"])[:, None]*pge**2
    answer = {}
    for cmb, short in weights["short"].items():
        answer[cmb] = {}
        for convention, long in weights["long"].items():
            bins = -survey.fsky/(3*np.pi**2)*np.trapz(
                common*short*long, weights["z"], axis=0)
            if not np.all(np.isfinite(bins)) or np.any(bins < 0):
                raise ValueError("SNR squared must be finite and nonnegative")
            answer[cmb][convention] = dict(snr=float(np.sqrt(bins.sum())),
                                            snr2_bins=bins.tolist())
        base = answer[cmb]["external_bg"]["snr"]
        own = answer[cmb]["hod_beta_g"]["snr"]
        answer[cmb]["percent_change"] = float(100*(own/base-1))
    return answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--surveys", choices=("legacy", "current", "both"), default="legacy")
    parser.add_argument("--galaxies", choices=("mm", "vro", "both"), default="both")
    parser.add_argument("--models", choices=("headline", "allowed", "all"), default="headline")
    parser.add_argument("--nbins", type=int, default=56)
    parser.add_argument("--include-s4", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    import matplotlib
    matplotlib.use("Agg")
    from core.my_units import MSolar, Mpc
    from core.surveyclass import CMB_HD, CMB_SO, CMB_S4
    from core.kszfunctions import SNR
    from QLFmodel.qlf_functions import QLF_model

    start = time.monotonic()
    selected = survey_cases(args.surveys)
    if args.galaxies != "both":
        selected = {name: survey for name, survey in selected.items()
                    if f"_{args.galaxies}" in name}
    histories = ALLOWED[:1] if args.models == "headline" else ALLOWED
    mass_labels = ("12.0", "12.5", "13.0") if args.models == "all" else ("12.0",)
    parameters = [(a, C, m) for m in mass_labels for a, C in histories]
    report = dict(
        scope="Bias-only comparisons at fixed density are separate from changes to survey density and support.",
        coverage_note="The native keys use the full adopted 2--5 forecast interval: Chen table support for MegaMapper, an extrapolation of the DESC LSST prescription for VRO. Overlap keys retain the legacy redshift interval.",
        options=vars(args),
        model=dict(lifetime_yr=1e4, bubble_profile="tanh"),
        comparison=dict(external_bg="external survey b_g in long Pgg and Pgv; beta_g in short spectra",
                        hod_beta_g="full beta_g(k) in both long Pgg and Pgv, and short spectra"),
        inputs={}, results=[], verification=[],
        source_sha256={name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                       for name in ("core/kszfunctions.py", "core/surveyclass.py",
                                    "core/survey_inputs.py", "core/cosmology.py",
                                    "QLFmodel/qlf_functions.py", "forecasts/snr/survey_bias_comparison.py")},
    )
    OUT.mkdir(parents=True, exist_ok=True)
    galaxy_suffix = "" if args.galaxies == "both" else f"_{args.galaxies}"
    output = OUT/f"{args.surveys}{galaxy_suffix}_{args.models}.json"

    def save():
        report["elapsed_seconds"] = time.monotonic()-start
        output.write_text(json.dumps(report, indent=2)+"\n")

    def save_exception(exc_type, exc_value, traceback):
        report["complete"] = False
        report["error"] = f"{exc_type.__name__}: {exc_value}"
        save()
        sys.__excepthook__(exc_type, exc_value, traceback)

    sys.excepthook = save_exception
    save()
    weights_by_survey = {}
    for i, (alpha, clumping, mass_label) in enumerate(parameters):
        filename = ROOT/f"QLFmodel/data_files/Nb_tq_4_Me_{mass_label}_C_{clumping}_alpha_{alpha:.1f}.csv"
        if not filename.exists():
            raise FileNotFoundError(f"Expected precomputed bubble history: {filename}")
        print(f"Model alpha={alpha}, C={clumping}, mass_label={mass_label}", flush=True)
        model = QLF_model(str(filename), profile_alpha=alpha)
        row = dict(alpha=alpha, C=clumping, Me_msun=float(model.Me/MSolar),
                   data_file=str(filename.relative_to(ROOT)),
                   data_file_sha256=hashlib.sha256(filename.read_bytes()).hexdigest(), surveys={})
        report["results"].append(row)
        for name, survey in selected.items():
            cmb_cases = {"hd": CMB_HD} if "_mm" in name else {"so": CMB_SO}
            if args.include_s4 and "_vro" in name:
                cmb_cases["s4"] = CMB_S4
            if name not in weights_by_survey:
                print(f"  Building weights: {name}", flush=True)
                if name.endswith("_overlap"):
                    native_name = name.replace("_overlap", "_native")
                    weights_by_survey[name] = restrict_weights(weights_by_survey[native_name], survey, model.z)
                else:
                    weights_by_survey[name] = survey_weights(survey, model.z, cmb_cases, args.nbins)
                report["inputs"][name] = dict(
                    fsky=survey.fsky, support=[survey.z_min, survey.z_max],
                    source=getattr(survey, "source", None),
                    table_redshifts=survey.zarray.tolist(),
                    table_number_density_mpc3=(survey.ngarray*Mpc**3).tolist(),
                    table_bg=survey.bgarray.tolist(),
                    diagnostics=weights_by_survey[name]["diagnostics"],
                )
                save()
            values = factored_snr(survey, model, weights_by_survey[name])
            row["surveys"][name] = values
            save()
            for cmb, numbers in values.items():
                print(f"  {name}/{cmb}: {numbers['external_bg']['snr']:.8f} -> "
                      f"{numbers['hod_beta_g']['snr']:.8f} ({numbers['percent_change']:+.3f}%)", flush=True)
                if args.verify and i == 0 and name.endswith("_overlap"):
                    report["verification"].append(dict(
                        survey=name, cmb=cmb, method="derived_redshift_subset",
                        detail="Identical Fourier weights sliced from the directly verified full-interval forecast; no independent CAMB recomputation.",
                    ))
                    save()
                elif args.verify and i == 0:
                    for convention, flag in (("external_bg", False), ("hod_beta_g", True)):
                        direct = SNR(survey, cmb_cases[cmb], model, nbins=args.nbins,
                                     long_mode_halo_model_bias=flag)
                        factored = np.array(numbers[convention]["snr2_bins"])
                        tolerance = 1e-12
                        np.testing.assert_allclose(factored, direct, rtol=tolerance, atol=0)
                        relative = np.divide(abs(factored-direct), abs(direct),
                                             out=np.zeros_like(direct), where=direct != 0)
                        report["verification"].append(dict(
                            survey=name, cmb=cmb, convention=convention,
                            maximum_absolute_snr2_bin_difference=float(np.max(abs(factored-direct))),
                            maximum_relative_snr2_bin_difference=float(np.max(relative)),
                            direct_snr=float(np.sqrt(direct.sum())), rtol=tolerance,
                        ))
                        save()
        save()
    report["complete"] = True
    save()
    print(f"Wrote {output}; elapsed {report['elapsed_seconds']:.1f} s", flush=True)


if __name__ == "__main__":
    main()
