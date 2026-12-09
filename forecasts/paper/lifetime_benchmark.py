"""Build the paper's t_q=10^5 yr benchmark from validated model inputs.

Run with OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg python -m
forecasts.paper.lifetime_benchmark. Existing lifetime scans, noise weights,
and gas templates are reused; the other five histories are calculated anew.
"""
import argparse
import copy
import json
from pathlib import Path
import time

import numpy as np

from forecasts.common.io_utils import load_cache, read_json, read_npz, save_cache, save_json
from forecasts.snr.snr_grid import ROOT, LinearPowerCache, digest, source_provenance

LOG10_TQ_YR = 5
OUT = ROOT / "output/forecasts/fiducial_tq5"
LEGACY = ROOT / "output/forecasts/so_compact_forecast/results.json"
BASE = ROOT / "output/forecasts/aso_foregrounds"
HISTORIES = ((2.0, 2), (2.0, 3), (2.0, 4), (2.0, 5), (2.3, 1), (2.3, 2))
MASSES = ((10., 1e10), (10.5, 5e10), (11., 1e11), (11.5, 5e11),
          (12., 1e12), (12.5, 5e12), (13., 1e13))
CASES = ("mm_hd", "mm_aso", "vro_aso", "vro_so")


def record(path, inputs):
    inputs[str(path.relative_to(ROOT))] = digest(path)


def verify(inputs):
    for path, expected in inputs.items():
        if digest(ROOT / path) != expected:
            raise ValueError(f"Changed benchmark input: {path}")


def save(path, value):
    save_json(path, value, allow_nan=False, numpy_values=True)


def verified_report():
    report = read_json(OUT / "results.json")
    assert report["complete"] and report["log10_tq_yr"] == LOG10_TQ_YR
    assert report["sources"] == source_provenance()
    verify(report["inputs"])
    expected = {(LOG10_TQ_YR, a, c, m) for a, c in HISTORIES for _, m in MASSES}
    actual = {(r["log10_tq_yr"], r["alpha"], r["C"], r["mass_msun"])
              for r in report["history_models"]}
    assert actual == expected and len(report["history_models"]) == 42
    return report


def model_table(alpha, C, label):
    name = f"Nb_tq_{LOG10_TQ_YR}_Me_{label:.1f}_C_{C}_alpha_{alpha:.1f}.csv"
    existing = ROOT / "QLFmodel/data_files" / name
    return existing if existing.exists() else OUT / "bubble_tables" / name


def tables():
    from QLFmodel.qlf_functions import write_N_M_V_file
    from QLFmodel.regenerate_bubble_data import _stored_parameters
    from core.my_units import Year

    folder = OUT / "bubble_tables"
    folder.mkdir(parents=True, exist_ok=True)
    sources = source_provenance()
    original = read_json(ROOT / "output/forecasts/halo_component_snr/history_scan_results.json")
    for label, mass in MASSES:
        for alpha, C in HISTORIES:
            path = model_table(alpha, C, label)
            if path.parent != folder:
                continue
            old = next(r for r in original["results"] if
                       (r["alpha"], r["C"], r["mass_msun"]) == (alpha, C, mass))
            template = ROOT / old["data_file"]
            assert digest(template) == old["data_sha256"]
            identity = dict(sources=sources, template=old["data_sha256"], log10_tq_yr=LOG10_TQ_YR)
            stamp = path.with_suffix(".json")
            if path.exists() and stamp.exists():
                previous = read_json(stamp)
                if previous["identity"] == identity and previous["sha256"] == digest(path):
                    continue
            parameters = _stored_parameters(template)
            parameters["t_q"] = 10**LOG10_TQ_YR * Year
            temporary = path.with_suffix(".tmp.csv")
            write_N_M_V_file(temporary, **parameters)
            temporary.replace(path)
            save(stamp, dict(identity=identity, sha256=digest(path)))
            print("Generated", path.name, flush=True)


def scans(partition=None, partitions=1):
    from QLFmodel.qlf_functions import QLF_model, x_HeIII_capped
    from QLFmodel.bubble_pdf_cache import cached_bubble_extraction
    from core.camb_wrapper import Power_Spectra
    from core import kszfunctions as ksz
    from core.kszfunctions import KSZ_coeff
    from core.my_units import Mpc, MSolar
    from core.preamble import H
    from core.surveyclass import VRO, megamapper
    from forecasts.analysis.fisher_gas_forecast import amplitude_forecast, quadrature_weights
    from forecasts.analysis.halo_component_snr import split_forecast
    from forecasts.analysis.halo_history_scan import table_history
    from forecasts.analysis.model_scan_fisher import inverse_variance_density
    from forecasts.survey.aso_goal_forecasts import shared_galaxy_kernels

    start = time.monotonic()
    selected_masses = [pair for index, pair in enumerate(MASSES)
                       if partition is None or index % partitions == partition]
    report_path = OUT / ("results.json" if partition is None else f"scan_partition_{partition}.json")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "components").mkdir(exist_ok=True)
    old = read_json(LEGACY)
    assert old["complete"]
    verify(old["inputs"])
    sources = source_provenance()
    lifetime_path = ROOT / "output/forecasts/halo_component_snr/scan_results.json"
    history_path = ROOT / "output/forecasts/halo_component_snr/history_scan_results.json"
    lifetime, history = read_json(lifetime_path), read_json(history_path)
    assert lifetime["complete"] and lifetime["source_sha256"] == sources
    assert history["complete"] and history["source_sha256"] == sources
    inputs = {**old["inputs"], **sources}
    for path in (Path(__file__), LEGACY, lifetime_path, history_path):
        record(path, inputs)
    reference_rows = {r["mass_msun"]: r for r in lifetime["results"] if r["log10_tq_yr"] == LOG10_TQ_YR}
    assert len(reference_rows) == 7
    forecast = {"combined": {"lifetime": copy.deepcopy(old["results"]["no_foreground"]["combined"]["lifetime"]), "history": []},
                "components": {"lifetime": copy.deepcopy(old["results"]["no_foreground"]["components"]["lifetime"]), "history": []}}
    weights, gas = {}, {}
    for case in CASES:
        folder = "so_compact_forecast" if case == "vro_so" else "simple_noise_forecast"
        path = ROOT / f"output/forecasts/{folder}/no_foreground_{case}_weights.npz"
        record(path, inputs)
        weights[case] = read_npz(path)
        path = BASE / f"{'vro_aso' if case == 'vro_so' else case}_spectra.npz"
        record(path, inputs)
        gas[case] = read_npz(path)
    wref = weights["mm_hd"]
    report = dict(complete=False, log10_tq_yr=LOG10_TQ_YR, sources=sources, inputs=inputs,
                  results={"no_foreground": forecast}, history_models=[],
                  mass_msun=[mass for _, mass in selected_masses], partition=partition,
                  noise_model="CMB, kSZ and instrument noise; no foreground residuals.")
    linear = LinearPowerCache(Power_Spectra())
    # Halo-bias construction also calls the global cosmology object. Its
    # inputs are identical between these models; cache exact CAMB outputs.
    ksz.ps = LinearPowerCache(ksz.ps)
    errors = []
    with cached_bubble_extraction(), shared_galaxy_kernels():
        for label, mass in selected_masses:
            for alpha, C in HISTORIES:
                row_start = time.monotonic()
                path = model_table(alpha, C, label)
                record(path, inputs)
                z, x = table_history(path, 10**LOG10_TQ_YR, mass, C)
                zz, xx = x_HeIII_capped(C, z, sed_alpha=alpha)
                np.testing.assert_array_equal(z, zz)
                np.testing.assert_allclose(x, xx, rtol=1e-12, atol=1e-14)
                old_history = next(r for r in history["results"] if
                                   (r["alpha"], r["C"], r["mass_msun"]) == (alpha, C, mass))
                assert 2.5 <= old_history["completion_redshift"] <= 3
                old_path = ROOT / old_history["component_cache_file"]
                assert digest(old_path) == old_history["component_cache_sha256"]
                old_components = read_npz(old_path)
                record(old_path, inputs)
                identity = dict(version=1, sources=sources, data=digest(path), alpha=alpha,
                                z=wref["z"].tolist(), k=wref["kmean"].tolist(), mask=wref["mask"].tolist())
                cached = OUT / "components" / f"Me_{label:.1f}_C_{C}_alpha_{alpha:.1f}.npz"
                components = load_cache(cached, identity)
                if components is None:
                    if (alpha, C) == (2.3, 2):
                        reference = reference_rows[mass]
                        assert reference["data_sha256"] == digest(path)
                        source = ROOT / reference["component_cache_file"]
                        assert digest(source) == reference["component_cache_sha256"]
                        components = read_npz(source, exclude=("identity",))
                        record(source, inputs)
                    else:
                        model = QLF_model(str(path), profile_alpha=alpha)
                        model.ps = linear
                        np.testing.assert_allclose(model.Me / MSolar, mass, rtol=1e-14)
                        assert model.C == C
                        np.testing.assert_array_equal(model.z[wref["mask"]], wref["z"])
                        components = dict(z=wref["z"], k_mpc=wref["kmean"] * Mpc,
                                          coefficient=KSZ_coeff(model), x_HeIII=model.x_HeIII, xtot=model.xtot)
                        for parent, survey in (("mm_aso", megamapper), ("vro_aso", VRO)):
                            for term, method in (("one", model.Pge1h), ("two", model.Pge2h)):
                                components[f"{parent}_{term}"] = method(wref["kmean"], survey)[wref["mask"]]
                    save_cache(cached, identity, components, atomic=True)
                record(cached, inputs)
                np.testing.assert_allclose(components["x_HeIII"], x, rtol=1e-12, atol=1e-14)
                np.testing.assert_allclose(components["coefficient"], old_components["coefficient"], rtol=1e-12, atol=0)
                model_id = dict(log10_tq_yr=LOG10_TQ_YR, mass_msun=mass, alpha=alpha, C=C)
                co, comp = ({**model_id, "forecasts": {}} for _ in range(2))
                for case in CASES:
                    w, g = weights[case], gas[case]
                    np.testing.assert_array_equal(components["z"], w["z"])
                    np.testing.assert_array_equal(components["k_mpc"], g["k_mpc"])
                    parent = "vro_aso" if case.startswith("vro") else "mm_aso"
                    survey = VRO if case.startswith("vro") else megamapper
                    one, two = (components[f"{parent}_{term}"] for term in ("one", "two"))
                    bg = g["gas_one"] + g["gas_two"]
                    density = inverse_variance_density(components["coefficient"][w["mask"]], H(w["z"]), survey.fsky,
                                                       w["short"], w["long_hod" if case.startswith("vro") else "long_external"])
                    precision = quadrature_weights(w["z"])[:, None] * density
                    empty = np.empty((*one.shape, 0))
                    fixed = amplitude_forecast(one + two, empty, precision)["snr"]
                    shared = amplitude_forecast(one + two, bg[..., None], precision)["snr"]
                    direct = np.sqrt(-np.trapz(density * (one + two)**2, w["z"], axis=0).sum())
                    np.testing.assert_allclose(fixed, direct, rtol=1e-12)
                    projected = np.sum(precision * (one+two)**2) - np.sum(precision * (one+two)*bg)**2 / np.sum(precision*bg**2)
                    np.testing.assert_allclose(shared, np.sqrt(max(0, projected)), rtol=1e-10)
                    assert shared <= fixed * (1+1e-12)
                    baseline, free = split_forecast(one, two, empty, precision), split_forecast(one, two, bg[..., None], precision)
                    co["forecasts"][case] = dict(fixed=fixed, shared_total=shared)
                    comp["forecasts"][case] = dict(conditional=baseline["conditional_snr"], joint_fixed=baseline["joint_snr"], joint_free=free["joint_snr"])
                    if (alpha, C) == (2.3, 2):
                        for category, actual in (("combined", co), ("components", comp)):
                            expected = next(r for r in forecast[category]["lifetime"] if
                                            (r["log10_tq_yr"], r["mass_msun"]) == (LOG10_TQ_YR, mass))["forecasts"][case]
                            def check(a, b):
                                for key in a:
                                    if isinstance(a[key], dict): check(a[key], b[key])
                                    else:
                                        np.testing.assert_allclose(a[key], b[key], rtol=1e-10, atol=1e-12)
                                        errors.append(abs(a[key]-b[key])/max(abs(b[key]), 1e-30))
                            check(actual["forecasts"][case], expected)
                forecast["combined"]["history"].append(co)
                forecast["components"]["history"].append(comp)
                report["history_models"].append({**model_id, "data_file": str(path.relative_to(ROOT)),
                    "data_sha256": digest(path), "component_cache_file": str(cached.relative_to(ROOT)),
                    "component_cache_sha256": digest(cached), "completion_redshift": old_history["completion_redshift"]})
                report["elapsed_seconds"] = time.monotonic()-start
                save(report_path, report)
                print(f'{len(report["history_models"])}/{6*len(selected_masses)} C={C} alpha={alpha} M={mass:g}: {time.monotonic()-row_start:.1f}s', flush=True)
    report["checks"] = dict(history_and_kSZ_coefficient_unchanged=True,
        all_four_surveys_match_saved_tq5_scan=True, maximum_reference_relative_error=max(errors),
        fixed_snr_matches_direct_integral=True, shared_snr_matches_independent_projection=True)
    verify(inputs)
    report["complete"] = True
    save(report_path, report)


def band_signals():
    from scipy.interpolate import RegularGridInterpolator
    from QLFmodel.qlf_functions import QLF_model
    from QLFmodel.bubble_pdf_cache import cached_bubble_extraction
    from core import kszfunctions as ksz
    from core.camb_wrapper import Power_Spectra
    from core.my_units import Mpc
    from core.surveyclass import VRO, megamapper
    from forecasts.common.bandpower_utils import redshift_grid
    from forecasts.survey.aso_goal_forecasts import shared_galaxy_kernels

    history = verified_report()
    folder = OUT / "band_signals"
    folder.mkdir(exist_ok=True)
    baseline = read_json(BASE / "bands.json")
    assert baseline["complete"] and baseline["sources"] == source_provenance()
    grids = [np.asarray(g) for g in baseline["subbin_edges"]]
    _, nodes, centers, _ = redshift_grid(grids)
    _, bins, _ = ksz._build_short_mode_grid(.15/Mpc, 1.2/Mpc, 24, 30)
    kc = np.exp(np.mean(np.log(bins), axis=1))
    sources = source_provenance()
    inputs = dict(history["inputs"])
    for path in (OUT / "results.json", BASE / "bands.json", Path(__file__)):
        record(path, inputs)
    linear = LinearPowerCache(Power_Spectra())
    ksz.ps = LinearPowerCache(ksz.ps)
    with cached_bubble_extraction(), shared_galaxy_kernels():
        for alpha, profile in ((2.3, "tanh"), (2.3, "top_hat"), (2.0, "tanh")):
            data = model_table(alpha, 2, 12.0)
            model = None
            for name, survey in (("vro_aso", VRO), ("mm_aso", megamapper)):
                identity = dict(sources=sources, data=digest(data), profile=profile, alpha=alpha,
                                centers=centers.tolist(), k=kc.tolist(), log10_tq_yr=LOG10_TQ_YR)
                path = folder / f"{name}_signal_{alpha}_{profile}.npz"
                fields = load_cache(path, identity)
                if fields is None:
                    if model is None:
                        model = QLF_model(str(data), profile_alpha=alpha, bubble_profile=profile)
                        model.ps = linear
                    mask = survey.valid_redshift_mask(model.z)
                    zz, kk = np.meshgrid(centers, kc, indexing="ij")
                    fields = {}
                    for field, method in (("one", model.Pge1h), ("two", model.Pge2h)):
                        interpolation = RegularGridInterpolator((model.z[mask], kc), method(kc, survey)[mask], bounds_error=True)
                        fields[field] = interpolation(np.column_stack((zz.ravel(), kk.ravel()))).reshape(zz.shape)
                        assert np.all(np.isfinite(fields[field]))
                    save_cache(path, identity, fields, atomic=True)
                record(path, inputs)
                print("Band signals:", name, alpha, profile, flush=True)
    save(folder / "bands.json", dict(complete=True, sources=sources, inputs=inputs,
                                    log10_tq_yr=LOG10_TQ_YR, subbin_edges=grids))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="all", choices=("all", "tables", "scans", "bands"))
    parser.add_argument("--partition", type=int)
    parser.add_argument("--partitions", type=int, default=1)
    args = parser.parse_args()
    stage = args.stage
    if args.partition is not None and (stage != "scans" or not 0 <= args.partition < args.partitions <= len(MASSES)):
        parser.error("Use partitions only for scans, with 0 <= partition < partitions <= 7")
    if stage in ("all", "tables"): tables()
    if stage in ("all", "scans"): scans(args.partition, args.partitions)
    if stage in ("all", "bands"): band_signals()


if __name__ == "__main__":
    main()
