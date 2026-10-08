"""Calculate the two clustering-motivated fiducials without changing the grid.

Run from the repository root with OMP_NUM_THREADS=2 and the base Python:
    python -m analysis.fiducial_snr

The mass is a physical minimum halo mass, not a logarithmic file label. All
new tables, PDF caches, checkpoints, and provenance stay in output/fiducial_snr.
Survey/CMB weights are reused only after checking the already verified full
grid, input sources, template hashes, and bitwise weight-cache agreement.
"""

import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/fiducial_snr"
REFERENCE = ROOT / "output/main_forecast_refresh/snr_grid.json"
VALIDATED = ROOT / "output/snr_z5_update/validated_snr_grid_4bc5c401c7c74261.json"
WEIGHT_VALIDATION = ROOT / "output/snr_z5_update/external_pipeline_validation.json"
DIRECT_VALIDATION = ROOT / "output/snr_z5_update/final_validation.json"
MASS_MSUN = 3.5e12
LIFETIMES = (6, 7)
ALPHA = 2.3
CLUMPING = 2
REDSHIFTS = np.linspace(5.9, 2.0, 50)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(temporary, path)


def source_hashes():
    paths = sorted((ROOT / "core").glob("*.py"))
    paths += sorted((ROOT / "QLFmodel").glob("*.py"))
    paths += sorted((ROOT / "core/cmb").glob("*.csv"))
    paths += sorted((ROOT / "QLFmodel/qc").glob("qlf_z*.txt"))
    paths += [Path(__file__), ROOT / "analysis/survey_bias_comparison.py",
              ROOT / "analysis/bubble_pdf_cache.py", ROOT / "analysis/snr_grid.py",
              ROOT / "analysis/refresh_snr_forecasts.py"]
    return {str(p.relative_to(ROOT)): digest(p) for p in paths}


def validated_weights(sources):
    from analysis.refresh_snr_forecasts import cases, load_weights

    reference = json.loads(REFERENCE.read_text())
    independent = json.loads(VALIDATED.read_text())
    comparisons = json.loads(WEIGHT_VALIDATION.read_text())
    assert reference["complete"] and len(reference["results"]) == 70
    for path, expected in reference["source_sha256"].items():
        if sources[path] != expected:
            raise ValueError(f"Scientific source changed since weight calculation: {path}")
    for path, expected in independent["source_sha256"].items():
        if path.startswith("core/cmb/") or path.startswith("QLFmodel/qc/"):
            if sources[path] != expected:
                raise ValueError(f"Numerical input changed since validation: {path}")
    signature = hashlib.sha256(json.dumps(reference["source_sha256"], sort_keys=True).encode()).hexdigest()
    selected, weights, inputs = cases(), {}, {}
    for row in comparisons["weights"]:
        case = row["case"]
        for field in ("ours", "external"):
            path = ROOT / row[field]
            if digest(path) != row[f"{field}_sha256"]:
                raise ValueError(f"Survey weight cache changed: {path}")
            inputs[row[field]] = row[f"{field}_sha256"]
        with np.load(ROOT / row["ours"], allow_pickle=False) as a, np.load(ROOT / row["external"], allow_pickle=False) as b:
            for field in ("z", "mask", "kmean", "short", "long_external", "long_hod"):
                np.testing.assert_array_equal(a[field], b[field])
        weights[case] = load_weights(case, signature)
        if weights[case] is None:
            raise ValueError(f"Missing verified weights for {case}")
        np.testing.assert_array_equal(weights[case]["z"], REDSHIFTS[weights[case]["mask"]])
        np.testing.assert_array_equal(weights[case]["mask"], selected[case][0].valid_redshift_mask(REDSHIFTS))
    baseline = []
    for row in reference["results"]:
        if row["Me_msun"] == 1e12 and row["log_tq"] in LIFETIMES and row["C"] == CLUMPING and row["alpha"] == ALPHA:
            if digest(ROOT / row["data_file"]) != row["data_sha256"]:
                raise ValueError("Comparison model data changed")
            baseline.append(dict(log10_tq_yr=row["log_tq"], mass_msun=row["Me_msun"],
                                 data_file=row["data_file"], data_sha256=row["data_sha256"],
                                 snr={case: row[case] for case in selected}))
    assert len(baseline) == 2
    direct = json.loads(DIRECT_VALIDATION.read_text())["headline_direct_verification"]
    assert {row["case"] for row in direct} == set(selected)
    return selected, weights, inputs, baseline, direct


def table_parameters(log_tq):
    return dict(log10_tq_yr=log_tq, tq_yr=float(10 ** log_tq), mass_msun=MASS_MSUN,
                mass_meaning="minimum halo mass in physical solar masses",
                C=CLUMPING, alpha=ALPHA, redshifts=REDSHIFTS.tolist(),
                episode_volume_min_mpc3=1e-3, episode_volume_max_mpc3=1e9,
                episode_volume_bins=1200, initial_redshift=6.0)


def prepare_table(log_tq, sources):
    from QLFmodel.qlf_functions import write_N_M_V_file
    from core.my_units import Mpc, MSolar, Year

    directory = OUT / "model_tables"
    directory.mkdir(exist_ok=True)
    path = directory / f"Nb_tq_{log_tq}_Me_3500000000000Msun_C_2_alpha_2.3.csv"
    metadata = path.with_suffix(".json")
    parameters = table_parameters(log_tq)
    generation_sources = {p: s for p, s in sources.items() if p.startswith(("core/", "QLFmodel/"))}
    if path.exists() and metadata.exists():
        saved = json.loads(metadata.read_text())
        if saved["parameters"] == parameters and saved["source_sha256"] == generation_sources and saved["data_sha256"] == digest(path):
            return path, saved
        raise ValueError(f"Stale generated model: {path}")
    started = time.monotonic()
    temporary = path.with_suffix(".tmp.csv")
    print(f"Generate tq=1e{log_tq} yr, physical M_e={MASS_MSUN:g} Msun", flush=True)
    write_N_M_V_file(str(temporary), REDSHIFTS, 10 ** log_tq * Year, MASS_MSUN * MSolar,
                     C=CLUMPING, sed_alpha=ALPHA, Vmin=1e-3*Mpc**3,
                     Vmax=1e9*Mpc**3, nbins=1200, zi=6)
    os.replace(temporary, path)
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    assert data.shape == (50 * 1200, 7)
    np.testing.assert_allclose(data[:, 0], 10 ** log_tq, rtol=1e-15)
    np.testing.assert_allclose(data[:, 1], MASS_MSUN, rtol=1e-15)
    np.testing.assert_array_equal(data[:, 3], np.full(len(data), CLUMPING))
    np.testing.assert_array_equal(data[::1200, 2], REDSHIFTS)
    saved = dict(parameters=parameters, source_sha256=generation_sources,
                 data_file=str(path.relative_to(ROOT)), data_sha256=digest(path),
                 elapsed_seconds=time.monotonic()-started)
    write_json(metadata, saved)
    print(f"Table complete in {saved['elapsed_seconds']:.1f}s", flush=True)
    return path, saved


def run():
    os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    sources = source_hashes()
    selected, weights, weight_inputs, baseline, direct = validated_weights(sources)
    inputs = dict(weight_inputs)
    for path in (REFERENCE, VALIDATED, WEIGHT_VALIDATION, DIRECT_VALIDATION):
        inputs[str(path.relative_to(ROOT))] = digest(path)
    report_path = OUT / "results.json"
    report = dict(schema=1, complete=False, source_sha256=sources, input_sha256=inputs,
                  parameters=[table_parameters(t) for t in LIFETIMES],
                  bias="Smith convention: external survey b_g on long modes; density-matched HOD on short modes",
                  survey_support=[2.0, 5.0], nbins=56, samples_per_short_bin=30,
                  long_samples=50, k_short_mpc=[0.01, 3.0], model_profile="default tanh",
                  ordinary_gas="held fixed", photoz_and_rsd="omitted as in the existing forecast",
                  baseline_1e12_msun=baseline,
                  verification=dict(weights_bitwise_equal_to_independent_cache=True,
                                    existing_direct_snr_checks=direct,
                                    direct_checks_scope="Existing headline at 1e12 Msun verifies the unchanged exact factorization; target numerators are computed anew."),
                  runtime=dict(python=platform.python_version(), numpy=np.__version__,
                               omp_num_threads=os.environ.get("OMP_NUM_THREADS")), results=[])
    if report_path.exists():
        old = json.loads(report_path.read_text())
        if old["source_sha256"] != sources or old["input_sha256"] != inputs or old["parameters"] != report["parameters"]:
            raise ValueError("Existing fiducial checkpoint uses different sources or parameters")
        for row in old["results"]:
            if digest(ROOT / row["data_file"]) != row["data_sha256"]:
                raise ValueError("Existing fiducial model table changed")
        report["results"] = old["results"]
    write_json(report_path, report)

    from QLFmodel.qlf_functions import QLF_model
    from core.my_units import MSolar
    from core.camb_wrapper import Power_Spectra
    from analysis.snr_grid import LinearPowerCache
    from analysis.survey_bias_comparison import factored_snr
    import analysis.bubble_pdf_cache as pdf_cache
    pdf_cache.CACHE = OUT / "bubble_pdf_cache"
    shared_power = LinearPowerCache(Power_Spectra())
    # The two models have identical physical mass, z, cosmology, and survey
    # kernels. Lifetime only changes their independently extracted bubble PDFs.
    shared_galaxy_kernels = {}
    completed = {r["log10_tq_yr"] for r in report["results"]}
    started = time.monotonic()
    for log_tq in LIFETIMES:
        if log_tq in completed:
            continue
        path, table = prepare_table(log_tq, sources)
        model_start = time.monotonic()
        with pdf_cache.cached_bubble_extraction():
            model = QLF_model(str(path), profile_alpha=ALPHA)
        load_seconds = time.monotonic()-model_start
        np.testing.assert_allclose(model.Me/MSolar, MASS_MSUN, rtol=1e-15)
        np.testing.assert_array_equal(model.z, REDSHIFTS)
        assert float(model.C) == CLUMPING
        model.ps = shared_power
        model._galaxy_kernel_cache = shared_galaxy_kernels
        row = dict(log10_tq_yr=log_tq, tq_yr=float(10 ** log_tq), mass_msun=float(model.Me/MSolar),
                   C=CLUMPING, alpha=ALPHA, data_file=str(path.relative_to(ROOT)),
                   data_sha256=digest(path), snr={}, snr2_bins={}, verification=[],
                   timings=dict(table_generation_seconds=table["elapsed_seconds"],
                                model_loading_seconds=load_seconds, cases_seconds={}))
        print(f"Model loaded in {load_seconds:.1f}s; forecast tq=1e{log_tq}", flush=True)
        for case, (survey, cmbs) in selected.items():
            case_start = time.monotonic()
            answer = factored_snr(survey, model, weights[case])[next(iter(cmbs))]["external_bg"]
            bins = np.asarray(answer["snr2_bins"])
            assert bins.shape == (56,) and np.all(np.isfinite(bins)) and np.all(bins >= 0)
            np.testing.assert_allclose(np.sqrt(bins.sum()), answer["snr"], rtol=1e-15)
            row["snr"][case], row["snr2_bins"][case] = answer["snr"], answer["snr2_bins"]
            row["timings"]["cases_seconds"][case] = time.monotonic()-case_start
            row["verification"].append(dict(case=case, finite_nonnegative_bins=56,
                                              total_matches_bin_sum=True, physical_mass_msun=MASS_MSUN))
            print(f"tq=1e{log_tq}, {case}: SNR={answer['snr']:.12g} ({time.monotonic()-case_start:.1f}s)", flush=True)
        report["results"].append(row)
        report["elapsed_seconds_this_run"] = time.monotonic()-started
        write_json(report_path, report)
        del model
        gc.collect()
    if source_hashes() != sources:
        raise ValueError("Sources changed during fiducial calculation")
    for path, expected in inputs.items():
        if digest(ROOT / path) != expected:
            raise ValueError(f"Reference input changed during calculation: {path}")
    report["complete"] = len(report["results"]) == len(LIFETIMES)
    report["elapsed_seconds_this_run"] = time.monotonic()-started
    write_json(report_path, report)
    print(json.dumps({"complete": report["complete"], "results": [{"log10_tq_yr": row["log10_tq_yr"], "snr": row["snr"]} for row in report["results"]]}), flush=True)


if __name__ == "__main__":
    run()
