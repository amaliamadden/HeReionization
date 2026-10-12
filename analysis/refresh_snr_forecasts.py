"""Refresh the manuscript SNR grid with current primary-source survey inputs.

All integrations retain the published notebook grids and Smith's default
external large-scale bias. Exact survey/CMB weights are reused across bubble
histories; no existing SNR curve is rescaled. Intermediate arrays and each
completed model are saved with source/table digests so interrupted runs resume.

The stable sandbox workflow uses independent processes (not a spawned OpenMP
pool). Run from the repository root with the installed base Python environment,
OMP_NUM_THREADS=2, MPLBACKEND=Agg, PYTHONDONTWRITEBYTECODE=1, and a writable
MPLCONFIGDIR. For a fresh run or a resumed run, use::

    python -m analysis.refresh_snr_forecasts --stage weights
    python -m analysis.snr_remaining_queue
    python -m analysis.refresh_snr_forecasts --stage gather
    python -m analysis.refresh_snr_forecasts --stage plots
    python -m analysis.export_snr_cache

Up to four independent queue processes can run concurrently; atomic claims
prevent duplicate tasks. Run gather after they finish. The initial headline
was verified with the serial driver, followed by independent batches and this
queue. ``--stage models`` retains an optional ProcessPool path for environments
that support OpenMP shared-memory registration; it failed in this sandbox and
was not used to obtain the final grid. Executed analysis snapshots, source
digests, per-row provenance, and successful commands are saved in
``output/main_forecast_refresh``.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/main_forecast_refresh"
MASS_LABELS = ["10.0", "10.5", "11.0", "11.5", "12.0", "12.5", "13.0"]
ALLOWED = [(2.0, 2), (2.0, 3), (2.0, 4), (2.0, 5), (2.3, 1), (2.3, 2)]
HEADLINE = (4, 2, 2.3)
TRIPLES = sorted({(t, 2, 2.3) for t in range(4, 9)} | {(4, C, a) for a, C in ALLOWED})
_WORKER = None


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes():
    files = sorted((ROOT / "core").glob("*.py")) + sorted((ROOT / "QLFmodel").glob("*.py"))
    files += [ROOT / "analysis/survey_bias_comparison.py"]
    return {str(p.relative_to(ROOT)): digest(p) for p in files}


def write_json(path, value):
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(temporary, path)


def model_path(label, t, C, a):
    return ROOT / f"QLFmodel/data_files/Nb_tq_{t}_Me_{label}_C_{C}_alpha_{a:.1f}.csv"


def cases():
    from core.surveyclass import megamapper, VRO, CMB_HD, CMB_SO
    return {"mm_hd": (megamapper, {"hd": CMB_HD}), "vro_so": (VRO, {"so": CMB_SO})}


def load_weights(key, signature):
    path = OUT / f"weights_{key}_{signature[:20]}.npz"
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as arrays:
        return dict(z=arrays["z"], mask=arrays["mask"], kmean=arrays["kmean"],
                    short={key.split("_")[1]: arrays["short"]},
                    long={"external_bg": arrays["long_external"], "hod_beta_g": arrays["long_hod"]},
                    diagnostics=json.loads(str(arrays["diagnostics"])))


def build_weights(key, survey, cmbs, z, signature):
    from analysis.survey_bias_comparison import survey_weights
    weights = load_weights(key, signature)
    if weights is not None:
        print(f"Weights cache: {key}", flush=True)
        return weights
    print(f"Building exact weights: {key}", flush=True)
    start = time.monotonic()
    weights = survey_weights(survey, z, cmbs, 56)
    np.savez_compressed(
        OUT / f"weights_{key}_{signature[:20]}.npz",
        z=weights["z"], mask=weights["mask"], kmean=weights["kmean"],
        short=weights["short"][next(iter(cmbs))],
        long_external=weights["long"]["external_bg"], long_hod=weights["long"]["hod_beta_g"],
        diagnostics=json.dumps(weights["diagnostics"]),
    )
    print(f"Weights complete: {key}, {time.monotonic()-start:.1f}s", flush=True)
    return weights


def initialize_worker(signature):
    global _WORKER
    # Retain the import order used by the directly verified serial run.
    from QLFmodel.qlf_functions import QLF_model
    _WORKER = dict(cases=cases(), weights={key: load_weights(key, signature) for key in cases()},
                   galaxy_kernels={})


def forecast_model(task):
    from analysis.bubble_pdf_cache import cached_bubble_extraction
    from analysis.survey_bias_comparison import factored_snr
    from QLFmodel.qlf_functions import QLF_model
    from core.kszfunctions import SNR
    from core.my_units import MSolar
    label, t, C, a = task
    row_start = time.monotonic()
    path = model_path(label, t, C, a)
    with cached_bubble_extraction():
        model = QLF_model(str(path), profile_alpha=a)
    model._galaxy_kernel_cache = _WORKER["galaxy_kernels"].setdefault(label, {})
    row = dict(mass_file_label=label, log_tq=t, C=C, alpha=a,
               Me_msun=float(model.Me / MSolar), data_file=str(path.relative_to(ROOT)),
               data_sha256=digest(path), verification=[])
    for case, (survey, cmbs) in _WORKER["cases"].items():
        numbers = factored_snr(survey, model, _WORKER["weights"][case])[next(iter(cmbs))]["external_bg"]
        row[case] = numbers["snr"]
        row[f"{case}_snr2_bins"] = numbers["snr2_bins"]
        if label == "12.0" and (t, C, a) == HEADLINE:
            direct = SNR(survey, next(iter(cmbs.values())), model)
            np.testing.assert_allclose(direct, numbers["snr2_bins"], rtol=1e-12, atol=0)
            row["verification"].append(dict(case=case, model=list(task),
                                              direct_snr=float(np.sqrt(direct.sum())), rtol=1e-12))
    row["elapsed_seconds"] = time.monotonic()-row_start
    return row


def prioritized_tasks():
    labels = ["12.0", "12.5", "13.0", "10.0", "10.5", "11.0", "11.5"]
    triples = [HEADLINE] + [p for p in TRIPLES if p != HEADLINE]
    tasks = [(label, *triple) for label in labels for triple in triples]
    tasks.sort(key=lambda key: (
        0 if key[0] in ("12.0", "12.5", "13.0") and key[1] == 4
        else 1 if key[0] == "12.0" and key[1] in (7, 8) else 2))
    return tasks


def row_path(task):
    label, t, C, a = task
    return OUT / "model_rows" / f"Me_{label}_tq_{t}_C_{C}_alpha_{a:.1f}.json"


def run_batch(index, count):
    """An independent process batch, avoiding platform OpenMP spawn failures."""
    sources = source_hashes()
    signature = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    report = json.loads((OUT / "snr_grid.json").read_text())
    existing = {(r["mass_file_label"], r["log_tq"], r["C"], r["alpha"]) for r in report["results"]
                if report["source_sha256"] == sources}
    (OUT / "model_rows").mkdir(exist_ok=True)
    initialize_worker(signature)
    for task in prioritized_tasks()[index::count]:
        path = row_path(task)
        if task in existing:
            continue
        if path.exists():
            saved = json.loads(path.read_text())
            if saved["source_sha256"] == sources and saved["data_sha256"] == digest(model_path(*task)):
                continue
        print(f"Batch {index}: start {task}", flush=True)
        row = forecast_model(task)
        row["source_sha256"] = sources
        row["runner_sha256"] = digest(__file__)
        write_json(path, row)
        print(f"Batch {index}: done {task}: MM={row['mm_hd']:.8f}, Rubin={row['vro_so']:.8f}; {row['elapsed_seconds']:.1f}s", flush=True)


def gather():
    report_path = OUT / "snr_grid.json"
    report = json.loads(report_path.read_text())
    sources = source_hashes()
    if report["source_sha256"] != sources:
        raise ValueError("Scientific source files changed during the calculation")
    rows = {(r["mass_file_label"], r["log_tq"], r["C"], r["alpha"]): r for r in report["results"]}
    for path in (OUT / "model_rows").glob("*.json"):
        row = json.loads(path.read_text())
        task = (row["mass_file_label"], row["log_tq"], row["C"], row["alpha"])
        if row.pop("source_sha256") != sources or row["data_sha256"] != digest(model_path(*task)):
            raise ValueError(f"Stale model row: {path}")
        for check in row.pop("verification", []):
            if check not in report["verification"]:
                report["verification"].append(check)
        rows[task] = row
    report["results"] = list(rows.values())
    report["complete"] = len(rows) == len(MASS_LABELS)*len(TRIPLES)
    report["analysis_sha256_at_gather"] = {
        str(path.relative_to(ROOT)): digest(path)
        for path in (Path(__file__), ROOT / "analysis/bubble_pdf_cache.py")}
    write_json(report_path, report)
    update_optimistic(report)
    print(f"Gathered {len(rows)}/70 models", flush=True)
    if report["complete"]:
        summarize(report)
    return report


def run(args):
    from analysis.survey_bias_comparison import factored_snr
    from QLFmodel.qlf_functions import QLF_model
    from core.kszfunctions import SNR
    from core.my_units import MSolar

    OUT.mkdir(parents=True, exist_ok=True)
    sources = source_hashes()
    signature = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    selected = cases()
    # Every existing bubble table uses this identical descending redshift grid.
    reference = model_path("12.0", *HEADLINE)
    z = np.unique(np.loadtxt(reference, delimiter=",", skiprows=1, usecols=2))[::-1]
    weights = {}
    for key, (survey, cmbs) in selected.items():
        weights[key] = build_weights(key, survey, cmbs, z, signature)
    report_path = OUT / "snr_grid.json"
    report = dict(schema=1, source_sha256=sources,
                  bias_convention="Smith: external survey b_g in long modes; HOD beta_g in short modes",
                  survey_support=[2.0, 5.0], nbins=56,
                  k_short_mpc=[0.01, 3.0], short_samples_per_bin=30, long_samples=50,
                  caveat="Rubin DESC redshift-distribution tail is extrapolated; no photo-z/RSD; ordinary gas held fixed",
                  results=[], verification=[], complete=False)
    if report_path.exists():
        old = json.loads(report_path.read_text())
        if old["source_sha256"] == sources:
            report = old
    report["analysis_sha256_at_resume"] = {
        str(path.relative_to(ROOT)): digest(path)
        for path in (Path(__file__), ROOT / "analysis/bubble_pdf_cache.py")}
    report["cache_identity_note"] = (
        "Exact weights/rows are keyed to the scientific source modules and table contents; "
        "the analysis runner changed only its execution/caching and plotting workflow. "
        "The headline from the initial sequential runner was verified against core.SNR.")
    write_json(report_path, report)
    if args.stage == "weights":
        return
    existing = {(r["mass_file_label"], r["log_tq"], r["C"], r["alpha"]): r for r in report["results"]}
    # Constrained masses and headline/lifetime results arrive first for text.
    labels = ["12.0", "12.5", "13.0", "10.0", "10.5", "11.0", "11.5"]
    triples = [HEADLINE] + [p for p in TRIPLES if p != HEADLINE]
    if args.scope == "constrained":
        labels = labels[:3]
        triples = [p for p in triples if p[0] == 4]
    start = time.monotonic()
    pending = []
    for label in labels:
        for t, C, a in triples:
            path = model_path(label, t, C, a)
            key = (label, t, C, a)
            if key in existing and existing[key]["data_sha256"] == digest(path):
                print(f"Model cache: {key}", flush=True)
                continue
            pending.append(key)
    pending.sort(key=lambda key: (
        0 if key[0] in ("12.0", "12.5", "13.0") and key[1] == 4
        else 1 if key[0] == "12.0" and key[1] in (7, 8) else 2))
    # Initializer keeps one-halo galaxy kernels per host mass in each worker.
    # This affects neither the mass integrals nor bubble windows.
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn"),
                             initializer=initialize_worker, initargs=(signature,)) as pool:
        futures = {pool.submit(forecast_model, task): task for task in pending}
        for future in as_completed(futures):
            key = futures[future]
            row = future.result()
            report["verification"].extend(row.pop("verification", []))
            report["results"] = [r for r in report["results"]
                                 if (r["mass_file_label"], r["log_tq"], r["C"], r["alpha"]) != key]
            report["results"].append(row)
            report["elapsed_seconds_this_run"] = time.monotonic()-start
            write_json(report_path, report)
            print(f"Model done: {key}: MM={row['mm_hd']:.8f}, VRO={row['vro_so']:.8f}; {row['elapsed_seconds']:.1f}s", flush=True)
            update_optimistic(report)
    report["complete"] = len(report["results"]) == len(MASS_LABELS)*len(TRIPLES)
    write_json(report_path, report)
    if report["complete"]:
        summarize(report)
        plot(report)


def update_optimistic(report):
    """Publish the constrained scan only once all 18 rows have been recomputed."""
    rows = [dict(alpha=r["alpha"], C=r["C"], Me_msun=r["Me_msun"],
                 mm_hd=r["mm_hd"], vro_so=r["vro_so"])
            for r in report["results"] if r["log_tq"] == 4 and r["mass_file_label"] in ("12.0", "12.5", "13.0")]
    if len(rows) != 18:
        return
    path = ROOT / "output/optimistic_scan.json"
    old = json.loads(path.read_text())
    backup = OUT / "optimistic_scan_before.json"
    if not backup.exists():
        shutil.copy2(path, backup)
    rows.sort(key=lambda r: (r["alpha"], r["C"], r["Me_msun"]))
    old.update(results=rows, best={case: max(rows, key=lambda r: r[case]) for case in ("mm_hd", "vro_so")},
               forecast_provenance={key: report[key] for key in ("source_sha256", "bias_convention", "survey_support", "nbins", "k_short_mpc", "caveat")})
    write_json(path, old)


def plot(report):
    """Execute the notebook's publication plotting cells with the fresh grid."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    notebook = json.loads((ROOT / "paper figures.ipynb").read_text())
    namespace = dict(__name__="__main__")
    for i in (0, 2, 30):
        exec("".join(notebook["cells"][i]["source"]), namespace)
    results = {case: {triple: {} for triple in TRIPLES} for case in ("mm_hd", "vro_so")}
    masses = {}
    for row in report["results"]:
        label = float(row["mass_file_label"])
        masses[label] = row["Me_msun"]
        triple = (row["log_tq"], row["C"], row["alpha"])
        for case in results:
            results[case][triple][label] = row[case]
        parameters = {
            "log_tq": row["log_tq"], "C": row["C"], "alpha": row["alpha"], "mass_file_label": label,
            "model": {"profile_alpha": row["alpha"]},
            "snr": {"nbins": 56, "kSmin": 1e-2 * namespace["Mpc"]**-1,
                    "kSmax": 3 * namespace["Mpc"]**-1, "logbins": True},
            "cases": {key: namespace["_forecast_case_signature"]({"key": key, **case})
                      for key, case in namespace["SNR_CASES"].items()},
        }
        namespace["save_forecast_cache"](
            "snr_grid_point", parameters, (row["data_file"],), mass_Msolar=row["Me_msun"],
            snr_mm_hd=row["mm_hd"], snr_vro_so=row["vro_so"])
    namespace.update(snr_results=results, masses_Msolar=np.array([masses[float(m)] for m in MASS_LABELS]),
                     MASS_TICK_LOGS=np.arange(10, 14), output_folder=str(ROOT / "figures"))
    names = ["SNR.pdf", "SNR_MM_CMB_HD_vary_tq.pdf", "SNR_VRO_CMB_SO_vary_tq.pdf",
             "SNR_MM_CMB_HD_allowed_histories.pdf", "SNR_VRO_CMB_SO_allowed_histories.pdf"]
    before = ROOT / "figures/archive/output/main_forecast_refresh/before"
    before.mkdir(parents=True, exist_ok=True)
    for name in names:
        if (ROOT / "figures" / name).exists() and not (before / name).exists():
            shutil.copy2(ROOT / "figures" / name, before / name)
    exec("".join(notebook["cells"][33]["source"]), namespace)
    preview = ROOT / "figures/diagnostics/main_forecast_refresh/SNR_preview.png"
    preview.parent.mkdir(parents=True, exist_ok=True)
    namespace["fig"].savefig(preview, dpi=130)
    for name in names:
        shutil.copy2(ROOT / "figures" / name, ROOT / "paper/figures" / name)
    write_json(OUT / "figure_provenance.json", dict(
        grid_sha256=digest(OUT / "snr_grid.json"),
        runner_sha256=digest(__file__), cache_helper_sha256=digest(ROOT / "analysis/bubble_pdf_cache.py"),
        notebook_source_sha256=namespace["_notebook_source_digest"](),
        verification=report["verification"],
        figure_sha256={str(path.relative_to(ROOT)): digest(path)
                       for folder in ("figures", "paper/figures") for name in names
                       for path in (ROOT / folder / name,)},
    ))
    plt.close("all")
    print("Regenerated five SNR PDFs in figures/ and paper/figures/", flush=True)


def summarize(report):
    rows = report["results"]
    answer = dict(survey_support=report["survey_support"], cases={})
    for case in ("mm_hd", "vro_so"):
        peak = {}
        for t in range(4, 9):
            values = [r for r in rows if (r["log_tq"], r["C"], r["alpha"]) == (t, 2, 2.3)]
            best = max(values, key=lambda r: r[case])
            peak[t] = dict(snr=best[case], Me_msun=best["Me_msun"])
        by_mass = {}
        for label in MASS_LABELS:
            selected = sorted([r for r in rows if r["mass_file_label"] == label
                               and (r["C"], r["alpha"]) == (2, 2.3)], key=lambda r: r["log_tq"])
            by_mass[label] = dict(mass_msun=selected[0]["Me_msun"],
                                 snr=[r[case] for r in selected],
                                 decreases_with_lifetime=bool(np.all(np.diff([r[case] for r in selected]) <= 0)))
        constrained = [r for r in rows if r["log_tq"] == 4 and r["Me_msun"] >= 1e12]
        best = max(constrained, key=lambda r: r[case])
        alpha2 = [r for r in constrained if r["alpha"] == 2.0]
        best_a2 = max(alpha2, key=lambda r: r[case])
        a2c2 = next(r for r in alpha2 if r["C"] == 2 and r["Me_msun"] == 1e12)
        a2c5 = next(r for r in alpha2 if r["C"] == 5 and r["Me_msun"] == 1e12)
        answer["cases"][case] = dict(
            lifetime_peaks=peak, lifetime_by_mass=by_mass,
            peak_lifetime_ratio_1e4_to_1e7=peak[4]["snr"] / peak[7]["snr"],
            best_allowed={k: best[k] for k in ("alpha", "C", "Me_msun", case)},
            best_alpha2={k: best_a2[k] for k in ("alpha", "C", "Me_msun", case)},
            clumping_2_to_5_percent_change_at_1e12=100*(a2c5[case]/a2c2[case]-1),
        )
    write_json(OUT / "claims.json", answer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("weights", "models", "plots", "batch", "gather"), default="models")
    parser.add_argument("--scope", choices=("all", "constrained"), default="all")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-index", type=int, default=0)
    parser.add_argument("--batch-count", type=int, default=6)
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.stage == "batch":
        run_batch(args.batch_index, args.batch_count)
    elif args.stage == "gather":
        gather()
    elif args.stage == "plots":
        report = json.loads((OUT / "snr_grid.json").read_text())
        summarize(report)
        plot(report)
    else:
        run(args)


if __name__ == "__main__":
    main()
