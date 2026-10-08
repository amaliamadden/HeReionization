"""Assemble completed survey-figure evidence without rewriting the manifest.

Run ``python -m analysis.survey_figure_ledger`` after all render reports exist.
This only writes the ledger. The separate, explicit manifest command is
``python figures/generate_manifest.py --partial output/survey_refresh/figure_regeneration_ledger.json``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output/survey_refresh/figure_regeneration_ledger.json"
PGE_DIR = "output/survey_refresh_pge/"
EXTERNAL_PGE = "output/main_pge_refresh/"
PGE_CELLS = [0, 2, 20, 21, 22, 23, 25]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(name):
    return json.loads((ROOT / name).read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def figure_hashes(report, expected_count):
    entries = report["figures"]
    outputs = {row["filename"]: row["sha256"] for row in entries}
    require(len(outputs) == len(entries) == expected_count,
            "Figure report has missing or duplicate outputs")
    return outputs


def definition_snapshot(name, expected, cells=PGE_CELLS):
    """Bind saved executed code to a digest captured by the numerical run."""
    captured = read(name)
    sources = captured.get("sources", captured)
    joined = "\n".join(sources[str(index)] for index in cells)
    require(hashlib.sha256(joined.encode()).hexdigest() == expected,
            f"Executed-source snapshot does not match its run: {name}")
    return {name: digest(ROOT / name)}


def run_record(identifier, drivers, evidence, sources, outputs, **details):
    return dict(id=identifier, drivers=drivers, evidence=evidence, sources=sources,
                outputs=outputs, execution="standalone_driver", **details)


def assemble_ledger():
    broad_path = EXTERNAL_PGE + "results.json"
    redshift_path = EXTERNAL_PGE + "redshift_results.json"
    rubin_redshift_path = EXTERNAL_PGE + "rubin_redshift_results.json"
    gas_path = "output/pge_separation_simple.json"
    smoothing_path = EXTERNAL_PGE + "gas_result.json"
    independent_path = PGE_DIR + "pge_validation.json"
    crosscheck_path = PGE_DIR + "external_broad_validation.json"
    adoption_path = PGE_DIR + "external_outputs_validation.json"
    broad, redshift, rubin_redshift = read(broad_path), read(redshift_path), read(rubin_redshift_path)
    gas, smoothing = read(gas_path), read(smoothing_path)
    independent, crosscheck, adoption = read(independent_path), read(crosscheck_path), read(adoption_path)
    require(broad.get("broad_figures_complete"), "Broad Pge figures are incomplete")
    # The first driver completed MegaMapper before the remaining Rubin work
    # moved to a separate exact batched calculation. Its old complete flag was
    # therefore never set; validate the outputs actually claimed by each run.
    require(set(redshift.get("results", {})) == {"mm_hd"}
            and set(redshift["results"]["mm_hd"]) == {"2.0", "2.3"}
            and rubin_redshift.get("complete")
            and set(rubin_redshift.get("results", {})) == {"vro_so", "vro_s4"},
            "Redshift figures are incomplete")
    require(crosscheck.get("arrays_agree") and adoption.get("independent_broad_arrays_bitwise_identical"),
            "Independent broad-band comparison has not passed")
    require(smoothing["validation"].get("checks_passed"), "Gas smoothing checks have not passed")
    require(set(gas["examples"]) == {"12.0", "12.5"}, "Gas-fit mass examples are incomplete")
    require(set(gas["covariance_checks"]) == {"mm_hd", "vro_so"}
            and all(item.get("reused_covariance_matches_direct") for item in gas["covariance_checks"].values()),
            "Direct gas-fit covariance checks have not passed")

    # These individual hashes were captured by the independent numerical run.
    # Its broad arrays agree bitwise with the adopted external run. Preserve
    # the old whole-notebook hashes in evidence, not as current dependencies.
    shared = {name: sha for name, sha in independent["source_sha256"].items()
              if name.startswith(("core/", "QLFmodel/")) or name in (
                  "analysis/pge_bandpowers.py", "analysis/gas_completion.py",
                  "analysis/bandpower_plotting.py", "analysis/plotstyle.py")}
    tree_paths = sorted((ROOT / "core").glob("*.py")) + sorted((ROOT / "QLFmodel").glob("*.py"))
    tree_paths += [ROOT / "analysis/pge_bandpowers.py"]
    payload = [(str(path.relative_to(ROOT)), shared[str(path.relative_to(ROOT))]) for path in tree_paths]
    tree_digest = hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()
    require(tree_digest == broad["scientific_sources"]["python"] == redshift["scientific_sources"]["python"],
            "The independently checked and adopted scientific sources differ")

    broad_definitions = PGE_DIR + "executed_notebook_sources.json"
    broad_sources = {**shared, **definition_snapshot(
        broad_definitions, broad["scientific_sources"]["refresh_driver"])}
    plot_snapshot = PGE_DIR + "external_broad_plotting_sources.json"
    plotting = read(plot_snapshot)
    encoded = json.dumps(plotting["source_only_notebook"], sort_keys=True, separators=(",", ":")).encode()
    require(hashlib.sha256(encoded).hexdigest() == broad["plotting_notebook_source_sha256"],
            "Broad-band plotting snapshot differs from its rendering record")
    broad_sources.update({plot_snapshot: digest(ROOT / plot_snapshot),
                          broad["generator"]: broad["generator_sha256"],
                          broad["plotting_generator"]: broad["plotting_generator_sha256"]})
    runs = [run_record(
        "pge_broad_bands", [broad["generator"], broad["plotting_generator"]],
        [broad_path, independent_path, crosscheck_path, adoption_path, broad_definitions, plot_snapshot],
        broad_sources, figure_hashes(broad, 9), notebook_cells=PGE_CELLS,
        numerical_resolution={"redshift_interval": broad["broad_redshift_interval"],
                              "k_bands": 3, "k_subbins_per_band": 8, "redshift_subbins": 10},
        verification="Adopted external arrays agree bitwise with the independent calculation.")]

    redshift_definitions = PGE_DIR + "external_redshift_executed_sources.json"
    redshift_sources = {**shared, **definition_snapshot(
        redshift_definitions, redshift["scientific_sources"]["refresh_driver"]),
        redshift["generator"]: redshift["generator_sha256"]}
    redshift_outputs = figure_hashes(redshift, 1)
    require(redshift["redshift_grid"]["subbin_counts"] == [10, 10, 8],
            "Unexpected adopted redshift subdivision")
    runs.append(run_record(
        "pge_redshift_megamapper", [redshift["generator"]], [redshift_path, redshift_definitions],
        redshift_sources, redshift_outputs, notebook_cells=PGE_CELLS,
        numerical_resolution=redshift["redshift_grid"],
        scientific_changes=["Extended the last redshift interval to 4.1--5.0.",
                            "The last interval uses eight subbins so its final signal midpoint remains inside supported model rows; the integral still reaches z=5."]))

    rubin_snapshot = rubin_redshift["executed_generator_snapshot"]
    require(digest(ROOT / rubin_snapshot) == rubin_redshift["generator_sha256"],
            "Archived Rubin driver does not match the executed version")
    require(rubin_redshift["subbin_edges"] == redshift["redshift_grid"]["subbin_edges"],
            "Rubin and MegaMapper redshift slices differ")
    require(rubin_redshift["plotting_notebook_source_sha256"] == plotting["notebook_source_sha256"],
            "Rubin plotting definitions differ from the captured notebook source")
    checks = rubin_redshift["verification"]
    require(len(checks) == 6 and all(check["signal_matches_direct"]
                                   and check["max_relative_error"] < 2e-8 for check in checks),
            "Batched Rubin forecasts have not passed the direct slice checks")
    rubin_sources = {**shared, **rubin_redshift["scientific_sources"],
                     rubin_snapshot: rubin_redshift["generator_sha256"],
                     plot_snapshot: digest(ROOT / plot_snapshot)}
    for case in rubin_redshift["results"].values():
        for alpha, row in case.items():
            name = f"QLFmodel/data_files/Nb_tq_4_Me_12.0_C_2_alpha_{alpha}.csv"
            rubin_sources[name] = row["model_file_sha256"]
    runs.append(run_record(
        "pge_redshift_rubin", [rubin_snapshot], [rubin_redshift_path, rubin_snapshot, plot_snapshot],
        rubin_sources, figure_hashes(rubin_redshift, 2),
        original_driver_path=rubin_redshift["generator"],
        execution_snapshot_note=rubin_redshift["post_execution_cache_maintenance"],
        numerical_resolution={**rubin_redshift["settings"],
                              "redshift_subbin_edges": rubin_redshift["subbin_edges"]},
        verification="Six direct Delta_Pge slice checks agree to better than 2e-8 in errors and 1e-12 in signals; the batched calculation uses identical quadrature."))

    gas_sources = {**shared, gas["generator"]: gas["generator_sha256"],
                   gas["refresh_generator"]: gas["refresh_generator_sha256"],
                   "analysis/gas_completion.py": gas["gas_completion_sha256"],
                   "analysis/pge_separation.py": independent["source_sha256"]["analysis/pge_separation.py"]}
    runs.append(run_record(
        "gas_separation", [gas["generator"], gas["refresh_generator"]],
        [gas_path, broad_path, adoption_path, PGE_DIR + "gas_fit_final_metrics.json"],
        gas_sources, {"pge_separation_simple.pdf": gas["pdf_sha256"]},
        numerical_resolution={"redshift_interval": gas["z_range"], "k_range_mpc": gas["k_range_mpc"],
                              "k_bins": gas["number_of_k_bins"]},
        verification="Reused forecast covariance agrees with its direct calculation for both surveys."))

    smoothing_sources = dict(smoothing["source_sha256"])
    smoothing_sources["analysis/plotstyle.py"] = shared["analysis/plotstyle.py"]
    smoothing_evidence = [smoothing_path, PGE_DIR + "gas_smoothing/validation.json"]
    smoothing_details = {}
    if "external_render_update" in smoothing:
        # A later plot-only pass removed the shading. Retain the numerical
        # run's original hashes in its evidence, and bind the final PDF to
        # the separately captured render source and unchanged saved arrays.
        update = smoothing["external_render_update"]
        require(update.get("saved_numerical_arrays_unchanged"),
                "Gas smoothing render changed its numerical arrays")
        for key in ("provenance", "independent_recheck"):
            entry = update[key]
            require(digest(ROOT / entry["relative_path"]) == entry["sha256"],
                    "Gas smoothing render evidence changed")
            smoothing_sources[entry["relative_path"]] = entry["sha256"]
            smoothing_evidence.append(entry["relative_path"])
        render = read(update["provenance"]["relative_path"])
        recheck = read(update["independent_recheck"]["relative_path"])
        source = update["current_render_source"]
        require(source["relative_path"] == "analysis/gas_smoothing_figure.py"
                and render["sources"].get(source["relative_path"]) == source["sha256"]
                and render["figure_sha256"] == smoothing["figures"][0]["sha256"]
                and recheck["independent_recheck"]["saved_data_and_source_hashes_match"],
                "Gas smoothing plot-only source or output differs from its record")
        smoothing_sources[source["relative_path"]] = source["sha256"]
        for name, sha in render["saved_data"].items():
            smoothing_sources["output/gas_smoothing_figure/" + name] = sha
        smoothing_details["plot_only_update"] = update["description"]
        smoothing_details["original_numerical_driver_sha256"] = smoothing["source_sha256"][source["relative_path"]]
    runs.append(run_record(
        "gas_smoothing", ["analysis/gas_smoothing_figure.py"],
        smoothing_evidence, smoothing_sources,
        figure_hashes(smoothing, 1),
        numerical_resolution={"redshift": smoothing["validation"]["redshift"]},
        verification="The final rendering report records radial-refinement and component-sum checks; earlier independent validation is retained separately.",
        **smoothing_details))

    generation_path = "output/snr_z5_update/figure_generation.json"
    generation = read(generation_path)
    grid_path = generation["numerical_grid_file"]
    grid = read(grid_path)
    external_snr_path = "output/main_forecast_refresh/snr_grid.json"
    external_snr = read(external_snr_path)
    require(grid.get("complete") and external_snr.get("complete") and len(grid["results"]) == 70,
            "SNR grid is incomplete")
    require(digest(ROOT / grid_path) == generation["numerical_grid_sha256"],
            "SNR grid changed after rendering")
    snr_sources = {name: sha for name, sha in generation["sources"].items() if name != "paper figures.ipynb"}
    snr_sources.update(generation["physics_source_sha256"])
    snr_sources.update(generation["model_data_sha256"])
    captured_plot = "output/snr_z5_update/executed_plot_cells.py"
    snr_sources[captured_plot] = generation["captured_plot_source_sha256"]
    snr_sources["analysis/import_snr_refresh.py"] = grid["external_import"]["importer_sha256"]
    # Numerical and rendering drivers were captured separately. Later cache
    # maintenance may change the working driver without changing either run.
    numerical_snapshots = {
        "analysis/refresh_snr_forecasts.py": "output/main_forecast_refresh/refresh_snr_forecasts_executed.py",
        "analysis/bubble_pdf_cache.py": "output/main_forecast_refresh/bubble_pdf_cache_executed.py",
    }
    numerical_drivers = external_snr.get("analysis_sha256_at_gather", external_snr.get("analysis_sha256_at_resume", {}))
    for name, sha in numerical_drivers.items():
        snapshot = numerical_snapshots.get(name, name)
        require(digest(ROOT / snapshot) == sha, "Captured SNR numerical driver changed")
        snr_sources[snapshot] = sha
    renderer_drivers = generation.get("drivers", ["analysis/snr_figure.py"])
    snr_evidence = [generation_path, grid_path, external_snr_path, captured_plot,
                   "output/snr_z5_update/external_pipeline_validation.json", "output/snr_z5_update/external_import.json"]
    if "external_render_provenance" in generation:
        render_report = generation["external_render_provenance"]
        snr_sources[render_report] = generation["external_render_provenance_sha256"]
        snr_sources["output/snr_z5_update/adopt_external_figures.py"] = generation["adoption_script_sha256"]
        snr_evidence.extend([render_report, "output/snr_z5_update/adopt_external_figures.py"])
    if "actual_render_input_file" in generation:
        render_input = generation["actual_render_input_file"]
        require(render_input == external_snr_path
                and digest(ROOT / render_input) == generation["actual_render_input_sha256"],
                "The actual SNR rendering input changed")
        proof = generation["immutable_grid_validation_file"]
        require(digest(ROOT / proof) == generation["immutable_grid_validation_sha256"],
                "The immutable SNR validation evidence changed")
        snr_sources[render_input] = generation["actual_render_input_sha256"]
        snr_sources[proof] = generation["immutable_grid_validation_sha256"]
        snr_evidence.append(proof)
    queue_hashes = {row.get("imported_from", {}).get("queue_entrypoint_sha256") for row in grid["results"]}
    queue_hashes.discard(None)
    require(len(queue_hashes) <= 1, "Multiple queue-driver versions need explicit execution snapshots")
    if queue_hashes:
        queue_snapshot = "output/main_forecast_refresh/snr_remaining_queue_executed.py"
        queue_hash = queue_hashes.pop()
        require(digest(ROOT / queue_snapshot) == queue_hash,
                "Captured SNR queue driver changed")
        snr_sources[queue_snapshot] = queue_hash
        numerical_snapshots["analysis/snr_remaining_queue.py"] = queue_snapshot
    snr_outputs = {Path(name).name: sha for name, sha in generation["generated_files"].items()}
    require(len(snr_outputs) == 5, "SNR rendering report does not contain all five figures")
    runs.append(run_record(
        "snr_grid", renderer_drivers, snr_evidence,
        snr_sources, snr_outputs, notebook_cells=generation["executed_notebook_cells"],
        render_execution=generation.get("execution", "standalone_driver"),
        original_driver_paths=generation.get("original_driver_paths"),
        numerical_grid_role=generation.get("numerical_grid_role", "Numerical forecast grid"),
        numerical_driver_snapshots=numerical_snapshots,
        extra_setup=generation.get("extra_setup"),
        numerical_resolution={"survey_support": grid["survey_support"], "models": 70,
                              "short_mode_bins": grid["nbins"], "samples_per_short_bin": grid["samples_per_short_bin"],
                              "long_samples": grid["long_samples"]},
        verification="External survey weights agree bitwise; imported source/table hashes and the direct headline SNR check are recorded in the linked evidence."))

    ledger = dict(runs=runs, note="Only listed standalone figure runs are new; untouched PDFs retain their prior provenance.")
    # Validate captured hashes, missing outputs, and unchanged historical PDFs
    # now, but leave the existing manifest entirely untouched.
    from figures.generate_manifest import build_partial_manifest
    build_partial_manifest(ledger)
    return ledger


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="validate all evidence without writing the ledger")
    args = parser.parse_args()
    ledger = assemble_ledger()
    if not args.check:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_text(json.dumps(ledger, indent=2) + "\n")
    print(f"Validated {len(ledger['runs'])} regeneration runs; manifest unchanged")


if __name__ == "__main__":
    main()
