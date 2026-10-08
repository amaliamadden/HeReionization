"""Refresh the illustrative gas-fit panels using the current P_ge figure cache.

Run after analysis.refresh_pge_figures. Reuses the exact narrow-bin covariance
already computed for the paper bands. Gas shapes and bubble signals are
reevaluated for the current galaxy selection; no historical forecast is reused.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/he-pge-refresh-mpl")


def main():
    import numpy as np
    from scipy.interpolate import RegularGridInterpolator
    from analysis import pge_separation_demo as demo
    from analysis.pge_bandpowers import coadd_bandpowers
    from analysis.gas_completion import coadded_spectra
    from core.my_units import Mpc
    from core.camb_wrapper import Power_Spectra
    from core.kszfunctions import Delta_Pge
    from QLFmodel.qlf_functions import QLF_model

    report_path = ROOT / "output/main_pge_refresh/results.json"
    report = json.loads(report_path.read_text())
    notebook = json.loads((ROOT / "paper figures.ipynb").read_text())
    namespace = {"__name__": "__separation_refresh__", "PGE_FIDUCIAL_ALPHA": 2.3,
                 "PGE_Z_ALPHA_VALUES": [2.0, 2.3]}
    for index in (0, 25):
        exec("".join(notebook["cells"][index]["source"]), namespace)
    # Source-keyed cache identity of the already-computed original definitions.
    namespace["_forecast_source_signature"] = report["scientific_sources"]
    namespace["pge_alpha_data_file"] = lambda alpha: str(
        Path("QLFmodel/data_files") / f"Nb_tq_4_Me_12.0_C_2_alpha_{alpha:.1f}.csv")
    namespace["model_headline_tanh"] = None  # A miss must fail, not silently use old inputs.
    examples = {"12.0": {}, "12.5": {}}
    completion_by_case = {}
    references = {}
    for case in namespace["PGE_CASES"]:
        if case["key"] not in demo.SURVEYS:
            continue
        key = case["key"]
        with np.load(ROOT / f"output/main_pge_refresh/bands_{key}.npz") as data:
            bands = dict(data)
        reference = namespace["run_pge_large_scale_reference"](case)
        references[key] = reference
        k, z, error = reference["fine_k"], reference["z"], reference["fine_error"]
        _, matter = Power_Spectra().lin_spec(z[::-1], k[0], k[-1], n=len(k))
        matter, per_k_error = coadd_bandpowers(matter[::-1], error, axis=0)
        completion = coadded_spectra(k, z, error, case["survey"])
        completion_by_case[key] = completion
        band = dict(k=k*Mpc, reion=(bands["fine_one"]+bands["fine_two"])/Mpc**3,
                    gas=(bands["fine_gas_one"]+bands["fine_gas_two"])/Mpc**3,
                    matter=matter/Mpc**3, error=per_k_error/Mpc**3)
        provenance = dict(path=f"output/main_pge_refresh/bands_{key}.npz",
                          signature=hashlib.sha256(json.dumps(report["scientific_sources"],
                                                              sort_keys=True).encode()).hexdigest(),
                          covariance_source="current narrow-bin paper forecast")
        examples["12.0"][key] = (band, provenance)

    print("Loading higher-mass separation model", flush=True)
    from analysis.bubble_pdf_cache import cached_bubble_extraction
    with cached_bubble_extraction():
        model = QLF_model(str(demo.MASS_EXAMPLES["12.5"][2]), **demo.MODEL_OPTIONS)
    # The ionization history and the error weights depend on alpha and C,
    # not host threshold. Verify that directly from both input tables and
    # with a fresh Delta_Pge evaluation in a representative narrow bin.
    base_table = np.loadtxt(demo.MODEL_FILE, delimiter=",", skiprows=1)
    high_table = np.loadtxt(demo.MASS_EXAMPLES["12.5"][2], delimiter=",", skiprows=1)
    np.testing.assert_allclose(base_table[:, [0, 2, 3, 4]],
                               high_table[:, [0, 2, 3, 4]], rtol=0, atol=0)
    checks = {}
    for case in namespace["PGE_CASES"]:
        key = case["key"]
        if key not in examples["12.0"]:
            continue
        base, provenance = examples["12.0"][key]
        reference = references[key]
        k, z, error = reference["fine_k"], reference["z"], reference["fine_error"]
        supported = case["survey"].valid_redshift_mask(model.z)
        signal = (model.Pge1h(k, case["survey"])+model.Pge2h(k, case["survey"]))[supported]
        interp = RegularGridInterpolator((model.z[supported], k), signal, bounds_error=True)
        zz, kk = np.meshgrid(z, k, indexing="ij")
        values = interp(np.column_stack((zz.ravel(), kk.ravel()))).reshape(zz.shape)
        reion, _ = coadd_bandpowers(values, error, axis=0)
        direct = Delta_Pge(case["survey"], case["cmb"], model, 3.1, 3.2,
                           nzbins=3, kSmin=.15/Mpc, kSmax=1.2/Mpc,
                           nkbins=24, compute_pge=False)[3]
        np.testing.assert_allclose(direct, error[0], rtol=1e-12)
        checks[key] = dict(reused_covariance_matches_direct=True,
                           max_relative_error=float(np.max(abs(direct/error[0]-1))))
        provenance = dict(provenance, model_file=str(demo.MASS_EXAMPLES["12.5"][2].relative_to(ROOT)),
                          model_file_sha256=hashlib.sha256(demo.MASS_EXAMPLES["12.5"][2].read_bytes()).hexdigest())
        examples["12.5"][key] = (dict(base, reion=reion/Mpc**3), provenance)

    def complete(band, provenance, survey):
        key = "mm_hd" if survey is demo.experiment_cases()["mm_hd"][0] else "vro_so"
        completion = completion_by_case[key]
        variants = completion["fine"] / Mpc**3
        results = [demo.analyze_example(dict(band, gas=gas)) for gas in variants]
        original = demo.analyze_example(band)
        for result in results:
            np.testing.assert_allclose(
                result["fits"]["matter_plus_constant"]["surviving_reionization"],
                original["fits"]["matter_plus_constant"]["surviving_reionization"],
                rtol=1e-9, atol=1e-9)
        result = results[completion["fiducial_index"]]
        result["gas_completion"] = dict(
            radii_mpc=completion["radii_mpc"].tolist(), fiducial_radius_mpc=1.0,
            gas_variants=variants.tolist(), surviving_fixed_gas_variants=[
                r["fits"]["fixed_gas_shape"]["surviving_reionization"] for r in results],
            original_halo_gas=original)
        return result

    # Reuse the original plotting code and output schema exactly.
    demo.load_examples = lambda labels: {label: examples[label] for label in labels}
    demo.complete_example = complete
    demo.main()
    output = ROOT / "output/pge_separation_simple.json"
    result = json.loads(output.read_text())
    result["refresh_generator"] = str(Path(__file__).relative_to(ROOT))
    result["refresh_generator_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result["covariance_checks"] = checks
    result["source_report"] = str(report_path.relative_to(ROOT))
    output.write_text(json.dumps(result, indent=2) + "\n")
    for label, models in result["examples"].items():
        for key, values in models["cases"].items():
            low = values["reion"][0]
            print(label, key, "low-k retained fraction", {
                name: values["fits"][name]["surviving_reionization"][0]/low
                for name in ("matter_plus_constant", "fixed_gas_shape")}, flush=True)


if __name__ == "__main__":
    main()
