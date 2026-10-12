"""Regenerate survey-dependent P_ge paper figures without running the SNR grid.

Run from the repository root with OMP_NUM_THREADS=2 MPLBACKEND=Agg.
The current notebook plotting and forecast functions are executed directly,
including the redshift sweep over the adopted z=5 support.
The broad-band demonstration remains 3.1 < z < 4.1.
"""
from __future__ import annotations

import hashlib
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/he-pge-refresh-mpl")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--broad-only', action='store_true')
    args = parser.parse_args()
    started = time.monotonic()
    notebook = json.loads((ROOT / "paper figures.ipynb").read_text())
    namespace = {"__name__": "__pge_refresh__"}
    cells = (0, 2, 20, 21, 22, 23, 25)
    executed = []
    for index in cells:
        source = "".join(notebook["cells"][index]["source"])
        print(f"Loading notebook cell {index}", flush=True)
        exec(compile(source, f"paper figures.ipynb:cell{index}", "exec"), namespace)
        executed.append(source)
    # Include the actual executed notebook definitions in cache provenance.
    namespace["_forecast_source_signature"]["refresh_driver"] = hashlib.sha256(
        "\n".join(executed).encode()).hexdigest()
    import matplotlib.pyplot as plt
    import numpy as np
    from core.my_units import Mpc

    report = {
        "generator": str(Path(__file__).relative_to(ROOT)),
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "scientific_sources": namespace["_forecast_source_signature"],
        "survey_sources": {c["key"]: c["survey"].source for c in namespace["PGE_CASES"]},
        "long_mode_bias": "Rubin HOD beta_g(k); MegaMapper external b_g",
        "broad_redshift_interval": [3.1, 4.1],
        "redshift_sweep_edges": [2.1, 3.1, 4.1, 5.0],
        "broad_band_results": {}, "redshift_results": {}, "figures": [],
    }
    out = ROOT / "output/main_pge_refresh"
    out.mkdir(parents=True, exist_ok=True)

    def record_figures(case, keys):
        for key in keys:
            filename = case[key]
            shutil.copy2(ROOT / "figures" / filename, ROOT / "paper/figures" / filename)
            report["figures"].append({"filename": filename, "sha256": hashlib.sha256(
                (ROOT / "figures" / filename).read_bytes()).hexdigest()})

    def save():
        report["elapsed_seconds"] = time.monotonic() - started
        (out / "results.json").write_text(json.dumps(report, indent=2) + "\n")

    for case in namespace["PGE_CASES"]:
        print("Computing broad Pge bands", case["key"], flush=True)
        result = namespace["run_pge_case"](case)
        namespace["plot_pge_case"](case, result)
        np.savez_compressed(out / f"bands_{case['key']}.npz", **{
            k: v for k, v in result.items() if k not in ("tanh", "top_hat")})
        signal = result["one"] + result["two"]
        report["broad_band_results"][case["key"]] = {
            "k_mpc": (result["k"] * Mpc).tolist(),
            "power_mpc3": (signal / Mpc**3).tolist(),
            "error_mpc3": (result["delta"] / Mpc**3).tolist(),
            "signal_over_error": (signal / result["delta"]).tolist(),
        }
        record_figures(case, ("reion_filename", "gal_filename", "combined_filename"))
        print(case["key"], report["broad_band_results"][case["key"]], flush=True)
        plt.close("all")
        save()
    report['broad_figures_complete'] = True
    save()
    if args.broad_only:
        print('Finished broad Pge figure refresh', flush=True)
        return
    for case in namespace["PGE_CASES"]:
        print("Computing Pge redshift sweep", case["key"], flush=True)
        result = namespace["plot_pge_case_vs_z"](case)
        report["redshift_results"][case["key"]] = {
            str(alpha): {"z": z.tolist(), "power_mpc3": (power / Mpc**3).tolist(),
                         "error_mpc3": (error / Mpc**3).tolist()}
            for alpha, (z, power, error) in result.items()}
        record_figures(case, ("z_filename",))
        plt.close("all")
        save()
    print("Computing gas smoothing figure", flush=True)
    from analysis.gas_smoothing_figure import make_gas_smoothing_figure
    make_gas_smoothing_figure(ROOT / "figures/pge_gas_smoothing.pdf")
    shutil.copy2(ROOT / "figures/pge_gas_smoothing.pdf", ROOT / "paper/figures/pge_gas_smoothing.pdf")
    plt.close("all")
    report["complete"] = True
    save()
    print("Finished Pge figure refresh", flush=True)


if __name__ == "__main__":
    from analysis.bubble_pdf_cache import cached_bubble_extraction
    with cached_bubble_extraction():
        main()
