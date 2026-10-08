"""Refresh the z=5 P_ge sweep and gas appendix after the broad-band figures.

The final 4.1--5.0 bin uses eight narrow slices, so its last signal midpoint
lies inside the model rows supported by the survey. Every redshift integral
still covers its entire stated interval. Exact subbin edges accompany caches.
"""
from __future__ import annotations

import hashlib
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
    import numpy as np
    import matplotlib.pyplot as plt
    from analysis.bubble_pdf_cache import cached_bubble_extraction
    from core.my_units import Mpc

    started = time.monotonic()
    notebook = json.loads((ROOT / "paper figures.ipynb").read_text())
    namespace = {"__name__": "__pge_redshift_refresh__"}
    executed = []
    with cached_bubble_extraction():
        for index in (0, 2, 20, 21, 22, 23, 25):
            source = "".join(notebook["cells"][index]["source"])
            print("Loading notebook cell", index, flush=True)
            exec(compile(source, f"paper figures.ipynb:cell{index}", "exec"), namespace)
            executed.append(source)
        namespace["_forecast_source_signature"]["refresh_driver"] = hashlib.sha256(
            "\n".join(executed).encode()).hexdigest()

        # Exercise the actual notebook helper, capturing its requested grid.
        # This check needs no approximate spectrum or substituted quadrature.
        recorded = []
        original_forecast = namespace["forecast_bandpowers"]
        namespace["forecast_bandpowers"] = lambda *args, **kwargs: recorded.append(kwargs)
        for low, high in ((2.1, 3.1), (3.1, 4.1), (4.1, 5.0)):
            namespace["pge_bands"](namespace["megamapper"], namespace["CMB_HD"],
                                    namespace["model_headline_tanh"], low, high)
        namespace["forecast_bandpowers"] = original_forecast
        counts = [entry["z_subbins"] for entry in recorded]
        assert counts == [10, 10, 8], counts
        edges = [np.linspace(low, high, count+1).tolist()
                 for (low, high), count in zip(((2.1, 3.1), (3.1, 4.1), (4.1, 5.0)), counts)]
        model_z = namespace["model_headline_tanh"].z
        upper_row = float(model_z[namespace["megamapper"].valid_redshift_mask(model_z)].max())
        last_center = float(np.mean(edges[-1][-2:]))
        assert last_center <= upper_row
        grid = dict(broad_edges=[2.1, 3.1, 4.1, 5.0], subbin_counts=counts,
                    subbin_edges=edges, last_signal_midpoint=last_center,
                    largest_supported_model_redshift=upper_row,
                    full_integration_endpoint=5.0)

        original_save = namespace["save_forecast_cache"]
        cache_metadata = []

        def save_cache(kind, parameters, data_files=(), **arrays):
            path = original_save(kind, parameters, data_files, **arrays)
            if kind == "pge_z_bands":
                metadata = dict(redshift_grid=grid, scientific_sources=namespace["_forecast_source_signature"],
                                parameters=namespace["_cache_json_value"](parameters),
                                npz_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                path.with_suffix(".json").write_text(json.dumps(metadata, indent=2)+"\n")
                cache_metadata.append(str(path))
            return path

        namespace["save_forecast_cache"] = save_cache
        out = ROOT / "output/main_pge_refresh"
        out.mkdir(parents=True, exist_ok=True)
        report = dict(generator=str(Path(__file__).relative_to(ROOT)),
                      generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      scientific_sources=namespace["_forecast_source_signature"],
                      redshift_grid=grid, results={}, figures=[], numerical_caches=cache_metadata)

        def save():
            report["elapsed_seconds"] = time.monotonic()-started
            (out/"redshift_results.json").write_text(json.dumps(report, indent=2)+"\n")

        save()
        for case in namespace["PGE_CASES"]:
            print("Computing redshift sweep", case["key"], flush=True)
            result = namespace["plot_pge_case_vs_z"](case)
            report["results"][case["key"]] = {
                str(alpha): dict(z=z.tolist(), power_mpc3=(power/Mpc**3).tolist(),
                                 error_mpc3=(error/Mpc**3).tolist())
                for alpha, (z, power, error) in result.items()}
            filename = case["z_filename"]
            shutil.copy2(ROOT/"figures"/filename, ROOT/"paper/figures"/filename)
            report["figures"].append(dict(filename=filename,
                sha256=hashlib.sha256((ROOT/"figures"/filename).read_bytes()).hexdigest()))
            plt.close("all")
            save()

    print("Computing gas smoothing appendix", flush=True)
    from analysis.gas_smoothing_figure import make_gas_smoothing_figure
    filename = "pge_gas_smoothing.pdf"
    make_gas_smoothing_figure(ROOT/"figures"/filename)
    shutil.copy2(ROOT/"figures"/filename, ROOT/"paper/figures"/filename)
    report["figures"].append(dict(filename=filename,
        sha256=hashlib.sha256((ROOT/"figures"/filename).read_bytes()).hexdigest()))
    report["complete"] = True
    save()
    print("Finished redshift and gas figures", flush=True)


if __name__ == "__main__":
    main()
