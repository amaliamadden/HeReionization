"""Regenerate the survey-dependent Pge figures using the notebook definitions.

Run from the repository root with ``python -m analysis.refresh_survey_pge``.
The existing plotting choices and gas prescription are retained; the production
survey objects provide the current density, bias, and supported redshift range.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/survey_refresh_pge"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    def convert(item):
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(type(item).__name__)

    Path(path).write_text(json.dumps(value, indent=2, default=convert) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("pge", "smoothing"), default="pge")
    parser.add_argument("--plot-only", action="store_true",
                        help="Use saved arrays for a change to figure labels or style")
    args = parser.parse_args()
    os.chdir(ROOT)
    os.environ.setdefault("MPLBACKEND", "Agg")
    OUT.mkdir(parents=True, exist_ok=True)
    import matplotlib.pyplot as plt

    if args.stage == "smoothing":
        from analysis.gas_smoothing_figure import make_gas_smoothing_figure
        path = ROOT / "figures/pge_gas_smoothing.pdf"
        fig = make_gas_smoothing_figure(
            path, OUT / "gas_smoothing",
            preview_path=ROOT / "figures/diagnostics/survey_refresh_pge/gas_smoothing/preview.png")
        plt.close(fig)
        shutil.copy2(path, ROOT / "paper/figures" / path.name)
        return

    if args.plot_only:
        plot_saved()
        return

    notebook = json.loads((ROOT / "paper figures.ipynb").read_text())
    indices = [0, 2, 20, 21, 22, 23, 25]
    sources = {str(i): "".join(notebook["cells"][i]["source"]) for i in indices}
    dump(OUT / "executed_notebook_sources.json", sources)
    provenance = {
        "notebook_definition_cells": indices,
        "source_sha256": {
            str(path.relative_to(ROOT)): digest(path)
            for path in [ROOT / "paper figures.ipynb", Path(__file__).resolve(),
                         *sorted((ROOT / "core").glob("*.py")),
                         *sorted((ROOT / "QLFmodel").glob("*.py")),
                         *sorted((ROOT / "analysis").glob("*.py"))]
        },
        "bias_convention": "Survey bias on large scales; HOD on small scales",
        "selected_z_band": [3.1, 4.1],
        "redshift_sweep_edges": [2.1, 3.1, 4.1, 5.0],
        "cases": {},
    }
    dump(OUT / "pge_validation.json", provenance)
    namespace = {"__name__": "__survey_pge_refresh__"}
    plt.show = lambda: None
    start = time.monotonic()
    for i in indices:
        print(f"Loading notebook cell {i}", flush=True)
        exec(compile(sources[str(i)], f"paper figures.ipynb:cell{i}", "exec"), namespace)
    unit = namespace["Mpc"]
    for case in namespace["PGE_CASES"]:
        print(f"Computing bandpowers: {case['key']}", flush=True)
        result = namespace["run_pge_case"](case)
        np.savez_compressed(OUT / f"{case['key']}_bands.npz", **{
            key: value for key, value in result.items()
            if key not in ("tanh", "top_hat")})
        namespace["plot_pge_case"](case, result)
        for name in ("reion_filename", "gal_filename", "combined_filename"):
            shutil.copy2(ROOT / "figures" / case[name], ROOT / "paper/figures" / case[name])
        plt.close("all")
        signal = (result["one"] + result["two"]) / unit**3
        error = result["delta"] / unit**3
        assert np.all(np.isfinite(signal)) and np.all(error > 0)
        provenance["cases"][case["key"]] = {
            "band_signal_mpc3": signal,
            "band_error_mpc3": error,
            "selected_band_signal_to_error": float(signal[1] / error[1]),
            "band_snr": signal / error,
            "elapsed_seconds": time.monotonic() - start,
        }
        dump(OUT / "pge_validation.json", provenance)
        print(f"Saved {case['key']}; selected-band signal/error={signal[1]/error[1]:.6f}", flush=True)

    for case in namespace["PGE_CASES"]:
        print(f"Computing redshift sweep: {case['key']}", flush=True)
        series = namespace["plot_pge_case_vs_z"](case)
        serial = {}
        for alpha, (z, power, error) in series.items():
            np.testing.assert_allclose(z, [2.6, 3.6, 4.55], rtol=0, atol=1e-12)
            assert np.all(np.isfinite(power)) and np.all(error > 0)
            serial[str(alpha)] = dict(z=z, power_mpc3=power/unit**3,
                                     error_mpc3=error/unit**3)
        provenance["cases"][case["key"]]["redshift_sweep"] = serial
        shutil.copy2(ROOT / "figures" / case["z_filename"],
                     ROOT / "paper/figures" / case["z_filename"])
        plt.close("all")
        dump(OUT / "pge_validation.json", provenance)
        print(f"Saved redshift sweep {case['key']}", flush=True)
    provenance["checks_passed"] = True
    provenance["elapsed_seconds"] = time.monotonic() - start
    provenance["generated_figures"] = {
        case[field]: digest(ROOT / "figures" / case[field])
        for case in namespace["PGE_CASES"]
        for field in ("reion_filename", "gal_filename", "combined_filename", "z_filename")
    }
    dump(OUT / "pge_validation.json", provenance)
    print("Pge refresh complete", flush=True)


def plot_saved():
    """Reuse the completed numerical results without constructing a QLF model."""
    import matplotlib.pyplot as plt

    report = json.loads((OUT / "pge_validation.json").read_text())
    if not report.get("checks_passed"):
        raise RuntimeError("Finish the numerical refresh before plotting saved arrays")
    scientific_sources = [
        *sorted((ROOT / "core").glob("*.py")),
        *sorted((ROOT / "QLFmodel").glob("*.py")),
        ROOT / "analysis/pge_bandpowers.py", ROOT / "analysis/gas_completion.py",
    ]
    for path in scientific_sources:
        recorded = report["source_sha256"][str(path.relative_to(ROOT))]
        if digest(path) != recorded:
            raise RuntimeError(f"Scientific source changed since calculation: {path}")
    notebook = json.loads((ROOT / "paper figures.ipynb").read_text())
    original = json.loads((OUT / "notebook_source_before.json").read_text())
    executed = json.loads((OUT / "executed_notebook_sources.json").read_text())
    for index, source in executed.items():
        original[int(index)]["source"] = source.splitlines(keepends=True)
    original_signature = hashlib.sha256(json.dumps(
        original, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    namespace = {"__name__": "__survey_pge_replot__"}
    plt.show = lambda: None
    for i in [0, 2, 20, 21, 22, 23, 25]:
        source = "".join(notebook["cells"][i]["source"])
        if i == 23:
            source = source.split("# Alpha enters twice:")[0]
        exec(compile(source, f"paper figures.ipynb:cell{i}", "exec"), namespace)
    # These paths retrieve the exact numerical cache created by the recorded
    # execution. A miss must fail, rather than silently recompute a new forecast.
    namespace["_forecast_source_signature"]["notebook"] = original_signature
    original_load = namespace["load_forecast_cache"]

    def required_cache(*args, **kwargs):
        result = original_load(*args, **kwargs)
        if result is None:
            raise RuntimeError(f"Missing original numerical cache: {args[0]}")
        return result

    namespace["load_forecast_cache"] = required_cache
    unit = namespace["Mpc"]
    colors = namespace["xgfs"]
    for case in namespace["PGE_CASES"]:
        with np.load(OUT / f"{case['key']}_bands.npz") as saved:
            result = dict(saved)
        namespace["plot_pge_case"](case, result)
        series = []
        for alpha in namespace["PGE_Z_ALPHA_VALUES"]:
            values = report["cases"][case["key"]]["redshift_sweep"][str(alpha)]
            options = (dict(color=colors[2], linestyle="--", xoffset=0.04)
                       if alpha == 2.0 else dict(color=colors[0], linestyle="-"))
            series.append(dict(z=np.array(values["z"]),
                               y=np.array(values["power_mpc3"])[:, 1]*unit**3,
                               yerr=np.array(values["error_mpc3"])[:, 1]*unit**3,
                               xerr=np.array([0.5, 0.5, 0.45]),
                               label=fr"$\alpha={alpha}$", **options))
        namespace["plot_Pge_vs_z"](
            series, "figures", case["z_filename"], xlim=(2.0, 5.1), ylim=None,
            legend_title=r"$0.3<k<0.6\ \mathrm{Mpc}^{-1}$")
        for field in ("reion_filename", "gal_filename", "combined_filename", "z_filename"):
            shutil.copy2(ROOT / "figures" / case[field], ROOT / "paper/figures" / case[field])
            report["generated_figures"][case[field]] = digest(ROOT / "figures" / case[field])
        plt.close("all")
    report["plot_notebook_sha256"] = digest(ROOT / "paper figures.ipynb")
    report["plot_generator_sha256"] = digest(Path(__file__))
    plot_sources = [*scientific_sources, ROOT / "paper figures.ipynb",
                    Path(__file__).resolve(), ROOT / "analysis/plotstyle.py",
                    ROOT / "analysis/bandpower_plotting.py",
                    OUT / "executed_notebook_sources.json"]
    report["plot_source_sha256"] = {
        str(path.relative_to(ROOT)): digest(path) for path in plot_sources}
    report["scientific_sources_unchanged_since_calculation"] = True
    dump(OUT / "pge_validation.json", report)
    print("Replotted saved Pge arrays", flush=True)


if __name__ == "__main__":
    main()
