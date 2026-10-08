"""Render saved primary-survey broad bands with the current notebook labels.

Keeps the actual numerical source provenance of refresh_pge_figures separate
from current plotting provenance; no numerical cache is relabeled as new.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/he-pge-refresh-mpl")


def main():
    import numpy as np
    import matplotlib.pyplot as plt
    path = ROOT/"output/main_pge_refresh/results.json"
    report = json.loads(path.read_text())
    notebook = json.loads((ROOT/"paper figures.ipynb").read_text())
    namespace = {"__name__": "__replot_pge_bands__", "PGE_FIDUCIAL_ALPHA": 2.3,
                 "PGE_Z_ALPHA_VALUES": [2.0, 2.3]}
    for index in (0, 2, 20, 25):
        exec("".join(notebook["cells"][index]["source"]), namespace)
    report["plotting_notebook_source_sha256"] = namespace["_notebook_source_digest"]()
    report["plotting_generator"] = str(Path(__file__).relative_to(ROOT))
    report["plotting_generator_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    namespace["_forecast_source_signature"] = report["scientific_sources"]
    namespace["pge_alpha_data_file"] = lambda alpha: str(
        Path("QLFmodel/data_files")/f"Nb_tq_4_Me_12.0_C_2_alpha_{alpha:.1f}.csv")
    namespace["model_headline_tanh"] = None
    report["figures"] = []
    for case in namespace["PGE_CASES"]:
        with np.load(ROOT/f"output/main_pge_refresh/bands_{case['key']}.npz") as saved:
            result = dict(saved)
        namespace["plot_pge_case"](case, result)
        for key in ("reion_filename", "gal_filename", "combined_filename"):
            filename = case[key]
            shutil.copy2(ROOT/"figures"/filename, ROOT/"paper/figures"/filename)
            report["figures"].append(dict(filename=filename,
                sha256=hashlib.sha256((ROOT/"figures"/filename).read_bytes()).hexdigest()))
        plt.close("all")
    report["broad_figures_complete"] = True
    report["remaining_stages"] = ["analysis/refresh_pge_redshift.py", "analysis/refresh_pge_separation.py"]
    path.write_text(json.dumps(report, indent=2)+"\n")
    print("Replotted all nine broad-band panels with current labels", flush=True)


if __name__ == "__main__":
    main()
