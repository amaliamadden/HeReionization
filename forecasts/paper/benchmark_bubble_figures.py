"""Regenerate Figures 2(b), 4 and 5 from the paper notebook's current cells.

This executes only the QLF and bubble-illustration cells. The notebook's
separate exploratory forecast outputs are not claimed to have been rerun.
"""
import base64
import io
import json
from pathlib import Path
import shutil

from forecasts.snr.snr_grid import ROOT, digest, source_provenance
from forecasts.paper.lifetime_benchmark import LOG10_TQ_YR, OUT, save


def main():
    import matplotlib.pyplot as plt
    from test_notebooks.generate_manifest import build_partial_manifest

    path = ROOT / "test_notebooks/paper figures.ipynb"
    notebook = json.loads(path.read_text())
    namespace = {"__name__": "__main__"}
    executed = []
    outputs = {6: "weighted_phibol.pdf", 15: "NbV.pdf", 16: "pbR.pdf"}
    for index in (0, 1, 2, 4, 6, 14, 15, 16):
        if index == 6:
            # Figure 2(a) is unchanged; use its luminosity/redshift grids only.
            setup = "".join(notebook["cells"][5]["source"]).split("plot_qlf(")[0]
            exec(compile(setup, f"{path}:cell-5-setup", "exec"), namespace)
        print("Executing bubble-figure cell", index, flush=True)
        cell = notebook["cells"][index]
        exec(compile("".join(cell["source"]), f"{path}:cell-{index}", "exec"), namespace)
        executed.append(index)
        cell["execution_count"] = None
        cell["outputs"] = []
        if index in outputs:
            image = io.BytesIO()
            plt.gcf().savefig(image, format="png", dpi=120)
            cell["outputs"] = [{"output_type": "display_data", "metadata": {}, "data": {
                "image/png": base64.b64encode(image.getvalue()).decode("ascii"),
                "text/plain": [f"Regenerated {outputs[index]} at t_q=10^{LOG10_TQ_YR} yr"]}}]
            shutil.copy2(ROOT / "test_notebooks/figures" / outputs[index], ROOT / "paper/figures" / outputs[index])
            plt.close("all")
    # Partial execution is explicit; the source hash below includes these outputs.
    path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False)+"\n")
    sources = {**source_provenance(), str(path.relative_to(ROOT)): digest(path),
               str(Path(__file__).relative_to(ROOT)): digest(Path(__file__)),
               "forecasts/paper/lifetime_benchmark.py": digest(ROOT / "forecasts/paper/lifetime_benchmark.py"),
               "forecasts/figures/plotstyle.py": digest(ROOT / "forecasts/figures/plotstyle.py")}
    for case in namespace["BUBBLE_RADIUS_CASES"]:
        data = ROOT / case["data_file"]
        sources[str(data.relative_to(ROOT))] = digest(data)
    generated = {name: digest(ROOT / "test_notebooks/figures" / name) for name in outputs.values()}
    evidence = OUT / "bubble_figures.json"
    save(evidence, dict(complete=True, log10_tq_yr=LOG10_TQ_YR, executed_cells=executed,
        sources=sources, outputs=generated,
        checks=dict(radius_axis_at_1e12_lsun_mpc=float(namespace["Rq"](1e12)),
                    radius_axis_inverse_at_1e12_lsun=float(namespace["inv_Rq"](namespace["Rq"](1e12))),
                    episode_lifetimes=[r["log10_tq_yr"] for r in namespace["figure4_curves"]],
                    radius_lifetimes=sorted({r["log10_tq_yr"] for r in namespace["figure5_curves"]}),
                    radius_pdf_probabilities=[r["probability"] for r in namespace["figure5_curves"]])))
    ledger = dict(runs=[dict(id="fiducial-tq5-bubble-figures",
        drivers=[str(Path(__file__).relative_to(ROOT)), str(path.relative_to(ROOT))],
        evidence=[str(evidence.relative_to(ROOT))], sources=sources, outputs=generated,
        execution="selected_notebook_cells", notebook_cells=executed,
        numerical_resolution=dict(radius_pdf_dV_mpc3=.25, radius_pdf_nV=2**24))])
    manifest = build_partial_manifest(ledger)
    manifest["notebook_execution"] = dict(
        path=str(path.relative_to(ROOT)), mode="selected_cells", cells=executed,
        note="The listed cells were executed by the bubble-figure driver; other notebook outputs retain their earlier execution history.")
    save(ROOT / "test_notebooks/figures/generation_manifest.json", manifest)
    print("Updated bubble figures and partial-execution provenance", flush=True)


if __name__ == "__main__":
    main()
