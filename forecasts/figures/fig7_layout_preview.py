"""Render Figure 7 and layout previews using saved bandpowers.

The left panels show reionization alone and the right panels gas alone.
Run with MPLBACKEND=Agg python -m forecasts.figures.fig7_layout_preview.
Add --legend-preview for individual axes and upper-right legends inside
the left panels, with extra x- and y-axis space.
Add --separate-components to draw gas and reionization as individual curves
in the right panels, with the total shown only as bandpowers.
Add --paper to copy the approved legend layout into the manuscript.
Without --paper, only preview artifacts under output/pdf (or --output-dir)
are written.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
from matplotlib.scale import scale_factory
from matplotlib.ticker import FixedLocator, LogFormatterSciNotation, NullFormatter
import numpy as np

from core.my_units import Mpc
from forecasts.figures.bandpower_plotting import model_matched_bin_centers


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "output/forecasts/foreground_free_paper"
OUTPUT = ROOT / "output/pdf/figure7_layout_preview"
CASES = (("vro_aso", "VRO / ASO"),
         ("mm_aso", "MegaMapper / ASO"),
         ("mm_hd", "MegaMapper / CMB-HD"))
BLUE, RED, GREEN, GRAY, BLACK = "#4053d3", "#b51d14", "#008a46", "0.43", "0.15"
CURVE_WIDTHS = {BLUE: 0.8, RED: 0.8, GREEN: 1.3, GRAY: 1.05}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(legend_preview=False, paper=False, separate=False, output_dir=None):
    legend_preview = legend_preview or paper or separate
    name = ("figure7_separate_preview" if separate else
            "figure7_legend_preview" if legend_preview else OUTPUT.name)
    output = (Path(output_dir) if output_dir else OUTPUT.parent) / name
    inputs = [DATA / "bands.json", *(DATA / f"bands_{case}.npz" for case, _ in CASES)]
    original_inputs = {str(path.relative_to(ROOT)): digest(path) for path in inputs}
    manuscript_files = [ROOT / "paper/draft new.tex", ROOT / "paper/compiled_paper.pdf",
                        *sorted((ROOT / "paper/figures").glob("pge_*instrument*.pdf"))]
    manuscript_files = [path for path in manuscript_files if path.is_file()]
    original_manuscript = {str(path.relative_to(ROOT)): digest(path) for path in manuscript_files}
    report = json.loads((DATA / "bands.json").read_text())
    assert report["complete"]
    if paper:
        from forecasts.paper.lifetime_benchmark import LOG10_TQ_YR, verify
        assert report.get("log10_tq_yr") == LOG10_TQ_YR
        verify(report["inputs"])
    for name, expected in report.get("files", {}).items():
        assert digest(DATA / name) == expected, name
    edges = np.asarray(report["display_scale_edges_mpc"])

    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 9,
        "axes.labelsize": 10, "axes.titlesize": 10,
        "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.linewidth": 0.6, "lines.linewidth": 0.8,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    if legend_preview:
        fig, axes = plt.subplots(3, 2, figsize=(7.05, 7.3))
        fig.subplots_adjust(left=0.105, right=0.985, bottom=0.075, top=0.96,
                            wspace=0.36, hspace=0.45)
    else:
        fig, axes = plt.subplots(3, 2, figsize=(7.05, 6.55), sharex=True)
        fig.subplots_adjust(left=0.18, right=0.985, bottom=0.085, top=0.945,
                            wspace=0.32, hspace=0.08)
    curve_handles = {}

    for row, (case, survey) in enumerate(CASES):
        with np.load(DATA / f"bands_{case}.npz") as saved:
            d = {name: saved[name] for name in saved.files}
        k = d["fine_k"] * Mpc
        one, two = d["fine_one"] / Mpc**3, d["fine_two"] / Mpc**3
        reion = one + two
        gas = (d["fine_gas_one"] + d["fine_gas_two"]) / Mpc**3
        band_reion = (d["one"] + d["two"]) / Mpc**3
        band_gas = (d["gas_one"] + d["gas_two"]) / Mpc**3
        errors = d["delta"] / Mpc**3

        for column, ax in enumerate(axes[row]):
            ax.set_xscale("log")
            if column == 0:
                scale_name, scale_options = "symlog", {"linthresh": 10}
                curves = ((reion, BLUE, "-"), (one, GREEN, ":"),
                          (two, RED, "--"), (d["fine_top"] / Mpc**3, GRAY, "-"))
                band, reference, point_color = band_reion, reion, BLUE
            elif separate:
                # Components as curves; the measured total only as bandpowers.
                scale_name, scale_options = "symlog", {"linthresh": 10}
                curves = ((reion, BLUE, "-"), (gas, RED, "--"))
                band, reference, point_color = band_gas + band_reion, gas + reion, BLACK
            else:
                # Gas alone: the same forecast errors apply, as they do not
                # depend on the fiducial spectrum.
                scale_name, scale_options = "log", {}
                curves = ((gas, RED, "-"),)
                band, reference, point_color = band_gas, gas, RED
            split = separate and column == 1

            # Preserve the current model-matched marker positions and bin edges.
            centers = model_matched_bin_centers(
                edges, k, reference, band,
                power_transform=scale_factory(scale_name, ax.yaxis, **scale_options).get_transform().transform)
            valid = ~np.isposinf(errors)
            points = ax.errorbar(centers[valid], band[valid], yerr=errors[valid],
                                 xerr=np.vstack((centers - edges[:-1], edges[1:] - centers))[:, valid],
                                 fmt="o", color=point_color, markersize=2.7,
                                 capsize=0, elinewidth=0.65, zorder=3)
            curve_handles[row, column] = [
                ax.plot(k, values, color=color, linestyle=style,
                        linewidth=CURVE_WIDTHS[color])[0]
                for values, color, style in curves]
            # Match the manuscript renderer's autoscaling order.
            ax.set_yscale(scale_name, **scale_options)
            if column == 0 or split:
                ax.axhline(0, color="0.55", linewidth=0.45, zorder=0)
            if column == 1 and not split:
                ticks = [50, 100, 200, 500, 1000] if case == "vro_aso" else [100, 200, 500, 1000, 2000]
                ax.yaxis.set_major_locator(FixedLocator(ticks))
                ax.yaxis.set_major_formatter(LogFormatterSciNotation(
                    labelOnlyBase=False, minor_thresholds=(np.inf, np.inf)))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.set_xlim(0.14, 1.3)
            ax.set_xticks([0.2, 0.3, 0.4, 0.6, 0.8, 1.0],
                          labels=["0.2", "0.3", "0.4", "0.6", "0.8", "1.0"])
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.tick_params(axis="both", which="both", direction="in", width=0.6)
            ax.tick_params(axis="x", labelbottom=(legend_preview or row == 2), top=True)
            ax.grid(which="major", color="0.82", linewidth=0.4, alpha=0.8)
            ax.set_axisbelow(True)
            if legend_preview:
                ax.set_title(survey, fontsize=9, pad=5)
                ax.set_xlabel(r"$k$ [Mpc$^{-1}$]", fontsize=9, labelpad=2)
                quantity = (r"P_{ge}" if split else
                            r"P_{ge}^{\rm reion}" if column == 0 else r"P_{ge}^{\rm gas}")
                ax.set_ylabel(rf"${quantity}$ [Mpc$^3$]", fontsize=9, labelpad=2)
                if split:
                    low, high = ax.get_ylim()
                    ax.set_ylim(low, high * 4)
                    ax.set_xlim(0.14, 1.8)
                    ax.set_xticks([0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.5],
                                  labels=["0.2", "0.3", "0.4", "0.6", "0.8", "1.0", "1.5"])
                    ax.legend([curve_handles[row, column][1], curve_handles[row, column][0], points],
                              ["gas", "reionization", "gas + reionization"],
                              loc="upper right", fontsize=8,
                              handlelength=1.4, handletextpad=0.5,
                              labelspacing=0.25, borderpad=0.4, framealpha=0.95)
                elif column == 0:
                    low, high = ax.get_ylim()
                    ax.set_ylim(low, high * 2)
                    ax.set_xlim(0.14, 1.8)
                    ax.set_xticks([0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.5],
                                  labels=["0.2", "0.3", "0.4", "0.6", "0.8", "1.0", "1.5"])
                    ax.legend([curve_handles[row, column][i] for i in (0, 3, 1, 2)],
                              ["total (tanh)", "total (top-hat)", "1-halo", "2-halo"],
                              loc="upper right", fontsize=8,
                              handlelength=1.4, handletextpad=0.5,
                              labelspacing=0.25, borderpad=0.4, framealpha=0.95)
                else:
                    ax.legend(curve_handles[row, column], ["gas only"],
                              loc="upper right", fontsize=8,
                              handlelength=1.4, handletextpad=0.5,
                              labelspacing=0.25, borderpad=0.4, framealpha=0.95)

        if not legend_preview:
            position = axes[row, 0].get_position()
            fig.text(0.072, (position.y0 + position.y1) / 2, survey,
                     rotation=90, ha="center", va="center", fontsize=9.5)

    if not legend_preview:
        axes[0, 0].set_title("Reionization only", pad=8)
        axes[0, 1].set_title("Gas only", pad=8)
        fig.text(0.02, 0.515, r"$P_{ge}$ [Mpc$^3$]", rotation=90,
                 ha="center", va="center", fontsize=10)
        fig.text(0.5825, 0.018, r"$k$ [Mpc$^{-1}$]", ha="center", va="bottom", fontsize=10)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".pdf"))
    fig.savefig(output.with_suffix(".png"), dpi=200)
    plt.close(fig)
    assert original_inputs == {str(path.relative_to(ROOT)): digest(path) for path in inputs}
    assert original_manuscript == {str(path.relative_to(ROOT)): digest(path) for path in manuscript_files}
    paper_figure = ROOT / "paper/figures/pge_instrument_grid.pdf"
    if paper:
        shutil.copy2(output.with_suffix(".pdf"), paper_figure)
    output.with_suffix(".validation.json").write_text(json.dumps({
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(Path(__file__).resolve().relative_to(ROOT)),
        "input_sha256": original_inputs,
        "numerical_inputs_unchanged": True,
        "manuscript_assets_unchanged": not paper,
        "paper_figure": str(paper_figure.relative_to(ROOT)) if paper else None,
        "model_line_width_pt": {"blue": CURVE_WIDTHS[BLUE], "red": CURVE_WIDTHS[RED],
                                "green": CURVE_WIDTHS[GREEN], "gray": CURVE_WIDTHS[GRAY]},
        "curve_colors": {"blue": BLUE, "red": RED, "green": GREEN, "gray": GRAY},
        "right_panels": ("Gas and reionization curves drawn individually on a symlog axis; total shown as bandpowers."
                         if separate else "Gas-only curve and bandpowers on a log axis."),
        "layout": ("Individual axes and titles; legends in each left panel's upper-right corner, with x maximum 1.8 and doubled upper y limits. Right panels retain their original limits."
                   if legend_preview else
                   "Three rows, two columns; shared x axis; bottom ticks and one x label; no legends; survey labels at left."),
        "visual_review": "pending",
    }, indent=2) + "\n")
    print(output.with_suffix(".pdf"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legend-preview", action="store_true")
    parser.add_argument("--separate-components", action="store_true")
    parser.add_argument("--paper", action="store_true")
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    main(legend_preview=args.legend_preview, paper=args.paper,
         separate=args.separate_components, output_dir=args.output_dir)
