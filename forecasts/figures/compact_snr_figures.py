"""Compact lifetime and history SNR plots, using published-depth forecasts.

Run: MPLBACKEND=Agg python -m forecasts.figures.compact_snr_figures
The combined curve uses a tied helium amplitude plus a free gas amplitude.
The component curves fit both helium amplitudes plus the free gas amplitude.
"""
import argparse
import json
import numpy as np
from forecasts.snr.snr_grid import ROOT, digest
from forecasts.analysis.shared_background_forecast import CASES, NAMES
from forecasts.figures.scan_curves import scan_families, mass_grid, interpolate_families

OUT = ROOT / "output/forecasts/compact_snr_figures"
REPORT = ROOT / "output/forecasts/simple_noise_forecast/results.json"
COLORS = {"combined": "#242424", "one": "#245bb0", "two": "#c96714"}
LABELS = {"combined": "Combined helium", "one": "Bubble 1-halo", "two": "Bubble 2-halo"}


def _key(r):
    return (r["log10_tq_yr"], r["mass_msun"], r["alpha"], r["C"])


def render(report, kind):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator

    results = report["results"]
    cases = ("foreground", "no_foreground")
    result = {}
    combined = results["foreground"]["combined"][kind]
    _, central = scan_families(combined, kind)
    x = mass_grid(combined)
    for scenario in cases:
        combined = results[scenario]["combined"][kind]
        components = {_key(r): r for r in results[scenario]["components"][kind]}
        assert len(components) == len(combined)
        result[scenario] = {}
        groups, _ = scan_families(combined, kind)
        for case in CASES:
            values = {
                "combined": lambda row: row["forecasts"][case]["shared_total"],
                "one": lambda row: components[_key(row)]["forecasts"][case]["joint_free"]["one"],
                "two": lambda row: components[_key(row)]["forecasts"][case]["joint_free"]["two"],
            }
            result[scenario][case] = {
                name: interpolate_families(groups, x, get_value)
                for name, get_value in values.items()
            }
    for case in CASES:
        for name in COLORS:
            assert np.all(
                result["foreground"][case][name] <= result["no_foreground"][case][name] * (1 + 1e-9)
            )
    plt.rcParams.update(
        {
            "font.size": 16,
            "axes.labelsize": 16,
            "axes.titlesize": 15,
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(2, 3, figsize=(12, 9.3), sharex=True, sharey="col")
    fig.subplots_adjust(left=0.13, right=0.96, bottom=0.10, top=0.85, wspace=0.23, hspace=0.17)
    for j, case in enumerate(CASES):
        ymax = max(np.max(result[s][case]["combined"]) for s in cases)
        ymax = (
            max(ymax, max(np.max(result[s][case][name]) for s in cases for name in ("one", "two")))
            * 1.12
        )
        for i, scenario in enumerate(cases):
            ax = axes[i, j]
            curves = result[scenario][case]
            ax.axvspan(1e12, 1e13, color="#eaeaea", lw=0, zorder=0)
            ax.fill_between(
                10**x,
                curves["combined"].min(axis=0),
                curves["combined"].max(axis=0),
                color="#88a8c8",
                alpha=0.27,
                lw=0,
                zorder=1,
            )
            for name in ("combined", "one", "two"):
                ax.plot(10**x, curves[name][central], color=COLORS[name], lw=2.6, zorder=3)
            ax.set(xscale="log", xlim=(1e10, 1e13), ylim=(0, ymax))
            ax.set_xticks(10.0 ** np.arange(10, 14))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
            ax.grid(alpha=0.18, lw=0.6)
            ax.set_axisbelow(True)
            if i == 0:
                ax.set_title(NAMES[case].replace("ASO goal", "ASO"), fontweight="semibold", pad=9)
            else:
                ax.set_xlabel(r"$M_e$ [$M_\odot$]")
            if j == 0:
                ax.set_ylabel("Helium-amplitude SNR")
    for i, label in enumerate(("With foregrounds", "Without foregrounds")):
        p = axes[i, 0].get_position()
        fig.text(
            0.025,
            (p.y0 + p.y1) / 2,
            label,
            rotation=90,
            va="center",
            ha="center",
            fontsize=15,
            fontweight="semibold",
        )
    handles = [Line2D([], [], color=COLORS[n], lw=2.2) for n in ("combined", "one", "two")]
    labels = [LABELS[n] for n in ("combined", "one", "two")]
    handles.extend([Patch(facecolor="#88a8c8", alpha=0.27), Patch(facecolor="#eaeaea")])
    labels.extend(
        [
            "Combined range: sampled lifetimes"
            if kind == "lifetime"
            else "Combined range: six histories",
            r"Host masses $10^{12}$-$10^{13}\,M_\odot$",
        ]
    )
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.54, 0.99),
        ncol=3,
        frameon=False,
        fontsize=12.5,
        columnspacing=1.2,
        handlelength=2.1,
    )
    stem = "SNR_compact_" + kind
    for suffix in ("pdf", "png"):
        fig.savefig(OUT / (stem + "." + suffix), dpi=160)
    plt.close(fig)
    payload = {"mass_msun": 10**x}
    for scenario in cases:
        for case in CASES:
            for name in COLORS:
                payload[f"{scenario}_{case}_{name}"] = result[scenario][case][name]
    np.savez_compressed(OUT / (stem + "_data.npz"), **payload)
    return stem


def main(paper=False):
    OUT.mkdir(parents=True, exist_ok=True)
    report = json.loads(REPORT.read_text())
    assert report["complete"]
    for name, h in report["inputs"].items():
        assert digest(ROOT / name) == h, name
    stems = [render(report, kind) for kind in ("lifetime", "history")]
    (OUT / "manifest.json").write_text(
        json.dumps(
            dict(
                complete=True,
                input=str(REPORT.relative_to(ROOT)),
                input_sha256=digest(REPORT),
                generator="forecasts/figures/compact_snr_figures.py",
                generator_sha256=digest(__file__),
                scan_curves_sha256=digest(ROOT / "forecasts/figures/scan_curves.py"),
                model_stale_sources=report["stale_sources"],
                files={p.name: digest(p) for stem in stems for p in OUT.glob(stem + "*")},
            ),
            indent=2,
        )
        + "\n"
    )
    if paper:
        from forecasts.figures.plotstyle import copy_to_paper
        copy_to_paper(OUT, {stem + '.pdf': stem + '.pdf' for stem in stems})
    print("Rendered both compact figures in", OUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paper', action='store_true', help='copy the paper figures to paper/figures')
    main(paper=parser.parse_args().paper)
