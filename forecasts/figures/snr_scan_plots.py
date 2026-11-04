"""Render matching SNR plots from the reweighted lifetime and history scans."""
import numpy as np
from forecasts.analysis.shared_background_forecast import CASES, COLORS, NAMES
from forecasts.figures.scan_curves import scan_families, mass_grid, interpolate_families
from forecasts.figures.halo_component_figures import style, format_axis, COMPONENT_COLORS
from forecasts.snr.snr_grid import ROOT

OUT = ROOT / "output/forecasts/simple_noise_forecast/figures"


def render_combined(rows, kind, foregrounds=False):
    import matplotlib.pyplot as plt
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator

    plt.rcParams.update(
        {
            "font.size": 13.5,
            "axes.labelsize": 14,
            "axes.titlesize": 14,
            "legend.fontsize": 12,
            "xtick.labelsize": 12.5,
            "ytick.labelsize": 12.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    families, central = scan_families(rows, kind)
    x = mass_grid(rows)
    plotted = {"mass_msun": 10**x}
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.7), sharex=True, sharey="col")
    fig.subplots_adjust(left=0.105, right=0.975, bottom=0.105, top=0.77, wspace=0.24, hspace=0.19)
    for j, case in enumerate(CASES):
        ymax = max(r["forecasts"][case]["fixed"] for r in rows) * 1.13
        for i, scenario in enumerate(("fixed", "shared_total")):
            curves = interpolate_families(
                families, x, lambda row: row["forecasts"][case][scenario], rtol=1e-13
            )
            plotted[f"{case}_{scenario}"] = curves
            ax = axes[i, j]
            ax.axvspan(1e12, 1e13, facecolor=".90", edgecolor="none", zorder=0)
            ax.fill_between(
                10**x,
                curves.min(axis=0),
                curves.max(axis=0),
                color=COLORS[case],
                alpha=0.22,
                lw=0,
            )
            ax.plot(10**x, curves[central], color=COLORS[case], lw=2.3)
            if kind == "lifetime":
                ax.plot(10**x, curves[2], color=COLORS[case], lw=2.1, ls="--")
            ax.set(xscale="log", xlim=(1e10, 1e13), ylim=(0, ymax))
            ax.set_xticks(10.0 ** np.arange(10, 14))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
            ax.grid(alpha=0.19, lw=0.6)
            ax.set_axisbelow(True)
            if i == 0:
                ax.set_title(NAMES[case], pad=12, color=COLORS[case], fontweight="semibold")
            else:
                ax.set_xlabel(r"$M_e$ [$M_\odot$]")
            if j == 0:
                ax.set_ylabel("Helium-amplitude SNR")
        assert np.all(plotted[f"{case}_shared_total"] <= plotted[f"{case}_fixed"] * (1 + 1e-12))
    for i, label in enumerate(("Background fixed", "One background amplitude free")):
        p = axes[i, 0].get_position()
        fig.text(
            0.022,
            (p.y0 + p.y1) / 2,
            label,
            rotation=90,
            va="center",
            ha="center",
            fontsize=13,
            fontweight="semibold",
        )
    model_span = tuple(Patch(facecolor=COLORS[c], alpha=0.22, edgecolor="none") for c in CASES)
    handles = [
        Line2D([], [], color=".25", lw=2.3),
        model_span,
        Patch(facecolor=".90", edgecolor="none"),
    ]
    labels = [
        r"$t_q=10^4$ yr" if kind == "lifetime" else r"$\alpha=2.3$, $\bar C=2$",
        r"Sampled lifetimes: $10^4$-$10^8$ yr" if kind == "lifetime" else "Six sampled histories",
        r"Host masses: $10^{12}$-$10^{13}\,M_\odot$",
    ]
    if kind == "lifetime":
        handles.insert(1, Line2D([], [], color=".25", lw=2.1, ls="--"))
        labels.insert(1, r"$t_q=10^6$ yr")
    title = (
        r"Helium separation from ordinary gas: $\alpha=2.3$, $\bar C=2$"
        if kind == "lifetime"
        else r"Helium separation from ordinary gas: $t_q=10^4$ yr"
    )
    fig.suptitle(title + ("" if foregrounds else " — instrument noise only"), y=0.975, fontsize=16)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.55, 0.935),
        ncol=2,
        frameon=False,
        handlelength=3,
        columnspacing=2,
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.12)},
    )
    stem = (
        "SNR_shared_background_" if foregrounds else "SNR_shared_background_no_foregrounds_"
    ) + kind
    fig.savefig(OUT / (stem + ".pdf"))
    fig.savefig(OUT / (stem + ".png"), dpi=160)
    plt.close(fig)
    np.savez_compressed(OUT / (stem + "_data.npz"), **plotted)
    return stem


def render_components(rows, kind, foregrounds=False):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    style()
    families, reference = scan_families(rows, kind)
    x = mass_grid(rows)
    plotted = {"mass_msun": 10**x}
    fig, axes = plt.subplots(3, 3, figsize=(12, 10), sharex=True, sharey="col")
    fig.subplots_adjust(left=0.15, right=0.98, bottom=0.08, top=0.82, wspace=0.24, hspace=0.19)
    for j, case in enumerate(CASES):
        ymax = max(r["forecasts"][case]["conditional"][h] for r in rows for h in ("one", "two"))
        for i, mode in enumerate(("conditional", "joint_fixed", "joint_free")):
            ax = axes[i, j]
            format_axis(ax, ymax)
            for h, color in COMPONENT_COLORS.items():
                curves = interpolate_families(
                    families, x, lambda row: row["forecasts"][case][mode][h]
                )
                plotted[f"{case}_{mode}_{h}"] = curves
                ax.fill_between(
                    10**x, curves.min(axis=0), curves.max(axis=0), color=color, alpha=0.22, lw=0
                )
                ax.plot(10**x, curves[reference], color=color, lw=2.3)
                if kind == "lifetime":
                    ax.plot(10**x, curves[2], color=color, lw=2.1, ls="--")
            if i == 0:
                ax.set_title(NAMES[case], pad=12, fontsize=13, fontweight="semibold")
            if i == 2:
                ax.set_xlabel(r"$M_e$ [$M_\odot$]")
            if j == 0:
                ax.set_ylabel("Bubble-amplitude SNR")
    for i, label in enumerate(
        (
            "Other helium fixed\nBackground fixed",
            "Other helium free\nBackground fixed",
            "Other helium free\nBackground free",
        )
    ):
        p = axes[i, 0].get_position()
        fig.text(
            0.035,
            (p.y0 + p.y1) / 2,
            label,
            rotation=90,
            va="center",
            ha="center",
            fontsize=12.5,
            fontweight="semibold",
        )
    handles = [Line2D([], [], color=c, lw=2.3) for c in COMPONENT_COLORS.values()]
    labels = ["Bubble 1h", "Bubble 2h"]
    handles += [
        Line2D([], [], color=".25", lw=2.3),
        Patch(facecolor=".6", alpha=0.22),
        Patch(facecolor=".90"),
    ]
    labels += [
        r"$t_q=10^4$ yr" if kind == "lifetime" else r"$\alpha=2.3$, $\bar C=2$",
        "Five sampled lifetimes" if kind == "lifetime" else "Six sampled histories",
        r"Host masses: $10^{12}$-$10^{13}\,M_\odot$",
    ]
    if kind == "lifetime":
        handles.insert(3, Line2D([], [], color=".25", lw=2.1, ls="--"))
        labels.insert(3, r"$t_q=10^6$ yr")
    fig.suptitle(
        r"Separate bubble components: "
        + (r"$\alpha=2.3$, $\bar C=2$" if kind == "lifetime" else r"$t_q=10^4$ yr")
        + ("" if foregrounds else " — instrument noise only"),
        y=0.975,
        fontsize=16,
    )
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.56, 0.94),
        ncol=3,
        frameon=False,
        fontsize=11.5,
    )
    stem = (
        "SNR_components_three_rows_" if foregrounds else "SNR_components_three_rows_no_foregrounds_"
    ) + kind
    fig.savefig(OUT / (stem + ".pdf"))
    fig.savefig(OUT / (stem + ".png"), dpi=150)
    plt.close(fig)
    np.savez_compressed(OUT / (stem + "_data.npz"), **plotted)
