"""Render the paper's instrument-noise-only forecasts from saved model inputs.

Run with ``MPLBACKEND=Agg python -m forecasts.paper.foreground_free_figures``.
The validated 10^5-yr benchmark provides the history scan and band signals;
the broader saved lifetime scan and existing galaxy covariance are reused.
"""
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d

from forecasts.snr.snr_grid import ROOT, digest
from forecasts.paper.lifetime_benchmark import LOG10_TQ_YR, OUT as BENCHMARK, verified_report, verify

OUT = ROOT / "output/forecasts/foreground_free_paper"
PAPER = ROOT / "paper/figures"
CASE_ORDER = ("mm_hd", "mm_aso", "vro_aso", "vro_so")


def bandpowers():
    from core import kszfunctions as ksz
    from core.gasprofile import cached_gas_spectra
    from core.my_units import Mpc
    from core.preamble import H
    from core.surveyclass import VRO, megamapper, CMB_HD, CMB_experiment, aso_goal_instrument
    from forecasts.common.bandpower_utils import (combine_bandpowers, display_redshift_edges,
                                                  interval_slices, paper_display_bins, redshift_grid)
    from forecasts.common.io_utils import read_npz, save_json
    from forecasts.figures import aso_goal_figures
    from forecasts.survey.redshift_covariance import integral
    from forecasts.snr.snr_grid import resolve_saved_path

    from forecasts.snr.snr_grid import source_provenance
    # New benchmark signals; unchanged band layout and galaxy covariances.
    signals_dir = BENCHMARK / "band_signals"
    baseline = ROOT / "output/forecasts/aso_foregrounds"
    signal_report = json.loads((signals_dir / "bands.json").read_text())
    assert signal_report["complete"] and signal_report["sources"] == source_provenance()
    assert signal_report["log10_tq_yr"] == LOG10_TQ_YR
    verify(signal_report["inputs"])
    old = json.loads((baseline / "bands.json").read_text())
    assert old["complete"] and old["sources"] == source_provenance()
    report = {key: old[key] for key in ("sources", "subbin_edges")}
    report["complete"] = True
    report["log10_tq_yr"] = LOG10_TQ_YR
    report["inputs"] = {**signal_report["inputs"],
                       str((signals_dir / "bands.json").relative_to(ROOT)): digest(signals_dir / "bands.json"),
                       str(Path(__file__).relative_to(ROOT)): digest(Path(__file__))}
    grids = [np.asarray(g) for g in report["subbin_edges"]]
    _, nodes, centers, indices = redshift_grid(grids)
    _, bins, _ = ksz._build_short_mode_grid(0.15 / Mpc, 1.2 / Mpc, 24, 30)
    kc = np.exp(np.mean(np.log(bins), axis=1))
    coefficients = {}
    history = verified_report()
    for alpha in (2.0, 2.3):
        row = next(r for r in history["history_models"] if r["alpha"] == alpha and r["C"] == 2 and r["mass_msun"] == 1e12)
        cache = resolve_saved_path(ROOT / row["component_cache_file"])
        assert digest(cache) == row["component_cache_sha256"]
        z = np.unique(np.loadtxt(resolve_saved_path(ROOT / row["data_file"]), delimiter=",", skiprows=1, usecols=(2,)))[::-1]
        coefficients[alpha] = interp1d(z, read_npz(cache)["coefficient"], bounds_error=True)(nodes)
    aso = aso_goal_instrument()
    five_channel_aso = CMB_experiment(aso.DeltaT[1:], aso.theta[1:])
    cmbs = {"vro_aso": five_channel_aso, "mm_aso": five_channel_aso, "mm_hd": CMB_HD}
    report["cases"] = {}
    report["noise_model"] = "Instrument noise only; CMB and kSZ retained."
    report["display_redshift_edges"] = display_redshift_edges(grids)
    report["display_scale_edges_mpc"] = np.geomspace(0.15, 1.2, 25)[[0, 6, 12, 18, 21, 24]].tolist()
    report["sweep_scale_range_mpc"] = [0.3, 0.6]
    for case, survey in (("vro_aso", VRO), ("mm_aso", megamapper), ("mm_hd", megamapper)):
        tag = "vro" if case.startswith("vro") else "mm"
        parent = "vro_aso" if tag == "vro" else "mm_aso"
        covariance_path = baseline / f"{tag}_band_redshift_covariance.npz"
        assert digest(covariance_path) == old["covariance_sha256"][covariance_path.name]
        report["inputs"][str(covariance_path.relative_to(ROOT))] = digest(covariance_path)
        cov = read_npz(covariance_path)
        cov.pop("identity", None)
        joint = integral(nodes, bins, cov, cmbs[case], scatter=0.03 if tag == "vro" else 0.0)
        observed = joint / H(nodes)[:, None]
        errors = {}
        for alpha in (2.0, 2.3):
            info = np.array([-survey.fsky / (3 * np.pi**2) * np.trapz(
                observed[ix] * coefficients[alpha][ix, None]**2, nodes[ix], axis=0) for ix in indices])
            assert np.all(np.isfinite(info)) and np.all(info >= 0)
            errors[alpha] = np.divide(1, np.sqrt(info), out=np.full_like(info, np.inf), where=info > 0)
        signals = {(alpha, profile): {**read_npz(signals_dir / f"{parent}_signal_{alpha}_{profile}.npz", exclude=("identity",)), "error": errors[alpha]}
                   for alpha, profile in ((2.3, "tanh"), (2.3, "top_hat"), (2.0, "tanh"))}
        gas = cached_gas_spectra(kc, centers[interval_slices(grids)[1]][::-1], survey)
        result, _ = combine_bandpowers(signals, gas, grids, read_npz(baseline / f"bands_{case}.npz"))
        report["inputs"][str((baseline / f"bands_{case}.npz").relative_to(ROOT))] = digest(baseline / f"bands_{case}.npz")
        result, sweep = paper_display_bins(signals, gas, result, grids)
        np.savez_compressed(OUT / f"bands_{case}.npz", **result)
        report["cases"][case] = sweep
        print("Reweighted bandpowers:", case, flush=True)
    report["inputs"][str((baseline / "bands.json").relative_to(ROOT))] = digest(baseline / "bands.json")
    report["files"] = {f"bands_{case}.npz": digest(OUT / f"bands_{case}.npz")
                       for case in report["cases"]}
    save_json(OUT / "bands.json", report)
    aso_goal_figures.OUT = OUT
    aso_goal_figures.FIG = OUT / "figures"
    # This renderer's flag selects all three surveys; filenames are renamed below.
    aso_goal_figures.FOREGROUNDS = True
    aso_goal_figures.pge()
    for path in aso_goal_figures.FIG.glob("*.pdf"):
        if path.name.startswith("pge_gas_"):
            continue
        import shutil
        shutil.copy2(path, PAPER / path.name.replace("_fg", "_instrument"))
    from forecasts.figures.fig7_layout_preview import main as render_figure7
    render_figure7(paper=True)


def scans():
    """Render the combined lifetime and reionization-history scan."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator
    from forecasts.figures.scan_curves import scan_families, mass_grid, interpolate_families

    source = verified_report()
    report = source["results"]["no_foreground"]
    names=['MegaMapper / CMB-HD','MegaMapper / ASO','VRO / ASO','VRO / SO']
    colors={'combined':'#242424','one':'#245bb0','two':'#c96714'}
    key=lambda r: (r['log10_tq_yr'],r['mass_msun'],r['alpha'],r['C'])
    results={}
    for kind in ('lifetime','history'):
        rows=report['combined'][kind]
        components={key(r):r for r in report['components'][kind]}
        groups,central=scan_families(rows,kind,reference_lifetime=LOG10_TQ_YR)
        x=mass_grid(rows)
        results[kind]={}
        if kind == 'lifetime':
            benchmark_index = next(i for i, group in enumerate(groups) if group[0]['log10_tq_yr'] == 6)
        for case in CASE_ORDER:
            getters={'combined':lambda r:r['forecasts'][case]['shared_total'],
                     'one':lambda r:components[key(r)]['forecasts'][case]['joint_free']['one'],
                     'two':lambda r:components[key(r)]['forecasts'][case]['joint_free']['two']}
            results[kind][case]=(central,{name:interpolate_families(groups,x,get) for name,get in getters.items()},x)
    ymax=1.12*max(np.max(results[k][c][1][n]) for k in results for c in CASE_ORDER for n in colors)
    # Match the other paper plots' approximately 9 pt text after placement.
    from forecasts.figures.plotstyle import PAPER_FONTSIZE, PAPER_TEXTWIDTH_IN
    fontsize = PAPER_FONTSIZE * 14 / PAPER_TEXTWIDTH_IN
    plt.rcParams.update({'font.size': fontsize, 'axes.labelsize': fontsize,
                         'axes.titlesize': fontsize, 'xtick.labelsize': fontsize,
                         'ytick.labelsize': fontsize, 'pdf.fonttype': 42})
    fig,axes=plt.subplots(2,4,figsize=(14,8.2),sharex=True,sharey=True)
    fig.subplots_adjust(left=.095,right=.99,bottom=.16,top=.92,wspace=0,hspace=.11)
    for row,kind in enumerate(('lifetime','history')):
        for col,(case,ax) in enumerate(zip(CASE_ORDER,axes[row])):
            central,curves,x=results[kind][case]
            ax.axvspan(1e12,1e13,color='#eaeaea',lw=0,zorder=0)
            ax.fill_between(10**x,curves['combined'].min(axis=0),curves['combined'].max(axis=0),color='#88a8c8',alpha=.27,lw=0,zorder=1)
            for name in colors:
                ax.plot(10**x,curves[name][central],color=colors[name],lw=2.2,zorder=3)
                if row == 0:
                    _, benchmark, benchmark_x = results['lifetime'][case]
                    ax.plot(10**benchmark_x, benchmark[name][benchmark_index], color=colors[name], lw=1.9, ls='--', zorder=3)
            ax.set(xscale='log',xlim=(1e10,1e13),ylim=(0,ymax))
            ax.set_xticks(10.**np.arange(10,14))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5,min_n_ticks=3))
            ax.tick_params(axis='x', pad=7)
            ax.tick_params(axis='y', pad=8)
            ax.grid(alpha=.18,lw=.6)
            ax.set_axisbelow(True)
            if row==0: ax.set_title(names[col],pad=9)
            else: ax.set_xlabel(r'$M_e$ [$M_\odot$]')
        axes[row,0].text(.035,.94,'Lifetime scan' if row==0 else 'History scan',transform=axes[row,0].transAxes,ha='left',va='top',fontsize=fontsize,bbox={'facecolor':'white','edgecolor':'none','alpha':.88,'pad':3})
    fig.text(.025, .54, 'Helium-amplitude SNR', rotation='vertical',
             ha='center', va='center', fontsize=fontsize)
    fig.canvas.draw()
    for ax in axes[1,:-1]: ax.get_xticklabels()[-1].set_visible(False)
    component_handles = [Line2D([], [], color=colors[n], lw=2.2) for n in ('combined', 'one', 'two')]
    fig.legend(component_handles, ['Combined helium', 'Bubble 1-halo', 'Bubble 2-halo'],
               loc='upper left', bbox_to_anchor=(.095, .08),
               frameon=False, fontsize=fontsize, handlelength=2)
    lifetime_handles = [Line2D([], [], color='#444444', lw=2.0, ls=style) for style in ('-', '--')]
    fig.legend(lifetime_handles, [rf'$t_q=10^{{{LOG10_TQ_YR}}}$ yr', r'$t_q=10^6$ yr'],
               loc='upper left', bbox_to_anchor=(.35, .08),
               frameon=False, fontsize=fontsize, handlelength=2)
    shading_handles = [Patch(facecolor='#88a8c8', alpha=.27), Patch(facecolor='#eaeaea')]
    fig.legend(shading_handles,
               ['Combined ranges', r'Host masses $10^{12}$–$10^{13}\,M_\odot$'],
               loc='upper left', bbox_to_anchor=(.56, .08),
               frameon=False, fontsize=fontsize, handlelength=2)
    fig.savefig(PAPER / "SNR_instrument_scans.pdf", bbox_inches="tight")
    fig.savefig(OUT / "SNR_instrument_scans.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    plotted = {}
    for kind, cases in results.items():
        for case, (central, curves, x) in cases.items():
            prefix = f"{kind}_{case}"
            plotted[prefix + "_mass_msun"] = 10**x
            plotted[prefix + "_central_index"] = central
            for component, values in curves.items():
                plotted[prefix + "_" + component] = values
    np.savez_compressed(OUT / "SNR_instrument_scans_data.npz", **plotted)
    metadata = dict(log10_tq_yr=LOG10_TQ_YR, comparison_log10_tq_yr=6,
        lifetime_log10_range=list(range(4, 9)),
        inputs={str((BENCHMARK / "results.json").relative_to(ROOT)): digest(BENCHMARK / "results.json"),
                str(Path(__file__).relative_to(ROOT)): digest(Path(__file__)),
                "forecasts/figures/scan_curves.py": digest(ROOT / "forecasts/figures/scan_curves.py")},
        outputs={str(path.relative_to(ROOT)): digest(path) for path in
                 (PAPER / "SNR_instrument_scans.pdf", OUT / "SNR_instrument_scans_data.npz")})
    (OUT / "SNR_instrument_scans.json").write_text(json.dumps(metadata, indent=2)+"\n")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)
    PAPER.mkdir(parents=True, exist_ok=True)
    bandpowers()
    scans()
