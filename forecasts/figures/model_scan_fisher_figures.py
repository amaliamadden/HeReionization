"""Compare known-gas and marginalized helium SNR across quasar models.

Run after forecasts.analysis.model_scan_fisher. The two figure rows share a scale
within each survey column. Bands span sampled physical models, not errors.
"""
import json
import shutil

import numpy as np

from forecasts.survey.aso_goal_forecasts import ROOT, digest, save

OUT = ROOT / 'output/forecasts/aso_foregrounds'
FIG = OUT / 'figures'
CASES = ('mm_hd', 'vro_aso', 'mm_aso')
SCENARIOS = ('fixed', 'binned_split')
NAMES = {'mm_hd': 'MegaMapper / CMB-HD', 'vro_aso': 'VRO / ASO goal',
         'mm_aso': 'MegaMapper / ASO goal'}
COLORS = {'mm_hd': '#2557a7', 'vro_aso': '#8b3b9d', 'mm_aso': '#258779'}
HISTORIES = ((2., 2), (2., 3), (2., 4), (2., 5), (2.3, 1), (2.3, 2))


def select(report, **params):
    rows = [r for r in report['results'] if all(r[k] == v for k, v in params.items())]
    return sorted(rows, key=lambda r: r['mass_msun'])


def interpolate(rows, case, scenario, logmass):
    """Connect sampled forecasts linearly in log mass, preserving ordering."""
    x = np.log10([r['mass_msun'] for r in rows])
    y = np.array([r['fisher'][case][scenario]['snr'] for r in rows])
    assert np.all(np.diff(x) > 0) and np.all(np.isfinite(y)) and np.all(y >= 0)
    assert logmass[0] >= x[0] and logmass[-1] <= x[-1]
    return np.interp(logmass, x, y)


def plot_data(reports, kind):
    """Return exactly the arrays used to draw both gas assumptions."""
    if kind == 'lifetime':
        families = [select(reports['grid'], log10_tq_yr=t, C=2, alpha=2.3)
                    for t in range(4, 9)]
        families[2] = sorted(families[2] + reports['fiducial']['results'],
                             key=lambda r: r['mass_msun'])
        central = families[0]
    else:
        families = [select(reports['allowed'], alpha=a, C=c) for a, c in HISTORIES]
        central = select(reports['rounded'])
    # Keep every computed mass on the display grid, including the extra
    # lifetime sample, so interpolation does not conceal computed extrema.
    knots = [np.log10(r['mass_msun']) for rs in families + [central] for r in rs]
    x = np.unique(np.r_[np.linspace(10., 13., 301), knots])
    result = {'mass_msun': 10**x}
    for case in CASES:
        for scenario in SCENARIOS:
            key = case + '_' + scenario
            values = np.array([interpolate(rs, case, scenario, x) for rs in families])
            result[key + '_families'] = values
            result[key + '_central'] = interpolate(central, case, scenario, x)
            result[key + '_lower'] = values.min(axis=0)
            result[key + '_upper'] = values.max(axis=0)
            if kind == 'lifetime':
                result[key + '_tq6'] = values[2]
        for suffix in ('_families', '_central', '_lower', '_upper'):
            assert np.all(result[case + '_binned_split' + suffix]
                          <= result[case + '_fixed' + suffix] * (1 + 1e-10))
    return result


def render(data, kind):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator

    plt.rcParams.update({'font.size': 13.5, 'axes.labelsize': 14,
                         'axes.titlesize': 14, 'legend.fontsize': 12.5,
                         'xtick.labelsize': 12.5, 'ytick.labelsize': 12.5,
                         'pdf.fonttype': 42, 'ps.fonttype': 42,
                         'hatch.linewidth': .65})
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.7), sharex=True, sharey='col')
    fig.subplots_adjust(left=.105, right=.985, bottom=.105, top=.79,
                        wspace=.24, hspace=.19)
    for j, case in enumerate(CASES):
        color = COLORS[case]
        maximum = max(data[case + '_fixed_upper'].max(),
                      data[case + '_fixed_central'].max())
        for i, scenario in enumerate(SCENARIOS):
            ax = axes[i, j]; key = case + '_' + scenario
            ax.axvspan(1e12, 1e13, facecolor='none', edgecolor='.68',
                       hatch='///', lw=.6, zorder=0)
            ax.fill_between(data['mass_msun'], data[key + '_lower'], data[key + '_upper'],
                            color=color, alpha=.24, lw=0, zorder=1)
            ax.plot(data['mass_msun'], data[key + '_central'], color=color, lw=2.3, zorder=3)
            if kind == 'lifetime':
                ax.plot(data['mass_msun'], data[key + '_tq6'], color=color,
                        ls='--', lw=2.1, zorder=3)
            ax.set(xscale='log', xlim=(1e10, 1e13), ylim=(0, maximum * 1.13))
            ax.set_xticks(10.**np.arange(10, 14))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
            ax.grid(alpha=.19, lw=.6)
            ax.set_axisbelow(True)
            if i == 0:
                ax.set_title(NAMES[case], pad=12, color=color, fontweight='semibold')
            else:
                ax.set_xlabel(r'$M_e$ [$M_\odot$]')
            if j == 0:
                ax.set_ylabel(r'Helium-amplitude SNR')
    fig.text(.02, .66, 'Known gas', rotation=90, ha='center', va='center',
             fontsize=15, fontweight='semibold')
    fig.text(.02, .265, 'Gas amplitudes marginalized', rotation=90,
             ha='center', va='center', fontsize=15, fontweight='semibold')
    model_span = tuple(Patch(facecolor=COLORS[case], alpha=.24, edgecolor='none')
                       for case in CASES)
    mass_range = Patch(facecolor='none', edgecolor='.68', hatch='///', lw=.6)
    mass_label = r'Host-mass interval: $10^{12}\leq M_e/M_\odot\leq10^{13}$'
    if kind == 'lifetime':
        title = r'Quasar lifetime scan: $\alpha=2.3$, $\bar C=2$'
        handles = [Line2D([], [], color='.25', lw=2.3), model_span,
                   Line2D([], [], color='.25', lw=2.1, ls='--'), mass_range]
        labels = [r'$t_q=10^4$ yr', r'Sampled lifetime span: $10^4$-$10^8$ yr',
                  r'$t_q=10^6$ yr', mass_label]
    else:
        title = r'Reionization-history scan: $t_q=10^6$ yr'
        handles = [Line2D([], [], color='.25', lw=2.3), model_span, mass_range]
        labels = [r'$\alpha=2$, $\bar C=4.5$', 'Span of six sampled histories', mass_label]
    fig.suptitle(title, y=.975, fontsize=16)
    fig.legend(handles=handles, labels=labels, loc='upper center', bbox_to_anchor=(.55, .935),
               ncol=2, frameon=False, handlelength=3, columnspacing=2,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=.12)})
    stem = 'SNR_' + kind + '_gas_comparison'
    fig.savefig(FIG / (stem + '.pdf'))
    fig.savefig(FIG / (stem + '.png'), dpi=180)
    plt.close(fig)
    return stem


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    paths = {n: OUT / ('scan_fisher_' + n + '.json')
             for n in ('grid', 'fiducial', 'allowed', 'rounded')}
    reports = {n: json.loads(p.read_text()) for n, p in paths.items()}
    assert all(r['complete'] for r in reports.values())
    stems = []
    for kind in ('lifetime', 'history'):
        data = plot_data(reports, kind)
        np.savez_compressed(OUT / ('model_scan_figure_data_' + kind + '.npz'), **data)
        stems.append(render(data, kind))
    for stem in stems:
        shutil.copy2(FIG / (stem + '.pdf'), ROOT / 'paper/figures' / (stem + '.pdf'))
    save(OUT / 'model_scan_figure_manifest.json', dict(
        complete=True, generator=str(__file__), generator_sha256=digest(__file__),
        inputs={str(p.relative_to(ROOT)): digest(p) for p in paths.values()},
        outputs={s + '.pdf': digest(FIG / (s + '.pdf')) for s in stems},
        previews={s + '.png': digest(FIG / (s + '.png')) for s in stems},
        figure_data={p.name: digest(p) for p in OUT.glob('model_scan_figure_data_*.npz')},
        figure_design=dict(rows=list(SCENARIOS), columns=list(CASES),
                           matching_y_limits_within_each_column=True,
                           interpolation='Linear in log10 host mass through every computed sample',
                           shading='Envelope of sampled physical models, not a confidence interval',
                           host_mass_style='Unfilled gray diagonal hatching with a separate legend key',
                           host_mass_highlight_msun=[1e12, 1e13])))
    print('Saved lifetime and history figures with both gas assumptions.', flush=True)


if __name__ == '__main__':
    main()
