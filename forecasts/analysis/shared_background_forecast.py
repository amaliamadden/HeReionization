"""One common ordinary-gas amplitude, using the validated cached spectra.

Run: OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -m forecasts.analysis.shared_background_forecast
No physical model, original report, or existing figure is overwritten.
"""
import json
import shutil
from pathlib import Path

import numpy as np

from forecasts.analysis.fisher_gas_forecast import amplitude_forecast, quadrature_weights
from forecasts.analysis.halo_component_scan import verified_scan_report
from forecasts.analysis.halo_history_scan import verified_history_report
from forecasts.analysis.model_scan_fisher import inverse_variance_density, read_npz
from forecasts.snr.snr_grid import ROOT, digest

OUT = ROOT / 'output/forecasts/shared_background'
CASES = ('mm_hd', 'vro_aso', 'mm_aso')
HISTORIES = ((2., 2), (2., 3), (2., 4), (2., 5), (2.3, 1), (2.3, 2))
COLORS = {'mm_hd': '#2557a7', 'vro_aso': '#8b3b9d', 'mm_aso': '#258779'}
NAMES = {'mm_hd': 'MegaMapper / CMB-HD', 'vro_aso': 'VRO / ASO goal',
         'mm_aso': 'MegaMapper / ASO goal'}


def render(rows, kind):
    import matplotlib.pyplot as plt
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator

    plt.rcParams.update({'font.size': 13.5, 'axes.labelsize': 14,
                         'axes.titlesize': 14, 'legend.fontsize': 12,
                         'xtick.labelsize': 12.5, 'ytick.labelsize': 12.5,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})
    if kind == 'lifetime':
        families = [sorted([r for r in rows if r['log10_tq_yr'] == t],
                           key=lambda r: r['mass_msun']) for t in range(4, 9)]
        central = 0
    else:
        families = [sorted([r for r in rows if (r['alpha'], r['C']) == h],
                           key=lambda r: r['mass_msun']) for h in HISTORIES]
        central = HISTORIES.index((2.3, 2))
    x = np.unique(np.r_[np.linspace(10., 13., 301),
                        [np.log10(r['mass_msun']) for r in rows]])
    plotted = {'mass_msun': 10**x}
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.7), sharex=True, sharey='col')
    fig.subplots_adjust(left=.105, right=.975, bottom=.105, top=.77,
                        wspace=.24, hspace=.19)
    for j, case in enumerate(CASES):
        ymax = max(r['forecasts'][case]['fixed'] for r in rows) * 1.13
        for i, scenario in enumerate(('fixed', 'shared_total')):
            curves = []
            for family in families:
                masses = np.log10([r['mass_msun'] for r in family])
                values = [r['forecasts'][case][scenario] for r in family]
                curve = np.interp(x, masses, values)
                np.testing.assert_allclose(np.interp(masses, x, curve), values, rtol=1e-13)
                curves.append(curve)
            curves = np.asarray(curves)
            plotted[f'{case}_{scenario}'] = curves
            ax = axes[i, j]
            ax.axvspan(1e12, 1e13, facecolor='.90', edgecolor='none', zorder=0)
            ax.fill_between(10**x, curves.min(axis=0), curves.max(axis=0),
                            color=COLORS[case], alpha=.22, lw=0)
            ax.plot(10**x, curves[central], color=COLORS[case], lw=2.3)
            if kind == 'lifetime':
                ax.plot(10**x, curves[2], color=COLORS[case], lw=2.1, ls='--')
            ax.set(xscale='log', xlim=(1e10, 1e13), ylim=(0, ymax))
            ax.set_xticks(10.**np.arange(10, 14))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
            ax.grid(alpha=.19, lw=.6); ax.set_axisbelow(True)
            if i == 0:
                ax.set_title(NAMES[case], pad=12, color=COLORS[case], fontweight='semibold')
            else:
                ax.set_xlabel(r'$M_e$ [$M_\odot$]')
            if j == 0:
                ax.set_ylabel('Helium-amplitude SNR')
        assert np.all(plotted[f'{case}_shared_total'] <= plotted[f'{case}_fixed'] * (1 + 1e-12))
    for i, label in enumerate(('Background fixed', 'One background amplitude free')):
        p = axes[i, 0].get_position()
        fig.text(.022, (p.y0 + p.y1) / 2, label, rotation=90,
                 va='center', ha='center', fontsize=13, fontweight='semibold')
    model_span = tuple(Patch(facecolor=COLORS[c], alpha=.22, edgecolor='none') for c in CASES)
    handles = [Line2D([], [], color='.25', lw=2.3),
               model_span,
               Patch(facecolor='.90', edgecolor='none')]
    labels = [r'$t_q=10^4$ yr' if kind == 'lifetime' else r'$\alpha=2.3$, $\bar C=2$',
              r'Sampled lifetimes: $10^4$-$10^8$ yr' if kind == 'lifetime' else 'Six sampled histories',
              r'Host masses: $10^{12}$-$10^{13}\,M_\odot$']
    if kind == 'lifetime':
        handles.insert(1, Line2D([], [], color='.25', lw=2.1, ls='--'))
        labels.insert(1, r'$t_q=10^6$ yr')
    title = (r'Helium separation from ordinary gas: $\alpha=2.3$, $\bar C=2$'
             if kind == 'lifetime' else r'Helium separation from ordinary gas: $t_q=10^4$ yr')
    fig.suptitle(title, y=.975, fontsize=16)
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.55, .935),
               ncol=2, frameon=False, handlelength=3, columnspacing=2,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=.12)})
    stem = 'SNR_shared_background_' + kind
    fig.savefig(OUT / (stem + '.pdf')); fig.savefig(OUT / (stem + '.png'), dpi=160)
    plt.close(fig)
    np.savez_compressed(OUT / (stem + '_data.npz'), **plotted)
    shutil.copy2(OUT / (stem + '.pdf'), ROOT / 'paper/figures' / (stem + '.pdf'))
    return stem


def main():
    from core.preamble import H
    from core.surveyclass import VRO, megamapper

    OUT.mkdir(parents=True, exist_ok=True)
    source = {'lifetime': verified_scan_report(), 'history': verified_history_report()}
    inputs = {}
    for kind, filename in [('lifetime', 'scan_results.json'), ('history', 'history_scan_results.json')]:
        p = ROOT / 'output/forecasts/halo_component_snr' / filename
        inputs[str(p.relative_to(ROOT))] = digest(p)
    weights, gas = {}, {}
    for case in CASES:
        for suffix, dest in [('weights', weights), ('spectra', gas)]:
            p = ROOT / 'output/forecasts/aso_foregrounds' / f'{case}_{suffix}.npz'
            inputs[str(p.relative_to(ROOT))] = digest(p)
            dest[case] = read_npz(p)
    existing = []
    for kind in ('grid', 'fiducial'):
        p = ROOT / 'output/forecasts/aso_foregrounds' / f'scan_fisher_{kind}.json'
        inputs[str(p.relative_to(ROOT))] = digest(p)
        existing += json.loads(p.read_text())['results']
    old = {(r['log10_tq_yr'], r['mass_msun']): r for r in existing}
    results, checks = {}, 0
    for kind, report in source.items():
        results[kind] = []
        for row in report['results']:
            inputs[row['component_cache_file']] = row['component_cache_sha256']
            assert digest(ROOT / row['component_cache_file']) == row['component_cache_sha256']
            data = read_npz(ROOT / row['component_cache_file'])
            output = {k: row[k] for k in ('log10_tq_yr', 'mass_msun', 'alpha', 'C')}
            output['forecasts'] = {}
            for case in CASES:
                w, g = weights[case], gas[case]
                np.testing.assert_array_equal(data['z'], w['z'])
                np.testing.assert_array_equal(g['z'], w['z'])
                np.testing.assert_array_equal(data['k_mpc'], g['k_mpc'])
                parent = 'vro_aso' if case.startswith('vro') else 'mm_aso'
                signal = data[f'{parent}_one'] + data[f'{parent}_two']
                background = g['gas_one'] + g['gas_two']
                density = inverse_variance_density(data['coefficient'][w['mask']], H(w['z']),
                    (VRO if case.startswith('vro') else megamapper).fsky, w['short'],
                    w['long_hod' if case.startswith('vro') else 'long_external'])
                precision = quadrature_weights(w['z'])[:, None] * density
                free = amplitude_forecast(signal, background[..., None], precision)['snr']
                y, x = (v.ravel() * np.sqrt(precision.ravel()) for v in (signal, background))
                yy, xx, xy = float(y@y), float(x@x), float(y@x)
                fixed = np.sqrt(yy)
                # Independent analytic two-amplitude Fisher check.
                np.testing.assert_allclose(free, np.sqrt(max(yy - xy**2/xx, 0)), rtol=1e-10)
                np.testing.assert_allclose(fixed, row['halo'][case]['tied_snr']['fixed'], rtol=1e-12)
                assert free <= fixed * (1 + 1e-12)
                if kind == 'lifetime':
                    expected = old[row['log10_tq_yr'], row['mass_msun']]['fisher'][case]['shared_total']['snr']
                    np.testing.assert_allclose(free, expected, rtol=1e-12)
                output['forecasts'][case] = dict(fixed=float(fixed), shared_total=float(free),
                                                template_overlap=float(xy/np.sqrt(xx*yy)))
                checks += 1
            results[kind].append(output)
        print(kind, len(results[kind]), 'models verified', flush=True)
    for row in results['history']:
        if (row['alpha'], row['C']) == (2.3, 2):
            match = next(r for r in results['lifetime'] if r['log10_tq_yr'] == 4 and r['mass_msun'] == row['mass_msun'])
            for case in CASES:
                np.testing.assert_allclose(row['forecasts'][case]['shared_total'],
                                           match['forecasts'][case]['shared_total'], rtol=1e-12)
    stems = [render(results[kind], kind) for kind in ('lifetime', 'history')]
    report = dict(complete=True, definition='A_He*(R_1h+R_2h)+A_bg*(G_1h+G_2h); both amplitudes shared across all k and z.',
                  inputs=inputs, generator='forecasts/analysis/shared_background_forecast.py',
                  generator_sha256=digest(__file__), results=results,
                  checks=dict(model_survey_fits=checks, analytic_fisher_rtol=1e-10,
                              lifetime_existing_fit_rtol=1e-12, fixed_snr_preserved_rtol=1e-12,
                              shared_reference_history_rtol=1e-12),
                  files={p.name: digest(p) for stem in stems for p in OUT.glob(stem + '*')})
    (OUT/'results.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
