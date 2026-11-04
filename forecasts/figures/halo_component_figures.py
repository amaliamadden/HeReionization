"""Plot halo-component and gas-amplitude forecasts across the lifetime scan.

Run after forecasts.analysis.halo_component_scan. Curves connect forecasts linearly in
log host mass; bands span the five sampled lifetimes and are not error bars.
Each model's ionization history is fixed when forecasting its amplitudes.
"""
import json
from pathlib import Path
import shutil

import numpy as np

from forecasts.figures.model_scan_fisher_figures import COLORS
from forecasts.snr.snr_grid import ROOT, digest


OUT = ROOT / 'output/forecasts/halo_component_snr'
REPORT = OUT / 'scan_results.json'
FIG = OUT / 'figures'
CASES = ('mm_hd', 'vro_aso', 'mm_aso')
NAMES = {'mm_hd': 'MegaMapper / CMB-HD', 'vro_aso': 'VRO / ASO',
         'mm_aso': 'MegaMapper / ASO'}
MASS_SHADE = '.90'
LIFETIMES = (4, 5, 6, 7, 8)
COMPONENT_COLORS = {'one': '#2557a7', 'two': '#db7b19'}
MODES = ('conditional_snr', 'joint_snr')
SCENARIOS = ('fixed', 'binned_one', 'binned_split')
STEMS = ('SNR_helium_halo_components', 'SNR_gas_twohalo_comparison')
PREVIOUS_DATA = ROOT / 'output/forecasts/aso_foregrounds/model_scan_figure_data_lifetime.npz'
PREVIOUS_MANIFEST = ROOT / 'output/forecasts/aso_foregrounds/model_scan_figure_manifest.json'


def interpolated_family(families, x, get_value):
    """Keep every sampled mass, including the extra 3.5e12-solar-mass node."""
    curves = []
    for rows in families:
        masses = np.log10([row['mass_msun'] for row in rows])
        values = np.array([get_value(row) for row in rows], dtype=float)
        assert np.all(np.diff(masses) > 0)
        assert np.all(np.isfinite(values)) and np.all(values >= 0)
        assert x[0] >= masses[0] and x[-1] <= masses[-1]
        curves.append(np.interp(x, masses, values))
    curves = np.asarray(curves)
    return dict(families=curves, tq4=curves[0], tq6=curves[2],
                lower=curves.min(axis=0), upper=curves.max(axis=0))


def plot_data(report):
    """Return precisely the interpolation grid and values drawn in the plots."""
    rows = report['results']
    assert len(rows) == 36
    assert all(row['C'] == 2 and row['alpha'] == 2.3 for row in rows)
    families = [sorted((row for row in rows if row['log10_tq_yr'] == t),
                       key=lambda row: row['mass_msun']) for t in LIFETIMES]
    assert [len(rows) for rows in families] == [7, 7, 8, 7, 7]
    assert any(np.isclose(row['mass_msun'], 3.5e12, rtol=1e-14) for row in families[2])
    knots = [np.log10(row['mass_msun']) for row in rows]
    x = np.unique(np.r_[np.linspace(10., 13., 301), knots])
    components, gas = {}, {}
    for case in CASES:
        components[case] = {}
        for mode in MODES:
            components[case][mode] = {
                component: interpolated_family(
                    families, x, lambda row, h=component, m=mode:
                    row['halo'][case][m][h])
                for component in ('one', 'two')}
        gas[case] = {
            scenario: interpolated_family(
                families, x, lambda row, s=scenario: row['halo'][case]['tied_snr'][s])
            for scenario in SCENARIOS}
        for component in ('one', 'two'):
            assert np.all(components[case]['joint_snr'][component]['families']
                          <= components[case]['conditional_snr'][component]['families']
                          * (1 + 1e-9))
        assert np.all(gas[case]['binned_one']['families']
                      <= gas[case]['fixed']['families'] * (1 + 1e-9))
        assert np.all(gas[case]['binned_split']['families']
                      <= gas[case]['binned_one']['families'] * (1 + 1e-9))
    return dict(mass_msun=10**x, log10_tq_yr=list(LIFETIMES),
                components=components, gas_scenarios=gas)


def validate_plot_data(report, data):
    """Verify all computed nodes and preserve the former lifetime plot exactly."""
    checked = 0
    for row in report['results']:
        mass_index = np.argmin(abs(np.log10(data['mass_msun']) - np.log10(row['mass_msun'])))
        lifetime_index = LIFETIMES.index(row['log10_tq_yr'])
        np.testing.assert_allclose(data['mass_msun'][mass_index], row['mass_msun'], rtol=1e-14)
        for case in CASES:
            for mode in MODES:
                for component in COMPONENT_COLORS:
                    assert data['components'][case][mode][component]['families'][
                        lifetime_index, mass_index] == row['halo'][case][mode][component]
                    checked += 1
            for scenario in SCENARIOS:
                assert data['gas_scenarios'][case][scenario]['families'][
                    lifetime_index, mass_index] == row['halo'][case]['tied_snr'][scenario]
                checked += 1
    previous_manifest = json.loads(PREVIOUS_MANIFEST.read_text())
    assert digest(PREVIOUS_DATA) == previous_manifest['figure_data'][PREVIOUS_DATA.name]
    maximum_relative_difference = 0.
    with np.load(PREVIOUS_DATA, allow_pickle=False) as previous:
        np.testing.assert_array_equal(data['mass_msun'], previous['mass_msun'])
        for case in CASES:
            for scenario in ('fixed', 'binned_split'):
                for field, old_field in (('families', 'families'), ('tq4', 'central'),
                                         ('tq6', 'tq6'), ('lower', 'lower'), ('upper', 'upper')):
                    actual = data['gas_scenarios'][case][scenario][field]
                    expected = previous[f'{case}_{scenario}_{old_field}']
                    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0)
                    difference = np.abs(actual - expected)
                    relative = np.divide(difference, np.abs(expected),
                                         out=np.zeros_like(difference), where=expected != 0)
                    maximum_relative_difference = max(maximum_relative_difference, float(relative.max()))
    assert checked == 756
    return dict(plotted_sample_values_verified=checked,
                sampled_values_match_report_exactly=True,
                previous_lifetime_plot_grid_identical=True,
                previous_lifetime_fixed_and_binned_split_rtol=1e-12,
                previous_lifetime_max_relative_difference=maximum_relative_difference)


def style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 13.5, 'axes.labelsize': 14,
                         'axes.titlesize': 14, 'legend.fontsize': 12.5,
                         'xtick.labelsize': 12.5, 'ytick.labelsize': 12.5,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})


def format_axis(ax, ymax):
    from matplotlib.ticker import MaxNLocator
    ax.axvspan(1e12, 1e13, facecolor=MASS_SHADE, edgecolor='none',
               lw=0, zorder=0)
    ax.set(xscale='log', xlim=(1e10, 1e13), ylim=(0, ymax * 1.13))
    ax.set_xticks(10.**np.arange(10, 14))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
    ax.grid(alpha=.19, lw=.6)
    ax.set_axisbelow(True)


def draw_family(ax, masses, family, color):
    ax.fill_between(masses, family['lower'], family['upper'],
                    color=color, alpha=.22, lw=0, zorder=1)
    ax.plot(masses, family['tq4'], color=color, lw=2.3, zorder=3)
    ax.plot(masses, family['tq6'], color=color, lw=2.1, ls='--', zorder=3)


def save(fig, stem):
    import matplotlib.pyplot as plt
    fig.savefig(FIG / (stem + '.pdf'))
    fig.savefig(FIG / (stem + '.png'), dpi=180)
    plt.close(fig)


def render_components(data):
    import matplotlib.pyplot as plt
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(2, 3, figsize=(12, 7.7), sharex=True, sharey='col')
    fig.subplots_adjust(left=.105, right=.975, bottom=.105, top=.77,
                        wspace=.24, hspace=.19)
    for j, case in enumerate(CASES):
        maximum = max(data['components'][case][mode][h]['upper'].max()
                      for mode in MODES for h in COMPONENT_COLORS)
        for i, mode in enumerate(MODES):
            ax = axes[i, j]
            format_axis(ax, maximum)
            for component, color in COMPONENT_COLORS.items():
                draw_family(ax, data['mass_msun'],
                            data['components'][case][mode][component], color)
            if i == 0:
                ax.set_title(NAMES[case], pad=12, color=COLORS[case], fontweight='semibold')
            else:
                ax.set_xlabel(r'$M_e$ [$M_\odot$]')
            if j == 0:
                ax.set_ylabel('Bubble-amplitude SNR')
    for i, label in enumerate(('Other amplitude fixed', 'Both amplitudes fitted')):
        position = axes[i, 0].get_position()
        fig.text(.02, (position.y0 + position.y1) / 2, label, rotation=90,
                 ha='center', va='center', fontsize=13.5, fontweight='semibold')
    model_span = tuple(Patch(facecolor=color, alpha=.22, edgecolor='none')
                       for color in COMPONENT_COLORS.values())
    handles = [Line2D([], [], color=COMPONENT_COLORS['one'], lw=2.3),
               Line2D([], [], color=COMPONENT_COLORS['two'], lw=2.3),
               Line2D([], [], color='.25', lw=2.3),
               Line2D([], [], color='.25', lw=2.1, ls='--'),
               model_span, Patch(facecolor=MASS_SHADE, edgecolor='none', lw=0)]
    labels = ['Bubble 1h', 'Bubble 2h', r'$t_q=10^4$ yr', r'$t_q=10^6$ yr',
              r'Sampled lifetime span: $10^4$-$10^8$ yr',
              r'Host-mass interval: $10^{12}$-$10^{13}\,M_\odot$']
    fig.suptitle(r'Separate bubble components: ordinary gas fixed, $\alpha=2.3$, $\bar C=2$',
                 y=.975, fontsize=16)
    fig.legend(handles=handles, labels=labels, loc='upper center', bbox_to_anchor=(.55, .935),
               ncol=3, frameon=False, handlelength=3, columnspacing=1.8,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=.12)})
    save(fig, STEMS[0])


def render_gas(data):
    import matplotlib.pyplot as plt
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(3, 3, figsize=(12, 9.2), sharex=True, sharey='col')
    fig.subplots_adjust(left=.105, right=.975, bottom=.09, top=.805,
                        wspace=.24, hspace=.19)
    for j, case in enumerate(CASES):
        maximum = max(data['gas_scenarios'][case][scenario]['upper'].max()
                      for scenario in SCENARIOS)
        for i, scenario in enumerate(SCENARIOS):
            ax = axes[i, j]
            format_axis(ax, maximum)
            draw_family(ax, data['mass_msun'], data['gas_scenarios'][case][scenario], COLORS[case])
            if i == 0:
                ax.set_title(NAMES[case], pad=12, color=COLORS[case], fontweight='semibold')
            if i == 2:
                ax.set_xlabel(r'$M_e$ [$M_\odot$]')
            if j == 0:
                ax.set_ylabel('Helium-amplitude SNR')
    for i, label in enumerate(('Known gas', 'Free gas 1h', 'Free gas 1h + 2h')):
        position = axes[i, 0].get_position()
        fig.text(.02, (position.y0 + position.y1) / 2, label, rotation=90,
                 ha='center', va='center', fontsize=14.5, fontweight='semibold')
    model_span = tuple(Patch(facecolor=COLORS[case], alpha=.22, edgecolor='none') for case in CASES)
    handles = [Line2D([], [], color='.25', lw=2.3), model_span,
               Line2D([], [], color='.25', lw=2.1, ls='--'),
               Patch(facecolor=MASS_SHADE, edgecolor='none', lw=0)]
    labels = [r'$t_q=10^4$ yr', r'Sampled lifetime span: $10^4$-$10^8$ yr',
              r'$t_q=10^6$ yr', r'Host-mass interval: $10^{12}\leq M_e/M_\odot\leq10^{13}$']
    fig.suptitle(r'Gas-amplitude assumptions across the lifetime scan: $\alpha=2.3$, $\bar C=2$',
                 y=.975, fontsize=16)
    fig.legend(handles=handles, labels=labels, loc='upper center', bbox_to_anchor=(.55, .935),
               ncol=2, frameon=False, handlelength=3, columnspacing=2,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=.12)})
    save(fig, STEMS[1])


def main():
    from forecasts.analysis.halo_component_scan import verified_scan_report
    report = verified_scan_report()
    data = plot_data(report)
    validation = validate_plot_data(report, data)
    FIG.mkdir(parents=True, exist_ok=True)
    style()
    render_components(data)
    render_gas(data)
    for stem in STEMS:
        shutil.copy2(FIG / (stem + '.pdf'), ROOT / 'paper/figures' / (stem + '.pdf'))
    generator = Path(__file__)
    inputs = [REPORT, ROOT / 'forecasts/analysis/halo_component_scan.py',
              ROOT / 'forecasts/figures/model_scan_fisher_figures.py', PREVIOUS_DATA, PREVIOUS_MANIFEST]
    manifest = dict(
        complete=True, generator=str(generator.relative_to(ROOT)),
        generator_sha256=digest(generator),
        inputs={str(path.relative_to(ROOT)): digest(path) for path in inputs},
        outputs={stem + '.pdf': digest(FIG / (stem + '.pdf')) for stem in STEMS},
        previews={stem + '.png': digest(FIG / (stem + '.png')) for stem in STEMS},
        plot_data=data, validation=validation,
        figure_design=dict(
            columns=list(CASES), component_rows=list(MODES), gas_rows=list(SCENARIOS),
            panel_titles=NAMES,
            component_colors=COMPONENT_COLORS,
            gas_colors={case: COLORS[case] for case in CASES},
            matching_y_limits_within_each_column=True,
            mass_range_msun=[1e10, 1e13], mass_highlight_msun=[1e12, 1e13],
            mass_highlight_style='Plain light-gray shading without a border or hatching',
            mass_highlight_color=MASS_SHADE,
            lifetime_solid_yr=1e4, lifetime_dashed_yr=1e6,
            lifetime_span_yr=[1e4, 1e5, 1e6, 1e7, 1e8],
            interpolation='Linear in log10 host mass through every computed sample, '
                          'including the extra 3.5e12-solar-mass sample at tq=1e6 years',
            interpretation='Bands span sampled model forecasts and are not error bars. '
                           'Each model has its own fixed ionization history and covariance.'))

    def convert(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        raise TypeError(type(value).__name__)

    (OUT / 'figure_manifest.json').write_text(
        json.dumps(manifest, indent=2, default=convert, allow_nan=False) + '\n')
    print('Saved halo-component and gas-amplitude lifetime-scan figures.', flush=True)


if __name__ == '__main__':
    main()
