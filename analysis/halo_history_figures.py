"""History-scan companions to the separate-halo and gas-amplitude figures.

Run after analysis.halo_history_scan. The lifetime is fixed at 1e4 years;
bands span six sampled (alpha, C) pairs and are not uncertainty intervals.
"""
import json
from pathlib import Path
import shutil

import numpy as np

from analysis.halo_component_figures import (
    CASES, COLORS, COMPONENT_COLORS, MODES, SCENARIOS, NAMES, MASS_SHADE,
    style, format_axis, save,
)
from analysis.snr_grid import ROOT, digest


OUT = ROOT / 'output/halo_component_snr'
REPORT = OUT / 'history_scan_results.json'
REFERENCE_REPORT = OUT / 'scan_results.json'
FIG = OUT / 'figures'
HISTORIES = ((2., 2), (2., 3), (2., 4), (2., 5), (2.3, 1), (2.3, 2))
REFERENCE_HISTORY = (2.3, 2)
STEMS = ('SNR_helium_halo_components_history', 'SNR_gas_twohalo_comparison_history')


def interpolated_family(families, x, get_value):
    curves = []
    for rows in families:
        masses = np.log10([row['mass_msun'] for row in rows])
        values = np.array([get_value(row) for row in rows], dtype=float)
        assert np.all(np.diff(masses) > 0)
        assert np.all(np.isfinite(values)) and np.all(values >= 0)
        assert x[0] >= masses[0] and x[-1] <= masses[-1]
        curves.append(np.interp(x, masses, values))
    curves = np.asarray(curves)
    reference = curves[HISTORIES.index(REFERENCE_HISTORY)]
    lower, upper = curves.min(axis=0), curves.max(axis=0)
    assert np.all(lower <= reference) and np.all(reference <= upper)
    return dict(families=curves, reference=reference, lower=lower, upper=upper)


def plot_data(report):
    """Collect the full history scan without interpolating physical parameters."""
    rows = report['results']
    assert len(rows) == 42 and all(row['log10_tq_yr'] == 4 for row in rows)
    assert {(row['alpha'], row['C']) for row in rows} == set(HISTORIES)
    families = [sorted((row for row in rows if (row['alpha'], row['C']) == history),
                       key=lambda row: row['mass_msun']) for history in HISTORIES]
    assert [len(rows) for rows in families] == [7] * 6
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
                for component in COMPONENT_COLORS}
        gas[case] = {
            scenario: interpolated_family(
                families, x, lambda row, s=scenario: row['halo'][case]['tied_snr'][s])
            for scenario in SCENARIOS}
        for component in COMPONENT_COLORS:
            assert np.all(components[case]['joint_snr'][component]['families']
                          <= components[case]['conditional_snr'][component]['families']
                          * (1 + 1e-9))
        assert np.all(gas[case]['binned_one']['families']
                      <= gas[case]['fixed']['families'] * (1 + 1e-9))
        assert np.all(gas[case]['binned_split']['families']
                      <= gas[case]['binned_one']['families'] * (1 + 1e-9))
    return dict(mass_msun=10**x, histories=list(HISTORIES), reference_history=REFERENCE_HISTORY,
                lifetime_yr=1e4, components=components, gas_scenarios=gas)


def validate_plot_data(report, data):
    """Check all 882 plotted values and the reference shared with lifetime scans."""
    from analysis.halo_component_scan import verified_scan_report
    from analysis.halo_component_figures import plot_data as lifetime_plot_data
    reference_report = verified_scan_report()
    reference_rows = {row['mass_msun']: row for row in reference_report['results']
                      if row['log10_tq_yr'] == 4}
    assert len(reference_rows) == 7
    checked = reference_checked = 0
    maximum_relative_difference = 0.
    for row in report['results']:
        mass_index = np.argmin(abs(np.log10(data['mass_msun']) - np.log10(row['mass_msun'])))
        history_index = HISTORIES.index((row['alpha'], row['C']))
        np.testing.assert_allclose(data['mass_msun'][mass_index], row['mass_msun'], rtol=1e-14)
        for case in CASES:
            for mode in MODES:
                for component in COMPONENT_COLORS:
                    assert data['components'][case][mode][component]['families'][
                        history_index, mass_index] == row['halo'][case][mode][component]
                    checked += 1
            for scenario in SCENARIOS:
                assert data['gas_scenarios'][case][scenario]['families'][
                    history_index, mass_index] == row['halo'][case]['tied_snr'][scenario]
                checked += 1
            if (row['alpha'], row['C']) == REFERENCE_HISTORY:
                previous = reference_rows[row['mass_msun']]['halo'][case]
                for group, names in ((MODES[0], COMPONENT_COLORS),
                                     (MODES[1], COMPONENT_COLORS), ('tied_snr', SCENARIOS)):
                    for name in names:
                        actual, expected = row['halo'][case][group][name], previous[group][name]
                        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0)
                        if expected:
                            maximum_relative_difference = max(
                                maximum_relative_difference, abs(actual - expected) / abs(expected))
                        reference_checked += 1
    assert checked == 882 and reference_checked == 147
    previous_data = lifetime_plot_data(reference_report)
    curve_comparisons = 0
    for case in CASES:
        families = [(data['components'][case][mode][component],
                     previous_data['components'][case][mode][component])
                    for mode in MODES for component in COMPONENT_COLORS]
        families += [(data['gas_scenarios'][case][scenario],
                      previous_data['gas_scenarios'][case][scenario]) for scenario in SCENARIOS]
        for current, previous in families:
            expected = np.interp(np.log10(data['mass_msun']),
                                 np.log10(previous_data['mass_msun']), previous['tq4'])
            np.testing.assert_allclose(current['reference'], expected, rtol=1e-12, atol=0)
            relative = np.divide(abs(current['reference'] - expected), abs(expected),
                                 out=np.zeros_like(expected), where=expected != 0)
            maximum_relative_difference = max(maximum_relative_difference, float(relative.max()))
            curve_comparisons += 1
    assert curve_comparisons == 21
    return dict(plotted_sample_values_verified=checked,
                sampled_values_match_report_exactly=True,
                reference_inside_each_band_at_all_plot_points=True,
                reference_values_checked_against_lifetime_scan=reference_checked,
                reference_curves_checked_against_lifetime_scan=curve_comparisons,
                reference_comparison_rtol=1e-12,
                reference_max_relative_difference=maximum_relative_difference)


def draw_family(ax, masses, family, color):
    ax.fill_between(masses, family['lower'], family['upper'],
                    color=color, alpha=.22, lw=0, zorder=1)
    ax.plot(masses, family['reference'], color=color, lw=2.3, zorder=3)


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
                draw_family(ax, data['mass_msun'], data['components'][case][mode][component], color)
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
               Line2D([], [], color='.25', lw=2.3), model_span,
               Patch(facecolor=MASS_SHADE, edgecolor='none', lw=0)]
    labels = ['Bubble 1h', 'Bubble 2h', r'Reference: $\alpha=2.3$, $\bar C=2$',
              r'Span of six $(\alpha,\bar C)$ pairs',
              r'Host-mass interval: $10^{12}$-$10^{13}\,M_\odot$']
    fig.suptitle(r'Separate bubble components: ordinary gas fixed, $t_q=10^4$ yr',
                 y=.975, fontsize=16)
    fig.legend(handles=handles, labels=labels, loc='upper center', bbox_to_anchor=(.55, .935),
               ncol=3, frameon=False, handlelength=3, columnspacing=1.6,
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
               Patch(facecolor=MASS_SHADE, edgecolor='none', lw=0)]
    labels = [r'Reference: $\alpha=2.3$, $\bar C=2$', r'Span of six $(\alpha,\bar C)$ pairs',
              r'Host-mass interval: $10^{12}\leq M_e/M_\odot\leq10^{13}$']
    fig.suptitle(r'Gas-amplitude assumptions across ionization histories: $t_q=10^4$ yr',
                 y=.975, fontsize=16)
    fig.legend(handles=handles, labels=labels, loc='upper center', bbox_to_anchor=(.55, .935),
               ncol=2, frameon=False, handlelength=3, columnspacing=2,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=.12)})
    save(fig, STEMS[1])


def main():
    from analysis.halo_history_scan import verified_history_report
    report = verified_history_report()
    data = plot_data(report)
    validation = validate_plot_data(report, data)
    FIG.mkdir(parents=True, exist_ok=True)
    style()
    render_components(data)
    render_gas(data)
    for stem in STEMS:
        shutil.copy2(FIG / (stem + '.pdf'), ROOT / 'paper/figures' / (stem + '.pdf'))
    generator = Path(__file__)
    inputs = [REPORT, REFERENCE_REPORT, ROOT / 'analysis/halo_history_scan.py',
              ROOT / 'analysis/halo_component_scan.py', ROOT / 'analysis/halo_component_figures.py',
              ROOT / 'analysis/model_scan_fisher_figures.py']
    manifest = dict(
        complete=True, generator=str(generator.relative_to(ROOT)),
        generator_sha256=digest(generator),
        inputs={str(path.relative_to(ROOT)): digest(path) for path in inputs},
        outputs={stem + '.pdf': digest(FIG / (stem + '.pdf')) for stem in STEMS},
        previews={stem + '.png': digest(FIG / (stem + '.png')) for stem in STEMS},
        plot_data=data, validation=validation,
        figure_design=dict(
            columns=list(CASES), component_rows=list(MODES), gas_rows=list(SCENARIOS),
            panel_titles=NAMES, component_colors=COMPONENT_COLORS,
            gas_colors={case: COLORS[case] for case in CASES},
            matching_y_limits_within_each_column=True,
            mass_range_msun=[1e10, 1e13], mass_highlight_msun=[1e12, 1e13],
            mass_highlight_style='Plain light-gray shading without a border or hatching',
            mass_highlight_color=MASS_SHADE,
            lifetime_yr=1e4, history_pairs=list(HISTORIES), reference_history=REFERENCE_HISTORY,
            reference_style='Solid line',
            interpolation='Linear in log10 host mass through every computed sample; '
                          'no interpolation between the six sampled history pairs',
            interpretation='Bands span sampled model forecasts and are not error bars. '
                           'Each model has its own fixed ionization history and covariance.'))

    def convert(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        raise TypeError(type(value).__name__)

    (OUT / 'history_figure_manifest.json').write_text(
        json.dumps(manifest, indent=2, default=convert, allow_nan=False) + '\n')
    print('Saved halo-component and gas-amplitude history-scan figures.', flush=True)


if __name__ == '__main__':
    main()
