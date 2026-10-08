# Notebook cell 2
# Common paper-figure styling lives in analysis/plotstyle.py, shared with analysis/ scripts.
from analysis.plotstyle import *
apply_style()

# Notebook cell 30
mass_file_labels = [10.0, 10.5, 11.0, 11.5, 12.0, 12.5, 13.0]
SNR_TQ_LOG10_VALUES = np.arange(4, 9, dtype=int)
# Headline model (log10 t_q/yr, C, alpha): the most optimistic parameters
# compatible with existing constraints (analysis/optimistic_scan.py).
SNR_HEADLINE = (4, 2, 2.3)
# (alpha, C) pairs whose histories complete at 2.5 <= z_end <= 3.0.
SNR_ALLOWED_HISTORIES = [(2.0, 2), (2.0, 3), (2.0, 4), (2.0, 5), (2.3, 1), (2.3, 2)]
SNR_CASES = {
    'mm_hd': dict(label='MegaMapper / CMB-HD', survey=megamapper, cmb=CMB_HD, color=xgfs[0]),
    'vro_so': dict(label='Rubin / CMB-SO', survey=VRO, cmb=CMB_SO, color=xgfs[4]),
}

assert (SNR_HEADLINE[2], SNR_HEADLINE[1]) in SNR_ALLOWED_HISTORIES
assert SNR_HEADLINE[0] in SNR_TQ_LOG10_VALUES
assert all(case['cmb'] is not CMB_S4 for case in SNR_CASES.values())

# Notebook cell 32
MASS_TICK_LOGS = np.arange(10, 14)

# Notebook cell 33
from scipy.interpolate import PchipInterpolator
from analysis.fiducial_snr_figure import load_fiducial_point, FIDUCIAL

_snr_fiducial = load_fiducial_point()

logmass = np.log10(masses_Msolar)
logmass_smooth = np.linspace(logmass.min(), logmass.max(), 300)


def snr_values(case_key, parameter_pairs):
    return np.array([
        [snr_results[case_key][pair][label] for label in mass_file_labels]
        for pair in parameter_pairs
    ])


def fiducial_snr_values(case_key):
    # Add the directly calculated mass threshold to the seven production samples.
    values = snr_values(case_key, [FIDUCIAL])[0]
    masses = np.append(masses_Msolar, _snr_fiducial['mass_msun'])
    values = np.append(values, _snr_fiducial['snr'][case_key])
    order = np.argsort(masses)
    return masses[order], values[order]


def draw_snr_envelope(ax, case_key, parameter_pairs, central_pair, central_label,
                      range_label, title, show_fiducial=False):
    case = SNR_CASES[case_key]
    values = snr_values(case_key, parameter_pairs)
    central = snr_values(case_key, [central_pair])[0]
    # Interpolate each model before taking the envelope, so crossings are
    # preserved and the central model always remains inside the shaded band.
    smooth_values = PchipInterpolator(logmass, values, axis=1)(logmass_smooth)
    lower = smooth_values.min(axis=0)
    upper = smooth_values.max(axis=0)

    interpolator = PchipInterpolator(logmass, central)
    ax.plot(
        10**logmass_smooth, interpolator(logmass_smooth),
        label=central_label, color=case['color'], linestyle='solid', linewidth=2,
    )
    ax.fill_between(
        10**logmass_smooth, lower, upper,
        color=case['color'], alpha=0.22, linewidth=0, label=range_label,
    )
    if show_fiducial:
        curve_masses, curve_values = fiducial_snr_values(case_key)
        curve = PchipInterpolator(np.log10(curve_masses), curve_values)
        fiducial_logmass = np.log10(_snr_fiducial['mass_msun'])
        curve_grid = np.sort(np.append(logmass_smooth, fiducial_logmass))
        marker_index = int(np.flatnonzero(curve_grid == fiducial_logmass)[0])
        ax.plot(10**curve_grid, curve(curve_grid),
                color=case['color'], linestyle='--', linewidth=2,
                marker='*', markevery=[marker_index], markersize=12,
                markeredgecolor='black', markeredgewidth=0.7, zorder=5,
                label=r'$t_q=10^6\,\mathrm{yr}$')
    # Highlight the comparison interval within the scanned host-mass range.
    ax.axvspan(1e12, 1e13, color='0.92', linewidth=0, zorder=0)
    ax.set_xscale('log')
    ax.set_xlabel(r'$M_e$ [$M_\odot$]')
    ax.set_ylabel('SNR')
    ax.set_xlim(masses_Msolar.min(), masses_Msolar.max())
    ax.set_xticks(10.0**MASS_TICK_LOGS)
    ax.grid(which='major', **DEFAULT_GRID)
    ax.set_title(title)
    ax.legend(loc='upper left', handlelength=1.25, labelspacing=0.2, borderpad=0.25)
    lo, hi = ax.get_ylim()
    headroom = 0.35 if show_fiducial else 0.15
    ax.set_ylim(lo, hi + headroom*(hi-lo))  # Keep the legend clear of the SNR curves.


tq_triples = [(int(log_tq), SNR_HEADLINE[1], SNR_HEADLINE[2]) for log_tq in SNR_TQ_LOG10_VALUES]
history_triples = [(SNR_HEADLINE[0], int(C), float(alpha)) for alpha, C in SNR_ALLOWED_HISTORIES]
HEADLINE_LABEL = rf'$\alpha={SNR_HEADLINE[2]}$, $\bar C={SNR_HEADLINE[1]}$'
plot_specs = [
    dict(case_key='mm_hd', parameter_pairs=tq_triples, central_pair=SNR_HEADLINE,
         central_label=rf'$t_q=10^{SNR_HEADLINE[0]}\,\mathrm{{yr}}$',
         range_label=r'$10^4\!\leq t_q/\mathrm{yr}\leq10^8$',
         title=r'MegaMapper $\times$ CMB-HD; ' + HEADLINE_LABEL,
         filename='SNR_MM_CMB_HD_vary_tq.pdf', show_fiducial=True),
    dict(case_key='vro_so', parameter_pairs=tq_triples, central_pair=SNR_HEADLINE,
         central_label=rf'$t_q=10^{SNR_HEADLINE[0]}\,\mathrm{{yr}}$',
         range_label=r'$10^4\!\leq t_q/\mathrm{yr}\leq10^8$',
         title=r'Rubin $\times$ CMB-SO; ' + HEADLINE_LABEL,
         filename='SNR_VRO_CMB_SO_vary_tq.pdf', show_fiducial=True),
    dict(case_key='mm_hd', parameter_pairs=history_triples, central_pair=SNR_HEADLINE,
         central_label=HEADLINE_LABEL, range_label=r'allowed $(\alpha,\bar C)$',
         title=rf'MegaMapper $\times$ CMB-HD; $t_q=10^{SNR_HEADLINE[0]}\,\mathrm{{yr}}$',
         filename='SNR_MM_CMB_HD_allowed_histories.pdf'),
    dict(case_key='vro_so', parameter_pairs=history_triples, central_pair=SNR_HEADLINE,
         central_label=HEADLINE_LABEL, range_label=r'allowed $(\alpha,\bar C)$',
         title=rf'Rubin $\times$ CMB-SO; $t_q=10^{SNR_HEADLINE[0]}\,\mathrm{{yr}}$',
         filename='SNR_VRO_CMB_SO_allowed_histories.pdf'),
]

for spec in plot_specs:
    if spec['filename'] not in globals().get('SNR_OUTPUT_FILENAMES', {s['filename'] for s in plot_specs}):
        continue
    fig, ax = paper_subplots(spec['filename'], figsize=FIGSIZE)
    draw_snr_envelope(ax, **{key: value for key, value in spec.items() if key != 'filename'})
    save_paper_figure(fig, os.path.join(output_folder, spec['filename']))
    plt.show()

fig, axes = paper_subplots('SNR.pdf', 2, 2, figsize=(12, 9), sharex=True)
for ax, spec in zip(axes.flat, plot_specs):
    draw_snr_envelope(ax, **{key: value for key, value in spec.items() if key != 'filename'})
save_paper_figure(fig, os.path.join(output_folder, 'SNR.pdf'))
plt.show()

