"""Full-range helium-amplitude Fisher forecasts with original Sorini gas.

Run: OMP_NUM_THREADS=2 python -m forecasts.fisher_gas_forecast
Reuses the provenance-checked, uncoadded spectra and inverse-variance density
from forecasts.total_snr. No input spectra, current paper, or headline SNRs
are changed. All amplitudes are dimensionless and have fiducial value one.
"""
from pathlib import Path
import hashlib
import json
import os

import numpy as np
from forecasts.snr_grid import resolve_saved_path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/forecasts/fisher_forecast'
Z_EDGES = np.arange(2., 5.01, .5)
SCENARIOS = ('fixed', 'shared_total', 'shared_split', 'binned_total', 'binned_split')
LABELS = {
    'fixed': 'Gas fixed',
    'shared_total': 'One gas amplitude, shared across redshift',
    'shared_split': 'Separate 1h and 2h amplitudes, shared across redshift',
    'binned_total': 'One gas amplitude per redshift bin',
    'binned_split': 'Separate 1h and 2h amplitudes per redshift bin',
}


def digest(path):
    return hashlib.sha256(resolve_saved_path(path).read_bytes()).hexdigest()


def quadrature_weights(z):
    """Positive node weights exactly equivalent to -trapz on decreasing z."""
    z = np.asarray(z, dtype=float)
    if (z.ndim != 1 or len(z) < 2 or not np.all(np.isfinite(z))
            or np.any(np.diff(z) >= 0)):
        raise ValueError('redshifts must be finite and strictly decreasing')
    intervals = -np.diff(z)
    return np.r_[intervals, 0.] / 2 + np.r_[0., intervals] / 2


def nuisance_templates(z, one, two, scenario, edges=Z_EDGES):
    """Columns of the derivative matrix, with shape [z,k,nuisance].

    Binned amplitudes are piecewise constant at the existing redshift nodes;
    quadrature weights remain those of the headline forecast. No averaging of
    the spectra over either k or redshift is performed.
    """
    z, one, two = [np.asarray(x, dtype=float) for x in (z, one, two)]
    if one.ndim != 2 or one.shape != two.shape or one.shape[0] != len(z):
        raise ValueError('matching [redshift,k] gas spectra required')
    if scenario not in SCENARIOS:
        raise ValueError('unknown nuisance scenario')
    if scenario == 'fixed':
        return np.empty((*one.shape, 0)), []
    components = [('a_g', one + two)] if scenario.endswith('total') else [('a_1h', one), ('a_2h', two)]
    if scenario.startswith('shared'):
        return np.stack([v for _, v in components], axis=-1), [n for n, _ in components]
    edges = np.asarray(edges, dtype=float)
    if (edges.ndim != 1 or len(edges) < 2 or np.any(np.diff(edges) <= 0)
            or not np.all(np.isfinite(edges)) or z.min() < edges[0] or z.max() > edges[-1]):
        raise ValueError('increasing bin edges must cover all redshifts')
    groups = np.minimum(np.searchsorted(edges, z, side='right') - 1, len(edges)-2)
    columns, names = [], []
    for j in range(len(edges)-1):
        mask = groups == j
        if not np.any(mask):
            continue
        for name, component in components:
            columns.append(component * mask[:, None])
            names.append(f'{name}_z{edges[j]:g}_{edges[j+1]:g}')
    return np.stack(columns, axis=-1), names


def amplitude_forecast(signal, nuisance, precision):
    """Fisher information and marginalized error, using a stable projection.

    The precision already includes redshift quadrature. Normalize derivative
    columns before SVD to avoid a dependence on spectrum units or nuisance
    normalization. Redundant nuisance directions are projected only once.
    """
    signal, nuisance, precision = [np.asarray(x, dtype=float) for x in (signal, nuisance, precision)]
    if (precision.shape != signal.shape or nuisance.shape[:-1] != signal.shape
            or not all(np.all(np.isfinite(x)) for x in (signal, nuisance, precision))
            or np.any(precision < 0)):
        raise ValueError('finite matching spectra and nonnegative precision required')
    root_weight = np.sqrt(precision.ravel())
    y = signal.ravel() * root_weight
    n_nuisance = nuisance.shape[-1]
    t = nuisance.reshape((signal.size, n_nuisance)) * root_weight[:, None]
    raw_info = float(y @ y)
    residual = y.copy()
    nuisance_rank = 0
    if n_nuisance:
        norm = np.linalg.norm(t, axis=0)
        active = norm > 0
        if np.any(active):
            u, singular, _ = np.linalg.svd(t[:, active] / norm[active], full_matrices=False)
            nuisance_rank = int(np.count_nonzero(singular > singular[0]*1e-12))
            basis = u[:, :nuisance_rank]
            residual -= basis @ (basis.T @ y)
    information = float(residual @ residual)
    if information < raw_info * 1e-24:
        information = 0.
    design = np.column_stack((y, t))
    fisher = design.T @ design
    norm = np.linalg.norm(design, axis=0)
    covariance, condition = None, None
    if np.all(norm > 0):
        _, singular, vt = np.linalg.svd(design / norm, full_matrices=False)
        if len(singular) == len(norm) and singular[-1] > singular[0]*1e-12:
            scaled_cov = (vt.T / singular**2) @ vt
            covariance = scaled_cov / norm[:, None] / norm[None, :]
            condition = float((singular[0]/singular[-1])**2)
            np.testing.assert_allclose(1/covariance[0, 0], information, rtol=2e-8, atol=1e-20)
    return dict(snr=float(np.sqrt(information)), sigma_A_He=float(1/np.sqrt(information)) if information else None,
                information=information, fixed_information=raw_info,
                retained_information=information/raw_info if raw_info else None,
                nuisance_count=n_nuisance, nuisance_rank=nuisance_rank,
                fisher=fisher.tolist(), covariance=None if covariance is None else covariance.tolist(),
                scaled_fisher_condition=condition)


def check_inputs(report):
    assert report['complete'] and report['gas_model'] == 'Sorini halo gas: Pge1h + Pge2h'
    for field in ('source_sha256', 'analysis_sha256', 'input_sha256'):
        for path, expected in report[field].items():
            if digest(ROOT/path) != expected:
                raise ValueError(f'Input provenance changed: {path}; rerun forecasts.total_snr')
    for entry in report['cases'].values():
        assert digest(ROOT/entry['spectra_file']) == entry['spectra_sha256']


def make_figure(report):
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/he_reionization_matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9,
                         'legend.fontsize': 9, 'xtick.labelsize': 9, 'ytick.labelsize': 9})
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 3.6), sharex=True)
    style = {'fixed': ('#222222', '-'), 'shared_total': ('#386cb0', '-'),
             'shared_split': ('#d07822', '-'), 'binned_total': ('#386cb0', '--'),
             'binned_split': ('#d07822', '--')}
    labels = ['Gas fixed', 'One amplitude, shared in z', '1h and 2h amplitudes, shared in z',
              'One amplitude per z bin', '1h and 2h amplitudes per z bin']
    for ax, (case, entry) in zip(axes, report['cases'].items()):
        for name, label in zip(SCENARIOS, labels):
            color, line = style[name]
            ax.plot(report['k_edges_mpc'][1:], entry['cumulative_snr'][name], color=color,
                    ls=line, lw=1.5, label=label)
        ax.set(xscale='log', xlim=(.01, 3), ylim=(0, entry['forecasts']['fixed']['snr']*1.08),
               xlabel=r'Maximum $k_S$ [$\mathrm{Mpc}^{-1}$]', ylabel=r'Cumulative $1/\sigma(A_{\rm He})$',
               title='MegaMapper / CMB-HD' if case == 'mm_hd' else 'VRO / CMB-SO')
        ax.grid(alpha=.22)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(.5, .005))
    fig.tight_layout(rect=(0, .23, 1, 1))
    path = OUT/'fisher_gas_forecast.pdf'
    fig.savefig(path)
    fig.savefig(OUT/'fisher_gas_forecast.png', dpi=180)
    plt.close(fig)
    return path


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    input_path = ROOT/'output/forecasts/total_snr/results.json'
    baseline = json.loads(input_path.read_text())
    check_inputs(baseline)
    report = dict(complete=False, model=baseline['model'], gas_model=baseline['gas_model'],
                  redshift_support=baseline['redshift_support'], k_range_mpc=baseline['k_range_mpc'],
                  nbins=baseline['nbins'], z_nuisance_edges=Z_EDGES.tolist(),
                  k_edges_mpc=np.geomspace(.01, 3., baseline['nbins']+1).tolist(),
                  covariance='Fixed fiducial headline kSZ covariance; no gas priors or amplitude positivity bounds.',
                  quadrature='Original trapezoidal redshift-node weights; spectra are not redshift-coadded.',
                  input_file=str(input_path.relative_to(ROOT)), input_sha256=digest(input_path),
                  generator_sha256=digest(__file__), cases={})
    for case, entry in baseline['cases'].items():
        with np.load(resolve_saved_path(ROOT/entry['spectra_file']), allow_pickle=False) as saved:
            d = dict(saved)
        z, signal = d['z'], d['helium']
        np.testing.assert_allclose(d['gas'], d['gas_one']+d['gas_two'], rtol=1e-13)
        precision = quadrature_weights(z)[:, None] * d['weight']
        forecasts, cumulative = {}, {}
        for scenario in SCENARIOS:
            t, names = nuisance_templates(z, d['gas_one'], d['gas_two'], scenario)
            forecasts[scenario] = dict(label=LABELS[scenario], parameters=['A_He', *names],
                                       **amplitude_forecast(signal, t, precision))
            cumulative[scenario] = [amplitude_forecast(signal[:, :j], t[:, :j], precision[:, :j])['snr']
                                    for j in range(1, signal.shape[1]+1)]
            assert np.all(np.diff(cumulative[scenario]) >= -1e-8)
        np.testing.assert_allclose(forecasts['fixed']['snr'], entry['snr']['helium'], rtol=1e-13)
        np.testing.assert_allclose((precision*signal**2).sum(axis=0), entry['snr2_bins']['helium'], rtol=1e-13)
        # Nested nuisance spaces must never increase the available information.
        for less, more in [('fixed', 'shared_total'), ('shared_total', 'shared_split'),
                           ('shared_total', 'binned_total'), ('shared_split', 'binned_split'),
                           ('binned_total', 'binned_split')]:
            assert forecasts[less]['snr'] >= forecasts[more]['snr']-1e-10
        sensitivity = {}
        for dz in (1., .5, .25):
            t, _ = nuisance_templates(z, d['gas_one'], d['gas_two'], 'binned_split', np.arange(2., 5.+dz/2, dz))
            answer = amplitude_forecast(signal, t, precision)
            sensitivity[str(dz)] = {k: answer[k] for k in ('snr', 'sigma_A_He', 'nuisance_count')}
        # A limiting check permits a separate pair of amplitudes at every node.
        edges = np.r_[2., (z[::-1][:-1]+z[::-1][1:])/2, 5.]
        t, _ = nuisance_templates(z, d['gas_one'], d['gas_two'], 'binned_split', edges)
        answer = amplitude_forecast(signal, t, precision)
        sensitivity['each_redshift_node'] = {k: answer[k] for k in ('snr', 'sigma_A_He', 'nuisance_count')}
        report['cases'][case] = dict(forecasts=forecasts, cumulative_snr=cumulative,
            redshift_bin_sensitivity=sensitivity, sampled_redshift_range=[float(z[-1]), float(z[0])],
            number_of_redshift_nodes=len(z), spectra_file=entry['spectra_file'], spectra_sha256=entry['spectra_sha256'])
        print(case, {k: round(v['snr'], 6) for k, v in forecasts.items()}, flush=True)
        print('Redshift freedom:', sensitivity, flush=True)
    path = make_figure(report)
    report['figure'] = str(path.relative_to(ROOT))
    report['figure_sha256'] = digest(path)
    report['checks'] = ['Fixed-gas SNR and all 56 k-bin contributions reproduce headline forecasts to rtol=1e-13.',
                        'All full-rank Fisher inversions agree with the independent nuisance projection.',
                        'Adding nested gas freedoms never increases SNR; cumulative SNR is monotonic.',
                        'Original spectra and scientific-source hashes verified before use.']
    report['complete'] = True
    (OUT/'results.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
