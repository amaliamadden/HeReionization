"""Gas/reionization separation with the current Figure 7 model.

Run from the repository root: python analysis/pge_separation.py
Forecasts are cached with model, survey, integration and source provenance.
The linear matter spectrum matches the two-halo term in the halo model.
No priors are imposed on the two gas-template amplitudes.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('MPLCONFIGDIR', '/tmp/he_reionization_matplotlib')

# Headline model: the most optimistic parameters compatible with existing
# constraints (alpha=2.3, C=2, t_q=1e4 yr; analysis/optimistic_scan.py).
MODEL_FILE = ROOT / 'QLFmodel/data_files/Nb_tq_4_Me_12.0_C_2_alpha_2.3.csv'
MODEL_OPTIONS = dict(bubble_profile='tanh', profile_alpha=2.3)
CASE_LABELS = dict(vro_so='VRO / CMB-SO', vro_s4='VRO / CMB-S4', mm_hd='MegaMapper / CMB-HD')
CASE_COLORS = dict(vro_so='#4565b0', vro_s4='#b64b36', mm_hd='#24815a')


def nuisance_fit(data, matter_power, error):
    """Weighted fit to A P_mm + B, including the *correlated* residual covariance.

    Infinite errors mark unsupported bins. Return covariance only on the supported
    bins, identified by ``mask``. Whiten and normalize columns before the SVD, so
    changing power-spectrum units does not affect rank or the projection.
    """
    data, matter, error = [np.asarray(v, dtype=float) for v in (data, matter_power, error)]
    if data.ndim != 1 or data.shape != matter.shape or data.shape != error.shape:
        raise ValueError('data, matter_power and error must be matching 1D arrays')
    if np.any(np.isnan(error)) or np.any(error <= 0):
        raise ValueError('errors must be positive, with infinity for unsupported bins')
    mask = np.isfinite(error)
    if mask.sum() < 2:
        raise ValueError('at least two supported bins are required')
    if not np.all(np.isfinite(data[mask])) or not np.all(np.isfinite(matter[mask])):
        raise ValueError('supported data and matter power must be finite')
    design = np.column_stack((matter[mask], np.ones(mask.sum())))
    weighted = design / error[mask, None]
    scale = np.linalg.norm(weighted, axis=0)
    if np.any(scale == 0):
        raise ValueError('the nuisance templates must be linearly independent')
    u, singular, vt = np.linalg.svd(weighted / scale, full_matrices=False)
    if singular[-1] <= 1e-12 * singular[0]:
        raise ValueError('the nuisance templates must be linearly independent')
    y = data[mask] / error[mask]
    coefficients = (vt.T @ ((u.T @ y) / singular)) / scale
    fitted = coefficients[0] * matter + coefficients[1]
    residual = data - fitted
    projector = np.eye(mask.sum()) - u @ u.T
    white_residual = projector @ y
    # R = I - U U^T is an orthogonal projector in whitened coordinates.
    # Cov(residual) = diag(error) R diag(error), generally non-diagonal.
    covariance = error[mask, None] * projector * error[None, mask]
    return dict(coefficients=coefficients, fitted=fitted, residual=residual, mask=mask,
                covariance=covariance, white_residual=white_residual,
                raw_snr=float(np.linalg.norm(y)),
                marginalized_snr=float(np.linalg.norm(white_residual)))


def weighted_template_fit(data, matter_power, error):
    result = nuisance_fit(data, matter_power, error)
    return result['coefficients'], result['fitted'], result['residual']


def projected_signal(signal, matter_power, error):
    result = nuisance_fit(signal, matter_power, error)
    return result['residual'], result['raw_snr'], result['marginalized_snr']


def experiment_cases():
    from core.surveyclass import VRO, megamapper, CMB_SO, CMB_S4, CMB_HD
    return dict(vro_so=(VRO, CMB_SO), vro_s4=(VRO, CMB_S4), mm_hd=(megamapper, CMB_HD))


def forecast_cube(model, survey, cmb, z_edges, k_edges, nz_samples):
    """Independent narrow redshift/k bands in physical Mpc units.

    Signals use the same bin-centre approximation as Delta_Pge/the notebook.
    All templates are subsequently coadded with exactly the same noise weights.
    """
    from core.my_units import Mpc
    from core.kszfunctions import Delta_Pge
    import core.gasprofile as gasprofile
    z = (z_edges[:-1] + z_edges[1:]) / 2
    nk = len(k_edges) - 1
    rows = []
    for lo, hi in zip(z_edges[:-1], z_edges[1:]):
        k, one, two, error = Delta_Pge(
            survey, cmb, model, float(lo), float(hi), nzbins=nz_samples,
            nkbins=nk, kSmin=k_edges[0]/Mpc, kSmax=k_edges[-1]/Mpc)
        rows.append(((one + two)/Mpc**3, error/Mpc**3))
    # The power-spectrum helpers expect an earliest-first redshift array.
    _, matter = model.ps.lin_spec(z[::-1], k[0], k[-1], n=nk)
    _, gas_one = gasprofile.Pge1h(k[0], k[-1], survey, z[::-1], n=nk)
    _, gas_two = gasprofile.Pge2h(k[0], k[-1], survey, z[::-1], n=nk)
    return dict(z_edges=z_edges, z=z, k_edges=k_edges, k=k*Mpc,
                reion=np.array([r[0] for r in rows]), error=np.array([r[1] for r in rows]),
                gas=(gas_one + gas_two)[::-1]/Mpc**3, matter=matter[::-1]/Mpc**3)


def forecast_signature(case_key, survey, cmb, z_edges, k_edges, nz_samples):
    digest = hashlib.sha256()
    parameters = dict(schema=1, model=MODEL_OPTIONS, case=case_key, z_edges=z_edges.tolist(),
                      k_edges=k_edges.tolist(), nz_samples=nz_samples)
    digest.update(json.dumps(parameters, sort_keys=True).encode())
    digest.update(inspect.getsource(forecast_cube).encode())
    for obj, names in ((survey, ('zarray', 'ngarray', 'bgarray', 'mginterplist', 'fsky', 'z_min', 'z_max')),
                       (cmb, ('DeltaT', 'theta', 'ell_min', 'ell_max'))):
        for name in names:
            array = np.ascontiguousarray(getattr(obj, name))
            digest.update(name.encode())
            digest.update(str((array.shape, array.dtype.str)).encode())
            digest.update(array.tobytes())
    sources = [MODEL_FILE, *sorted((ROOT/'core').glob('*.py')),
               *sorted((ROOT/'QLFmodel').glob('*.py')), *sorted((ROOT/'core/cmb').glob('*.csv'))]
    for source in sources:
        digest.update(str(source.relative_to(ROOT)).encode())
        digest.update(source.read_bytes())
    return digest.hexdigest()


def get_cubes(z_edges, k_edges, nz_samples=3):
    from QLFmodel.qlf_functions import QLF_model
    cache_dir = ROOT/'output/pge_separation_cache'
    cache_dir.mkdir(parents=True, exist_ok=True)
    cubes, provenance, model = {}, {}, None
    for key, (survey, cmb) in experiment_cases().items():
        signature = forecast_signature(key, survey, cmb, z_edges, k_edges, nz_samples)
        path = cache_dir/f'cube_{key}_{signature[:24]}.npz'
        if path.exists():
            with np.load(path) as cached:
                cubes[key] = dict(cached)
            print(key, 'cache hit', flush=True)
        else:
            if model is None:
                model = QLF_model(str(MODEL_FILE), **MODEL_OPTIONS)
            print(key, 'computing narrow-bin spectra and covariance', flush=True)
            cubes[key] = forecast_cube(model, survey, cmb, z_edges, k_edges, nz_samples)
            np.savez_compressed(path, **cubes[key])
            print(key, 'saved', flush=True)
        provenance[key] = dict(path=str(path.relative_to(ROOT)), signature=signature)
    return cubes, provenance


def coadd_cube(cube, zmin, zmax, k_group=1):
    from analysis.pge_bandpowers import coadd_bandpowers
    select = (cube['z'] > zmin) & (cube['z'] < zmax)
    if not select.any():
        raise ValueError('empty redshift interval')
    if not np.any(np.isclose(cube['z_edges'], zmin)) or not np.any(np.isclose(cube['z_edges'], zmax)):
        raise ValueError('coadded interval must align with the narrow-bin edges')
    nk = len(cube['k'])
    if nk % k_group:
        raise ValueError('k_group must divide the number of k bins')
    shape = (select.sum(), nk//k_group, k_group)
    error = cube['error'][select].reshape(shape)
    result = {}
    for field in ('reion', 'gas', 'matter'):
        result[field], result['error'] = coadd_bandpowers(cube[field][select].reshape(shape), error, axis=(0, 2))
    result['k_edges'] = cube['k_edges'][::k_group]
    result['k'] = np.sqrt(result['k_edges'][:-1]*result['k_edges'][1:])
    return result


def summarize_band(band):
    reion = nuisance_fit(band['reion'], band['matter'], band['error'])
    gas = nuisance_fit(band['gas'], band['matter'], band['error'])
    marginalized = reion['marginalized_snr']
    bias = float(np.dot(gas['white_residual'], reion['white_residual']) / marginalized) if marginalized > 1e-12 else 0.
    return dict(raw_snr=reion['raw_snr'], marginalized_snr=marginalized,
                retained_fraction=marginalized/reion['raw_snr'] if reion['raw_snr'] > 1e-12 else 0.,
                gas_mismatch_snr=gas['marginalized_snr'], gas_bias_sigma=bias,
                gas_coefficients=gas['coefficients'].tolist())


def analyze(cubes):
    results = {}
    for key, cube in cubes.items():
        edges = cube['z_edges']
        scan = []
        for i in range(0, len(edges)-1, 2):
            if i + 2 >= len(edges):
                break
            band = coadd_cube(cube, edges[i], edges[i+2])
            scan.append(dict(z=float((edges[i]+edges[i+2])/2), zmin=float(edges[i]),
                             zmax=float(edges[i+2]), **summarize_band(band)))
        broad = summarize_band(coadd_cube(cube, 3.1, 4.1))
        coarse = summarize_band(coadd_cube(cube, 3.1, 4.1, k_group=len(cube['k'])//3))
        # Conservatively let A and B vary independently in every Delta z=0.1 slice.
        individual = [summarize_band({name: cube[name][i] for name in ('reion','gas','matter','error')})
                      for i, z in enumerate(cube['z']) if 3.1 < z < 4.1]
        joint = {name: float(np.sqrt(sum(row[name]**2 for row in individual)))
                 for name in ('raw_snr', 'marginalized_snr', 'gas_mismatch_snr')}
        joint['retained_fraction'] = joint['marginalized_snr'] / joint['raw_snr']
        joint['gas_bias_sigma'] = float(sum(row['gas_bias_sigma']*row['marginalized_snr']
                                            for row in individual) / joint['marginalized_snr'])
        best = max(scan, key=lambda r:r['marginalized_snr'])
        best_band = coadd_cube(cube, best['zmin'], best['zmax'])
        k_cuts = {}
        for upper in (.6, .85, 1.2):
            keep = best_band['k_edges'][1:] <= upper + 1e-10
            cut = {name: best_band[name][keep] for name in ('reion','gas','matter','error')}
            k_cuts[str(upper)] = dict(last_bin_edge=float(best_band['k_edges'][1:][keep][-1]),
                                     **summarize_band(cut))
        results[key] = dict(scan=scan, best_raw=max(scan, key=lambda r:r['raw_snr']),
                            best_marginalized=best, k_cut_check=k_cuts,
                            broad=broad, three_display_bins=coarse,
                            twelve_k_bins=summarize_band(coadd_cube(cube, 3.1, 4.1, k_group=len(cube['k'])//12)),
                            independent_redshift_nuisance=joint)
        print(f"{key}: best narrow z={best['z']:.1f}; broad-bin SNR "
              f"{broad['raw_snr']:.3f} -> {broad['marginalized_snr']:.3f}; "
              f"gas residual norm {broad['gas_mismatch_snr']:.3f}", flush=True)
    return results



def make_plots(cubes, results):
    """Direct spectra, correlated residuals, and a uniform-width redshift scan."""
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.ticker import ScalarFormatter, NullFormatter
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    nkbins = results['nkbins']
    output = ROOT/'output/pdf/pge_separation_diagnostic.pdf'
    output.parent.mkdir(parents=True, exist_ok=True)

    def spectrum_page(pdf, intervals, title, subtitle):
        fig, axes = plt.subplots(3, 2, figsize=(10.5, 10), sharex=True)
        fig.suptitle(title, fontsize=16, y=.99)
        fig.text(.5, .955, subtitle, ha='center', fontsize=10)
        for row, (key, cube) in enumerate(cubes.items()):
            zmin, zmax = intervals[key]
            band = coadd_cube(cube, zmin, zmax)
            gas, signal, error, matter, k = [band[n] for n in ('gas','reion','error','matter','k')]
            total = gas + signal
            fit = nuisance_fit(total, matter, error)
            gfit = nuisance_fit(gas, matter, error)
            rfit = nuisance_fit(signal, matter, error)
            mask = fit['mask']
            # Display fewer points without altering the fit or SNR calculation.
            broad = coadd_cube(cube, zmin, zmax, k_group=len(k)//3)
            left, right = axes[row]
            left.plot(k, total, color='#275ca4', lw=2, label=r'$P_{ge}^{gal}+P_{ge}^{reion}$')
            left.plot(k, gas, color='#c05a35', ls='--', lw=2, label=r'$P_{ge}^{gal}$')
            left.errorbar(broad['k'], broad['gas']+broad['reion'], yerr=broad['error'],
                          xerr=np.vstack((broad['k']-broad['k_edges'][:-1], broad['k_edges'][1:]-broad['k'])),
                          fmt='o', ms=4, color='#275ca4', alpha=.7, capsize=2, lw=1)
            left.set_ylabel(r'$P_{ge}$ [Mpc$^3$]')
            left.set_title(f'{CASE_LABELS[key]} | {zmin:.1f} < z < {zmax:.1f}', loc='left', fontsize=11)
            left.legend(loc='upper right', fontsize=9, frameon=False)
            right.axhline(0, color='.6', lw=.8)
            right.plot(k[mask], fit['residual'][mask]/error[mask], color='#275ca4', lw=2, label='Total minus its best fit')
            right.plot(k[mask], gfit['residual'][mask]/error[mask], color='#c05a35', ls='--', lw=2, label='Gas minus its best fit')
            right.plot(k[mask], rfit['residual'][mask]/error[mask], color='#24815a', ls=':', lw=2, label='Surviving reionization')
            sigma = np.sqrt(np.maximum(0, np.diag(fit['covariance'])))
            right.errorbar(k[mask][::2], (fit['residual'][mask]/error[mask])[::2],
                           yerr=(sigma/error[mask])[::2],
                           fmt='o', ms=3, color='#275ca4', alpha=.65, capsize=2, lw=.8)
            extent = max(1.5, float(np.max((np.abs(fit['residual'][mask])+sigma)/error[mask]))*1.25)
            right.set_ylim(-extent, extent)
            right.set_ylabel(r'Residual / original $\sigma_k$')
            right.set_title(f"SNR {rfit['raw_snr']:.2f} → {rfit['marginalized_snr']:.2f} | "
                            f"gas residual norm {gfit['marginalized_snr']:.2f}", loc='left', fontsize=11)
            right.legend(loc='upper right', fontsize=8, frameon=True, framealpha=.95)
            for ax in (left, right):
                ax.set_xscale('log')
                ax.set_xlim(.15, 1.2)
                ax.set_xticks([.2, .3, .6, 1.])
                ax.xaxis.set_major_formatter(ScalarFormatter())
                ax.xaxis.set_minor_formatter(NullFormatter())
                ax.grid(alpha=.18)
        for ax in axes[-1]:
            ax.set_xlabel(r'$k$ [Mpc$^{-1}$]')
        fig.text(.5, .016, f'Left: three broad bandpowers; curves retain all {nkbins} k bins. Right: residuals after fitting A Pmm + B.\n'
                 'Residuals and their 1-sigma errors are divided by the original bin error; alternate error bars are shown.\n'
                 f'Residual errors are correlated. SNR uses all {nkbins} bins and the full projection.',
                 ha='center', fontsize=9)
        fig.tight_layout(rect=(0, .055, 1, .935), h_pad=2.)
        pdf.savefig(fig)
        plt.close(fig)

    with PdfPages(output) as pdf:
        spectrum_page(pdf, {key:(3.1,4.1) for key in cubes},
                      'Can the gas and reionization spectra be separated?',
                      r'Current Figure 7 interval | $\alpha=2.3$, $\bar C=2$, $t_q=10^4$ yr, $M_e=10^{12}\,M_\odot$')
        intervals = {key:(r['best_marginalized']['zmin'],r['best_marginalized']['zmax'])
                     for key,r in results['cases'].items()}
        spectrum_page(pdf, intervals, 'Best narrow redshift bin for separation',
                      r'Best projected SNR on a $\Delta z=0.2$ grid | same physical model and $k$ range')
        fig, axes = plt.subplots(2, 1, figsize=(9, 9), sharex=True)
        fig.suptitle('Redshift choice and the cost of fitting the gas', fontsize=16, y=.98)
        for key, result in results['cases'].items():
            scan = result['scan']
            z = np.array([r['z'] for r in scan])
            raw = np.array([r['raw_snr'] for r in scan])
            projected = np.array([r['marginalized_snr'] for r in scan])
            color = CASE_COLORS[key]
            axes[0].plot(z, raw, color=color, marker='o', label=CASE_LABELS[key] + ': gas fixed')
            axes[0].plot(z, projected, color=color, marker='s', ls='--', label=CASE_LABELS[key] + ': A, B free')
            axes[1].plot(z, projected, color=color, marker='s', label=CASE_LABELS[key])
        axes[0].axvline(3.6, color='.6', ls=':', label='Current broad-bin centre')
        axes[0].set_ylabel(r'SNR per $\Delta z=0.2$ bin')
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, fontsize=9, ncol=2, loc='upper center', bbox_to_anchor=(.5,.94), frameon=False)
        axes[1].set_ylabel('SNR after fitting A and B')
        axes[1].set_xlabel('Redshift bin centre')
        for ax in axes:
            ax.set_ylim(bottom=0)
            ax.grid(alpha=.2)
        axes[1].legend(frameon=False)
        fig.text(.5,.035, r'$0.15<k<1.2\ \mathrm{Mpc}^{-1}$; '+f'{nkbins} k bins; no priors on A or B.'+'\n'
                 'Each point combines two disjoint 0.1-wide slices. Completed epochs retain zero signal.\n'
                 'This scan tests equal-width bins; z=3.6 in Figure 7 labels the full 3.1 < z < 4.1 interval.',
                 ha='center', fontsize=10)
        fig.tight_layout(rect=(0,.105,1,.825), h_pad=2.)
        pdf.savefig(fig)
        plt.close(fig)

        fig, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
        fig.suptitle('Subtracted spectra in physical units', fontsize=16, y=.985)
        fig.text(.5, .947, 'Same 3.1 < z < 4.1 average and fits as page 1', ha='center', fontsize=11)
        for ax, (key, cube) in zip(axes, cubes.items()):
            band = coadd_cube(cube, 3.1, 4.1)
            for values, label, color, ls in (
                (band['gas']+band['reion'], 'Total minus its best fit', '#275ca4', '-'),
                (band['gas'], 'Gas minus its best fit', '#c05a35', '--'),
                (band['reion'], 'Surviving reionization', '#24815a', ':'),
            ):
                fit = nuisance_fit(values, band['matter'], band['error'])
                ax.plot(band['k'], fit['residual'], color=color, ls=ls, lw=2, label=label)
            ax.axhline(0, color='.65', lw=.8)
            ax.set_title(CASE_LABELS[key], loc='left', fontsize=11)
            ax.set_ylabel(r'Residual [Mpc$^3$]')
            ax.set_xscale('log')
            ax.set_xlim(.15, 1.2)
            ax.set_xticks([.2, .3, .6, 1.])
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.grid(alpha=.2)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, fontsize=9, ncol=3, loc='upper center', bbox_to_anchor=(.5,.923), frameon=False)
        axes[-1].set_xlabel(r'$k$ [Mpc$^{-1}$]')
        fig.text(.5, .025, 'Fits minimize the same forecast-weighted residuals over all supported k bins.\n'
                 'Error bars are omitted here to show the shapes; page 1 includes the correlated uncertainties.\n'
                 'The large low-k residuals have little statistical weight.', ha='center', fontsize=10)
        fig.tight_layout(rect=(0,.08,1,.89), h_pad=1.5)
        pdf.savefig(fig)
        plt.close(fig)
    print('Wrote', output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compute-only', action='store_true')
    parser.add_argument('--nkbins', type=int, default=24)
    parser.add_argument('--nz-samples', type=int, default=3)
    args = parser.parse_args()
    if args.nkbins < 12 or args.nkbins % 12:
        parser.error('--nkbins must be a positive multiple of 12')
    cubes, provenance = get_cubes(np.round(np.arange(2.5, 4.31, .1), 10),
                                  np.geomspace(.15, 1.2, args.nkbins+1), args.nz_samples)
    result = dict(analysis_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  model_file=str(MODEL_FILE.relative_to(ROOT)), model_options=MODEL_OPTIONS,
                  k_range_mpc=[.15, 1.2], nkbins=args.nkbins, fine_dz=.1, scan_dz=.2,
                  nz_samples=args.nz_samples, covariance='independent disjoint narrow bins',
                  provenance=provenance, cases=analyze(cubes))
    output = ROOT/'output/pge_separation_results.json'
    if args.nkbins != 24 or args.nz_samples != 3:
        output = output.with_name(f'pge_separation_results_nk{args.nkbins}_nz{args.nz_samples}.json')
    output.write_text(json.dumps(result, indent=2) + '\n')
    if not args.compute_only:
        make_plots(cubes, result)
        result['diagnostic_pdf_sha256'] = hashlib.sha256(
            (ROOT/'output/pdf/pge_separation_diagnostic.pdf').read_bytes()).hexdigest()
        output.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
