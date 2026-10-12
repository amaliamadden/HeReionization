"""Controlled Wilson--White luminosity-function/HOD comparison.

Run from the repository root::

    OMP_NUM_THREADS=2 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/uv-lf-mpl \
        python -m analysis.rubin_uv_lf_comparison

User-selected sample: apparent rest-UV magnitude <24.5, S(M,z)=1.
LF parameters: Table 3, linear M*/alpha and log-linear phi* interpolation.
This is an ideal UV population, not a calibrated Rubin catalog. The Shuntov
stellar-mass HOD is density matched, not calibrated to UV selection. No
photo-z scatter or interlopers are included. Sky fraction and helium model
are fixed to the existing headline comparison, so these are conditional SNRs.

Both density models are evaluated with external bias and full beta_g(k).
The LF external bias is Eq. (2.7) at the same magnitude limit, used only as a
diagnostic; at z~2 it is an unvalidated extrapolation. The LF+HOD result is
the adopted production alternative. This comparison does not replace existing
paper figures or forecasts.
"""

import hashlib
import json
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/rubin_uv_lf_comparison'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(report):
    temporary = OUT/'results.tmp.json'
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    temporary.replace(OUT/'results.json')


def plot(report):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), layout='constrained')
    for name, label, color in [('table5', 'Previous Table 5 model', '#777777'),
                               ('uv_lf', r'UV LF: $m<24.5$, $S=1$', '#2454a4')]:
        d = report['diagnostics'][name]
        z = np.array(d['z'])
        axes[0].semilogy(z, d['density_mpc3'], color=color, label=label)
        axes[1].plot(z, d['beta_g_zero'], color=color, label=label+' HOD')
    d = report['diagnostics']['uv_lf']
    z = np.array(d['z'])
    reference = np.array(d['external_bias'])
    axes[1].plot(z[z >= 3], reference[z >= 3], '--', color='#d07c23', label='UV empirical bias fit')
    axes[1].plot(z[z < 3], reference[z < 3], ':', color='#d07c23', label=r'Fit extrapolation below $z=3$')
    axes[0].set(xlabel='Redshift', ylabel=r'$n_g$ [physical Mpc$^{-3}$]', title='Comoving galaxy density')
    axes[1].set(xlabel='Redshift', ylabel='Large-scale galaxy bias', title='Independent clustering check')
    values, labels = [], []
    for name, label in [('table5', 'Table 5'), ('uv_lf', 'UV LF')]:
        for bias, title in [('external_bg', 'external bias'), ('hod_beta_g', 'HOD bias')]:
            values.append(report['forecasts'][name][bias]['snr'])
            labels.append(label+'\n'+title)
    bars = axes[2].bar(np.arange(4), values, color=['#aaaaaa', '#777777', '#7c9bcf', '#2454a4'])
    axes[2].bar_label(bars, fmt='%.2f', padding=3)
    axes[2].set_xticks(np.arange(4), labels, fontsize=9)
    axes[2].set(ylabel='Total SNR', ylim=(0, max(values)*1.18), title='Fixed helium model + CMB-SO')
    for ax in axes[:2]:
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.suptitle('Controlled comparison: ideal UV selection; photo-z errors omitted', fontsize=12)
    figure_dir = ROOT/'figures/diagnostics/rubin_uv_lf_comparison'
    figure_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_dir/'comparison.png', dpi=180)
    fig.savefig(figure_dir/'comparison.pdf')
    plt.close(fig)


def main():
    from analysis.bubble_pdf_cache import cached_bubble_extraction
    from analysis.snr_grid import LinearPowerCache
    from analysis.survey_bias_comparison import survey_weights, factored_snr
    from QLFmodel.qlf_functions import QLF_model
    from core.surveyclass import VRO_table5, CMB_SO, rubin_luminosity_function_survey
    from core.my_units import Mpc, MSolar
    from core.uv_luminosity_function import absolute_magnitude_limit
    import core.kszfunctions as ksz

    OUT.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    ksz.ps = LinearPowerCache(ksz.ps)
    surveys = {'table5': VRO_table5, 'uv_lf': rubin_luminosity_function_survey(24.5, completeness=1.)}
    filename = ROOT/'QLFmodel/data_files/Nb_tq_4_Me_12.0_C_2_alpha_2.3.csv'
    files = list((ROOT/'core').glob('*.py')) + list((ROOT/'QLFmodel').glob('*.py'))
    files += [Path(__file__), ROOT/'analysis/survey_bias_comparison.py',
              ROOT/'analysis/bubble_pdf_cache.py', ROOT/'analysis/snr_grid.py']
    files += list((ROOT/'core/cmb').glob('*.csv'))
    report = dict(complete=False, model=dict(alpha=2.3, C=2, lifetime_yr=1e4,
                  host_mass_msun=1e12), fsky=.5, cmb='Simons Observatory',
                  data_file=str(filename.relative_to(ROOT)), data_sha256=digest(filename),
                  source_sha256={str(p.relative_to(ROOT)): digest(p) for p in files},
                  assumptions=__doc__, survey_sources={k: v.source for k,v in surveys.items()},
                  diagnostics={}, forecasts={}, verification=[])
    # Keep diagnostic evaluations within CAMB's 256-redshift transfer limit.
    z = np.unique(np.r_[np.linspace(5., 2., 151), [2., 3., 3.8, 4., 4.9, 5.],
                          [2.457, 3.351, 3.819, 4.713]])[::-1]
    for name, survey in surveys.items():
        density = survey.ng(z)
        beta = ksz.beta_g(z, [0.], survey)[:,0]
        relative_error = ksz.hod_number_density(z, survey)/density-1
        np.testing.assert_allclose(relative_error, 0., atol=5e-4)
        report['diagnostics'][name] = dict(z=z.tolist(), density_mpc3=(density*Mpc**3).tolist(),
            external_bias=survey.bg(z).tolist(), beta_g_zero=beta.tolist(),
            log10_stellar_threshold=survey.log10_mstellar_thr(z).tolist(),
            halo_threshold_msun=(survey.Mg(z)/MSolar).tolist(),
            max_fractional_hod_density_error=float(np.max(abs(relative_error))))
        print(name, 'n_g and beta_g at z=2,3,4,5:', flush=True)
        for zi in [2.,3.,4.,5.]:
            i = np.flatnonzero(z == zi)[0]
            print(zi, float(density[i]*Mpc**3), float(beta[i]), flush=True)
    report['diagnostics']['uv_lf']['absolute_magnitude_limit'] = absolute_magnitude_limit(z,24.5).tolist()
    save(report)
    with cached_bubble_extraction():
        model = QLF_model(str(filename), profile_alpha=2.3)
    model.ps = LinearPowerCache(model.ps)
    for name, survey in surveys.items():
        print('Building forecast weights:', name, flush=True)
        weights = survey_weights(survey, model.z, {'so': CMB_SO}, 56)
        values = factored_snr(survey, model, weights)['so']
        report['forecasts'][name] = values
        np.savez_compressed(OUT/f'weights_{name}.npz', z=weights['z'], mask=weights['mask'],
            kmean=weights['kmean'], short_so=weights['short']['so'],
            long_external=weights['long']['external_bg'], long_hod=weights['long']['hod_beta_g'])
        # Verify both spectra switch consistently through the public forecast.
        for convention, use_hod in [('external_bg',False), ('hod_beta_g',True)]:
            direct = ksz.SNR(survey, CMB_SO, model, nbins=56,
                             long_mode_halo_model_bias=use_hod)
            np.testing.assert_allclose(direct, values[convention]['snr2_bins'], rtol=1e-12, atol=0)
            report['verification'].append(dict(survey=name, convention=convention,
                matches_direct_snr=True, rtol=1e-12))
        print(name, {key: values[key]['snr'] for key in ['external_bg','hod_beta_g']}, flush=True)
        report['elapsed_seconds'] = time.monotonic()-start
        save(report)
    # Reproduce the frozen paper result before interpreting the alternative.
    previous = json.loads((ROOT/'output/rubin_uv_lf_update/before/output/snr_grid_current.json').read_text())
    baseline = next(row for row in previous['results'] if
        (row['log10_tq_yr'],row['C'],row['alpha'],row['mass_msun']) == (4,2,2.3,1e12))
    np.testing.assert_allclose(report['forecasts']['table5']['external_bg']['snr'],
                               baseline['snr']['vro_so'], rtol=1e-10)
    report['verification'].append(dict(reproduces_existing_headline=True, rtol=1e-10))
    old = report['forecasts']['table5']['external_bg']['snr']
    new = report['forecasts']['uv_lf']['hod_beta_g']['snr']
    report['new_vs_previous_percent_change'] = 100*(new/old-1)
    report['complete'] = True
    report['elapsed_seconds'] = time.monotonic()-start
    save(report)
    plot(report)
    print('COMPLETE',report['elapsed_seconds'], 'seconds; SNR',old,'->',new,flush=True)


if __name__ == '__main__':
    main()
