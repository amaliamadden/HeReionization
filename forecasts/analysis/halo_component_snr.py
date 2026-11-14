"""Separate helium-bubble 1h/2h forecasts with current FG/photo-z/RSD weights.

Run: OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -m forecasts.analysis.halo_component_snr
Amplitudes have fiducial value one. Covariance and ionization history are fixed;
these are template-detection forecasts, not errors on the mean ionization history.
"""
import csv
import json
import numpy as np

from core.survey_inputs import FORECAST_REDSHIFT_RANGE

from forecasts.survey.aso_goal_forecasts import save
from forecasts.analysis.fisher_gas_forecast import amplitude_forecast, nuisance_templates, quadrature_weights
from forecasts.snr.snr_grid import ROOT, LinearPowerCache, digest, source_provenance

BASE = ROOT / 'output/forecasts/aso_foregrounds'
OUT = ROOT / 'output/forecasts/halo_component_snr'
CASES = ('vro_so', 'vro_aso_baseline', 'vro_aso', 'mm_aso', 'mm_hd')


def write_summary(report):
    lines = [
        'Separate 1-halo and 2-halo SNRs',
        '',
        'Optimistic model: tq=1e4 yr, Me=1e12 Msun, C=2, alpha=2.3.',
        'Same foreground covariance and VRO sigma_z=0.03(1+z) as the current Fisher draft.',
        'RSD: ' + report['rsd']['model'] + '.',
        f'Survey interval z={FORECAST_REDSHIFT_RANGE[0]:g}--{FORECAST_REDSHIFT_RANGE[1]:g} (actual last node 4.9449), k=0.01--3 Mpc^-1.',
        'One amplitude per helium component across all k and z; fiducial amplitudes are 1.',
        '',
        'HELIUM-BUBBLE SIGNAL, ORDINARY GAS FIXED',
        'Conditional: other helium amplitude fixed. Joint: other helium amplitude marginalized.',
        'The combined column ties the two helium amplitudes; it is not a quadrature sum.',
        'case                 1h_cond 2h_cond 1h_joint 2h_joint combined amp_corr',
    ]
    for case, entry in report['cases'].items():
        r = entry['helium']['fixed']
        values = [r['conditional_snr']['one'], r['conditional_snr']['two'],
                  r['joint_snr']['one'], r['joint_snr']['two'],
                  r['tied_amplitude_snr'], r['amplitude_correlation']]
        lines.append(f'{case:20s} ' + ' '.join(f'{v:8.3f}' for v in values))
    lines += ['', 'COMBINED HELIUM SNR, GAS NUISANCE COMPARISON',
              'Gas amplitudes vary independently in six bins of width delta_z=0.5.',
              'case                 fixed    free_gas_1h_only free_gas_1h_and_2h']
    for case, entry in report['cases'].items():
        values = [entry['helium'][n]['tied_amplitude_snr'] for n in ('fixed', 'binned_one', 'binned_split')]
        lines.append(f'{case:20s} ' + ' '.join(f'{v:16.3f}' for v in values))
    lines += ['', 'INTERPRETATION',
        'Both helium-bubble terms describe ionization inhomogeneity. In this implementation,',
        'Pge_He_2h = (epsilon/xtot) beta_g beta_He P_lin, with',
        'beta_He = -(1-x_HeIII) ln(1-x_HeIII) b_b <W>. It depends on bubble bias and',
        'window as well as the mean history, and vanishes at homogeneous completion.',
        'The mean free-electron density also multiplies the ordinary-gas signal through',
        'K(z) proportional to xtot exp(-tau), including both gas 1h and gas 2h.',
        'Schematically, K Pge_2h is proportional to',
        'exp(-tau) beta_g [xtot beta_e + epsilon beta_He] P_lin.',
        'Thus the ordinary-density 2h amplitude contains mean-ionization information, but',
        'the extra bubble 2h template is not a pure mean-ionization observable.',
        'A free ordinary-gas 2h amplitude can absorb this information. Fixing it assumes',
        'its normalization is calibrated; galaxy bias and velocity normalization remain fixed here.',
        'A physical mean-history forecast should differentiate the full K(z) Pge(z,k)',
        'with respect to history parameters and retain calibration nuisance parameters/priors.',
        'Current numbers hold K, history and covariance fixed; they are not that forecast.',
        'Hotinli et al. 2023, Eqs. (2), (4), (7): https://doi.org/10.1103/PhysRevD.107.103517',
        '', 'TOTAL GAS+HELIUM SIGNAL (DETECTION AGAINST ZERO, NOT HELIUM SIGNIFICANCE)',
        'case                 1h_cond 2h_cond 1h_joint 2h_joint combined']
    for case, entry in report['cases'].items():
        r = entry['total_gas_plus_helium']
        values = [r['conditional_snr']['one'], r['conditional_snr']['two'],
                  r['joint_snr']['one'], r['joint_snr']['two'], r['tied_amplitude_snr']]
        lines.append(f'{case:20s} ' + ' '.join(f'{v:8.3f}' for v in values))
    lines += ['', 'Validation: ' + ' '.join(report['checks']),
              'Reproduce: OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -m forecasts.analysis.halo_component_snr']
    (OUT/'summary.txt').write_text('\n'.join(lines)+'\n')


def split_forecast(one, two, nuisance, precision):
    """Project gas out of both templates, retaining their signed cross term.

    Conditional SNR holds the other helium amplitude fixed. Joint SNR is
    1/sigma after also marginalizing over the other helium amplitude.
    """
    conditional = [amplitude_forecast(s, nuisance, precision) for s in (one, two)]
    joint = [amplitude_forecast(s, np.concatenate((other[..., None], nuisance), axis=-1), precision)
             for s, other in ((one, two), (two, one))]
    total = amplitude_forecast(one + two, nuisance, precision)
    f11, f22 = [r['information'] for r in conditional]
    f12 = (total['information'] - f11 - f22) / 2
    fisher = np.array([[f11, f12], [f12, f22]])
    scale = np.sqrt(np.diag(fisher))
    correlation = fisher / scale[:, None] / scale[None, :]
    covariance = None
    if np.linalg.eigvalsh(correlation).min() > 1e-12:
        covariance = np.linalg.inv(correlation) / scale[:, None] / scale[None, :]
        np.testing.assert_allclose(1 / np.sqrt(np.diag(covariance)),
                                   [r['snr'] for r in joint], rtol=2e-8)
    return dict(conditional_snr=dict(one=conditional[0]['snr'], two=conditional[1]['snr']),
                joint_snr=dict(one=joint[0]['snr'], two=joint[1]['snr']),
                tied_amplitude_snr=total['snr'], effective_fisher=fisher,
                joint_covariance=covariance,
                template_overlap=float(correlation[0, 1]),
                amplitude_correlation=None if covariance is None else
                float(covariance[0, 1] / np.sqrt(covariance[0, 0]*covariance[1, 1])),
                cross_term_snr_squared=2*f12,
                nuisance_count=nuisance.shape[-1], nuisance_rank=total['nuisance_rank'])


def main():
    from QLFmodel.qlf_functions import QLF_model
    from core.surveyclass import VRO, megamapper
    from core.my_units import Mpc
    from QLFmodel.bubble_pdf_cache import cached_bubble_extraction

    OUT.mkdir(parents=True, exist_ok=True)
    baseline = json.loads((BASE/'results.json').read_text())
    sources = source_provenance()
    assert baseline['complete'] and baseline['sources'] == sources
    for filename, expected in baseline['analysis_sha256'].items():
        assert digest(ROOT/filename) == expected, filename
    inputs = {'output/forecasts/aso_foregrounds/results.json': digest(BASE/'results.json')}
    data = {}
    for case in CASES:
        for kind in ('spectra', 'weights'):
            path = BASE/f'{case}_{kind}.npz'
            assert digest(path) == baseline['files'][path.name], path
            inputs[str(path.relative_to(ROOT))] = digest(path)
            with np.load(path) as f:
                data[case, kind] = dict(f)

    filename = ROOT/'QLFmodel/data_files/Nb_tq_4_Me_12.0_C_2_alpha_2.3.csv'
    inputs[str(filename.relative_to(ROOT))] = digest(filename)
    report = dict(complete=False, source_sha256=sources, input_sha256=inputs,
                  analysis_sha256={str(p.relative_to(ROOT)): digest(p) for p in
                                   (ROOT/'forecasts/analysis/halo_component_snr.py', ROOT/'forecasts/analysis/fisher_gas_forecast.py',
                                    ROOT/'QLFmodel/bubble_pdf_cache.py')},
                  model=dict(data_file=str(filename.relative_to(ROOT)), log10_tq_yr=4,
                             mass_msun=1e12, C=2, alpha=2.3),
                  photoz=baseline['photoz'], foregrounds=baseline['foregrounds'],
                  rsd=baseline['rsd'],
                  redshift_support=list(FORECAST_REDSHIFT_RANGE), k_range_mpc=[.01, 3],
                  definitions=dict(conditional='Other helium amplitude fixed; listed gas nuisances marginalized.',
                                   joint='Both helium amplitudes fit independently, plus listed gas nuisances.',
                                   tied='One shared amplitude multiplying helium 1h+2h.',
                                   total='Gas+helium 1h/2h detection against zero; NOT a helium detection.',
                                   mean_history='Held fixed; K(z) and epsilon/xtot are not differentiated.'),
                  cases={})
    components = {}
    with cached_bubble_extraction():
        model = QLF_model(str(filename), profile_alpha=2.3)
        model.ps = LinearPowerCache(model.ps)
        for parent, survey in [('vro_aso', VRO), ('mm_aso', megamapper)]:
            d, w = data[parent, 'spectra'], data[parent, 'weights']
            np.testing.assert_array_equal(model.z[w['mask']], d['z'])
            np.testing.assert_allclose(w['kmean']*Mpc, d['k_mpc'], rtol=1e-12)
            print('Computing helium 1h and 2h:', parent, flush=True)
            one = model.Pge1h(w['kmean'], survey)[w['mask']]
            two = model.Pge2h(w['kmean'], survey)[w['mask']]
            np.testing.assert_allclose(one+two, d['helium'], rtol=1e-12, atol=0)
            components[parent] = (one, two)
            np.savez_compressed(OUT/f'{parent}_components.npz', z=d['z'], k_mpc=d['k_mpc'],
                                helium_one=one, helium_two=two,
                                x_HeIII=model.x_HeIII[w['mask']], xtot=model.xtot[w['mask']])

    rows = []
    for case in CASES:
        d = data[case, 'spectra']
        parent = 'vro_aso' if case.startswith('vro') else 'mm_aso'
        np.testing.assert_array_equal(d['z'], data[parent, 'spectra']['z'])
        np.testing.assert_array_equal(d['k_mpc'], data[parent, 'spectra']['k_mpc'])
        one, two = components[parent]
        np.testing.assert_allclose(one+two, d['helium'], rtol=1e-12, atol=0)
        precision = quadrature_weights(d['z'])[:, None]*d['weight']
        forecasts = {}
        for name in ('fixed', 'shared_one', 'shared_split', 'binned_one', 'binned_split'):
            scenario = name.replace('_one', '_total')
            gas_two = np.zeros_like(d['gas_two']) if name.endswith('_one') else d['gas_two']
            nuisance, names = nuisance_templates(d['z'], d['gas_one'], gas_two, scenario)
            result = split_forecast(one, two, nuisance, precision)
            result['nuisance_names'] = [n.replace('a_g', 'a_1h') for n in names]
            if name in baseline['cases'][case]['forecasts']:
                np.testing.assert_allclose(result['tied_amplitude_snr'],
                    baseline['cases'][case]['forecasts'][name]['snr'], rtol=1e-12)
            forecasts[name] = result
            rows.append(dict(case=case, gas_nuisance=name,
                             one_conditional=result['conditional_snr']['one'],
                             two_conditional=result['conditional_snr']['two'],
                             one_joint=result['joint_snr']['one'], two_joint=result['joint_snr']['two'],
                             tied=result['tied_amplitude_snr'], correlation=result['amplitude_correlation']))
        total = split_forecast(d['gas_one']+one, d['gas_two']+two,
                               np.empty((*one.shape, 0)), precision)
        report['cases'][case] = dict(helium=forecasts, total_gas_plus_helium=total,
                                    sampled_redshift_range=[float(d['z'][-1]), float(d['z'][0])])
        print(case, json.dumps({n: {k: v[k] for k in ('conditional_snr', 'joint_snr', 'tied_amplitude_snr')}
                                for n, v in forecasts.items()}), flush=True)
    assert sources == source_provenance()
    report['complete'] = True
    report['files'] = {p.name: digest(p) for p in OUT.glob('*_components.npz')}
    report['checks'] = ['Recomputed helium 1h+2h reproduces all five saved foreground spectra to rtol=1e-12.',
                        'Shared helium amplitude reproduces existing fixed/shared_split/binned_split SNRs to rtol=1e-12.',
                        'Inverse two-amplitude Fisher agrees with independent nuisance projections to rtol=2e-8.']
    save(OUT/'results.json', report)
    write_summary(report)
    with (OUT/'summary.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
