"""Bubble-component and gas-nuisance history scans at t_q=10^4 yr.

Run ``OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -m
forecasts.analysis.halo_history_scan``. Uses six sampled (alpha,C) pairs and seven
host masses, with each history's own kSZ coefficient and current covariance.
Existing lifetime results and all physical sources remain read-only.
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from core.survey_inputs import FORECAST_REDSHIFT_RANGE

from forecasts.survey.aso_goal_forecasts import save, shared_galaxy_kernels
from forecasts.analysis.fisher_gas_forecast import Z_EDGES, amplitude_forecast, nuisance_templates, quadrature_weights
from forecasts.analysis.halo_component_scan import verified_scan_report
from forecasts.analysis.halo_component_snr import split_forecast
from forecasts.analysis.model_scan_fisher import inverse_variance_density, read_npz, verify_hashes
from forecasts.snr.snr_grid import ROOT, LinearPowerCache, digest, resolve_saved_path, source_provenance


BASE = ROOT / 'output/forecasts/aso_foregrounds'
OUT = ROOT / 'output/forecasts/halo_component_snr'
CACHE = OUT / 'history_components'
CASES = ('mm_hd', 'vro_aso', 'mm_aso')
HISTORIES = ((2., 2), (2., 3), (2., 4), (2., 5), (2.3, 1), (2.3, 2))
MASS_LABELS = ((10., 1e10), (10.5, 5e10), (11., 1e11), (11.5, 5e11),
               (12., 1e12), (12.5, 5e12), (13., 1e13))


def verified_history_report():
    """Load only a completed history scan whose full provenance is current."""
    report = json.loads((OUT / 'history_scan_results.json').read_text())
    if not report['complete'] or report['source_sha256'] != source_provenance():
        raise ValueError('Halo history scan is incomplete or has stale scientific sources')
    for field in ('analysis_sha256', 'input_sha256', 'component_cache_sha256'):
        verify_hashes(report[field])
    expected = {(4, alpha, C, mass) for alpha, C in HISTORIES for _, mass in MASS_LABELS}
    actual = {(r['log10_tq_yr'], r['alpha'], r['C'], r['mass_msun']) for r in report['results']}
    if len(report['results']) != 42 or actual != expected:
        raise ValueError('History scan must contain all 42 t_q=10^4 models')
    for row in report['results']:
        if report['component_cache_sha256'][row['component_cache_file']] != row['component_cache_sha256']:
            raise ValueError('Inconsistent history-component cache provenance')
        if set(row['halo']) != set(CASES) or not 2.5 <= row['completion_redshift'] <= 3.:
            raise ValueError('Incomplete survey coverage or invalid history selection')
    return report


def table_history(path, lifetime, mass, C):
    """Check all table metadata and extract its unique decreasing-z history."""
    values = np.loadtxt(path, delimiter=',', skiprows=1, usecols=(0, 1, 2, 3, 4))
    for col, expected in ((0, lifetime), (1, mass), (3, C)):
        np.testing.assert_allclose(values[:, col], expected, rtol=1e-14, atol=0)
    z = np.unique(values[:, 2])[::-1]
    history = np.array([np.unique(values[values[:, 2] == node, 4]).item() for node in z])
    assert np.all(np.isfinite(history)) and np.all((history >= 0) & (history <= 1))
    assert np.all(np.diff(history) >= -1e-14)
    return z, history


def independent_tied_snr(z, signal, gas_one, gas_two, precision, split):
    """Check nuisance projection via independent per-bin normal equations."""
    groups = np.minimum(np.searchsorted(Z_EDGES, z, side='right') - 1, len(Z_EDGES)-2)
    information = 0.
    for group in np.unique(groups):
        mask = groups == group
        root = np.sqrt(precision[mask]).ravel()
        y = signal[mask].ravel() * root
        cols = [gas_one[mask].ravel() * root]
        if split:
            cols.append(gas_two[mask].ravel() * root)
        design = np.column_stack(cols)
        norm = np.linalg.norm(design, axis=0)
        design = design[:, norm > 0] / norm[norm > 0]
        if design.shape[1]:
            gram, cross = design.T @ design, design.T @ y
            assert np.linalg.cond(gram) < 1e10
            information += float(y @ y - cross @ np.linalg.solve(gram, cross))
        else:
            information += float(y @ y)
    assert information >= -1e-12
    return float(np.sqrt(max(information, 0.)))


def main():
    from QLFmodel.qlf_functions import QLF_model, x_HeIII_capped
    from QLFmodel.bubble_pdf_cache import cached_bubble_extraction
    from forecasts.snr.optimistic_scan import completion_redshift
    from core.camb_wrapper import Power_Spectra
    from core.kszfunctions import KSZ_coeff
    from core.my_units import Mpc, MSolar
    from core.preamble import H
    from core.surveyclass import VRO, megamapper

    started = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    sources = source_provenance()
    analyses = {str(p.relative_to(ROOT)): digest(p) for p in (
        Path(__file__), ROOT / 'forecasts/analysis/halo_component_scan.py',
        ROOT / 'forecasts/analysis/halo_component_snr.py', ROOT / 'forecasts/analysis/fisher_gas_forecast.py',
        ROOT / 'forecasts/analysis/model_scan_fisher.py', ROOT / 'QLFmodel/bubble_pdf_cache.py',
        ROOT / 'forecasts/survey/aso_goal_forecasts.py', ROOT / 'forecasts/snr/optimistic_scan.py')}
    inputs = {}

    def load_report(path):
        value = json.loads(path.read_text())
        assert value['complete'], path
        inputs[str(path.relative_to(ROOT))] = digest(path)
        return value

    headline = load_report(BASE / 'results.json')
    assert headline['sources'] == sources and headline['rsd']['enabled']
    verify_hashes(headline['analysis_sha256'])
    verify_hashes(headline['files'], BASE)
    lifetime = verified_scan_report()
    inputs['output/forecasts/halo_component_snr/scan_results.json'] = digest(OUT / 'scan_results.json')
    reference_rows = {r['mass_msun']: r for r in lifetime['results'] if r['log10_tq_yr'] == 4}
    assert len(reference_rows) == 7
    for row in reference_rows.values():
        inputs[row['component_cache_file']] = row['component_cache_sha256']

    weights, gas, hubs, skies = {}, {}, {}, {}
    for case in CASES:
        for suffix, destination in (('weights', weights), ('spectra', gas)):
            path = BASE / f'{case}_{suffix}.npz'
            inputs[str(path.relative_to(ROOT))] = digest(path)
            destination[case] = read_npz(path)
        w, g = weights[case], gas[case]
        np.testing.assert_array_equal(w['z'], g['z'])
        np.testing.assert_allclose(w['kmean'] * Mpc, g['k_mpc'], rtol=1e-14)
        hubs[case] = H(w['z'])
        skies[case] = (VRO if case.startswith('vro') else megamapper).fsky
    reference = weights['vro_aso']
    for case in CASES:
        for field in ('z', 'mask', 'kmean'):
            np.testing.assert_array_equal(weights[case][field], reference[field])
    for field in ('gas_one', 'gas_two'):
        np.testing.assert_array_equal(gas['mm_hd'][field], gas['mm_aso'][field])

    # Only compare histories and K(z) with t_q=10^6 inputs; their bubble
    # spectra and SNRs must never be substituted into this t_q=10^4 scan.
    tq6 = load_report(BASE / 'scan_fisher_allowed.json')
    assert tq6['source_sha256'] == sources
    verify_hashes(tq6['fisher_analysis_sha256'])
    verify_hashes(tq6['fisher_input_sha256'])
    history_reference = {}
    for alpha, C in HISTORIES:
        row = next(r for r in tq6['results'] if (r['alpha'], r['C'], r['mass_msun']) == (alpha, C, 1e12))
        assert row['log10_tq_yr'] == 6
        for field, hashfield in (('data_file', 'data_sha256'),
                                 ('fisher_raw_spectra_file', 'fisher_raw_spectra_sha256')):
            assert digest(ROOT / row[field]) == row[hashfield]
            inputs[row[field]] = row[hashfield]
        z, x = table_history(resolve_saved_path(ROOT / row['data_file']), 1e6, 1e12, C)
        raw = read_npz(ROOT / row['fisher_raw_spectra_file'])
        identity = json.loads(str(raw['identity']))
        assert identity['sources'] == sources and identity['data'] == row['data_sha256']
        assert identity['alpha'] == alpha
        np.testing.assert_array_equal(z[reference['mask']], reference['z'])
        history_reference[alpha, C] = dict(z=z, x=x, coefficient=raw['coefficient'])

    histories = [dict(alpha=a, C=C, completion_redshift=completion_redshift(a, C)) for a, C in HISTORIES]
    assert all(2.5 <= h['completion_redshift'] <= 3. for h in histories)
    tasks = []
    for label, mass in MASS_LABELS:
        for alpha, C in HISTORIES:
            path = ROOT / f'QLFmodel/data_files/Nb_tq_4_Me_{label:.1f}_C_{C}_alpha_{alpha:.1f}.csv'
            assert path.exists(), path
            inputs[str(path.relative_to(ROOT))] = digest(path)
            z, x = table_history(path, 1e4, mass, C)
            expected_z, expected_x = x_HeIII_capped(C, z, sed_alpha=alpha)
            np.testing.assert_array_equal(z, expected_z)
            np.testing.assert_allclose(x, expected_x, rtol=1e-12, atol=1e-14)
            np.testing.assert_array_equal(z, history_reference[alpha, C]['z'])
            np.testing.assert_allclose(x, history_reference[alpha, C]['x'], rtol=1e-12, atol=1e-14)
            tasks.append(dict(log10_tq_yr=4, mass_msun=mass, mass_file_label=label,
                              alpha=alpha, C=C, data_file=str(path.relative_to(ROOT)),
                              data_sha256=digest(path), completion_redshift=next(
                                  h['completion_redshift'] for h in histories if (h['alpha'], h['C']) == (alpha, C))))

    report = dict(complete=False, source_sha256=sources, analysis_sha256=analyses,
        input_sha256=inputs, results=[], cases=CASES,
        model_grid=dict(log10_tq_yr=4, lifetime_yr=1e4, histories=histories,
                        mass_msun=[m for _, m in MASS_LABELS], total_models=42,
                        reference_history=dict(alpha=2.3, C=2), completion_redshift_range=[2.5, 3.]),
        allowed_histories=histories, photoz=headline['photoz'], foregrounds=headline['foregrounds'],
        rsd=headline['rsd'], redshift_support=list(FORECAST_REDSHIFT_RANGE), k_range_mpc=[.01, 3],
        definitions={**lifetime['definitions'],
            'history_span':'Six sampled (alpha,C) pairs satisfying 2.5<=z_end<=3; not a confidence interval.',
            'reference':'The same alpha=2.3,C=2,t_q=10^4 history as the lifetime scan.'},
        component_cache_sha256={})
    save(OUT / 'history_scan_results.json', report)
    linear = LinearPowerCache(Power_Spectra())
    max_reference_relative = max_quadrature_relative = max_normal_relative = 0.
    reference_checks = reused = 0
    with cached_bubble_extraction(), shared_galaxy_kernels():
        for index, task in enumerate(tasks):
            row_started = time.monotonic()
            alpha, C, mass = task['alpha'], task['C'], task['mass_msun']
            old = reference_rows[mass] if (alpha, C) == (2.3, 2) else None
            identity = dict(version=1, sources=sources, analyses=analyses,
                data=task['data_sha256'], alpha=alpha, C=C, log10_tq_yr=4,
                z=reference['z'].tolist(), k=reference['kmean'].tolist(),
                mask=reference['mask'].tolist(),
                reused_component_sha256=old['component_cache_sha256'] if old else None)
            stamp = json.dumps(identity, sort_keys=True)
            key = hashlib.sha256(stamp.encode()).hexdigest()[:24]
            cache_path = CACHE / f'components-{key}.npz'
            origin = 'history cache'
            if cache_path.exists():
                components = read_npz(cache_path)
                assert str(components.pop('identity')) == stamp
            elif old:
                components = read_npz(ROOT / old['component_cache_file'])
                old_identity = json.loads(str(components.pop('identity')))
                assert old_identity['sources'] == sources and old_identity['data'] == task['data_sha256']
                assert old_identity['alpha'] == alpha
                origin = 'validated lifetime cache'
                np.savez_compressed(cache_path, identity=stamp, **components)
            else:
                origin = 'computed'
                model = QLF_model(str(ROOT / task['data_file']), profile_alpha=alpha)
                model.ps = linear
                np.testing.assert_allclose(model.Me / MSolar, mass, rtol=1e-14)
                assert model.C == C
                np.testing.assert_array_equal(model.z[reference['mask']], reference['z'])
                components = dict(z=reference['z'], k_mpc=reference['kmean'] * Mpc,
                                  coefficient=KSZ_coeff(model), x_HeIII=model.x_HeIII, xtot=model.xtot)
                for parent, survey in (('mm_aso', megamapper), ('vro_aso', VRO)):
                    for name, method in (('one', model.Pge1h), ('two', model.Pge2h)):
                        components[f'{parent}_{name}'] = method(reference['kmean'], survey)[reference['mask']]
                np.savez_compressed(cache_path, identity=stamp, **components)
            np.testing.assert_array_equal(components['z'], reference['z'])
            expected = history_reference[alpha, C]
            np.testing.assert_allclose(components['x_HeIII'], expected['x'], rtol=1e-12, atol=1e-14)
            np.testing.assert_allclose(components['coefficient'], expected['coefficient'], rtol=1e-12, atol=0)
            if old:
                reused += 1
            row = {**task, 'component_cache_file':str(cache_path.relative_to(ROOT)),
                   'component_cache_sha256':digest(cache_path), 'halo':{}}
            for case in CASES:
                w, g = weights[case], gas[case]
                parent = 'vro_aso' if case.startswith('vro') else 'mm_aso'
                one, two = (components[f'{parent}_{term}'] for term in ('one', 'two'))
                signal = one + two
                long = w['long_hod' if case.startswith('vro') else 'long_external']
                density = inverse_variance_density(components['coefficient'][w['mask']], hubs[case],
                                                   skies[case], w['short'], long)
                precision = quadrature_weights(w['z'])[:, None] * density
                fixed = split_forecast(one, two, np.empty((*one.shape, 0)), precision)
                tied = {'fixed':fixed['tied_amplitude_snr']}
                direct = float(np.sqrt(-np.trapz(density * signal**2, w['z'], axis=0).sum()))
                np.testing.assert_allclose(tied['fixed'], direct, rtol=1e-12, atol=1e-14)
                max_quadrature_relative = max(max_quadrature_relative, abs(tied['fixed']/direct-1))
                for scenario in ('binned_one', 'binned_split'):
                    nuisance, _ = nuisance_templates(w['z'], g['gas_one'],
                        np.zeros_like(g['gas_two']) if scenario == 'binned_one' else g['gas_two'],
                        scenario.replace('_one', '_total'))
                    tied[scenario] = amplitude_forecast(signal, nuisance, precision)['snr']
                    normal = independent_tied_snr(w['z'], signal, g['gas_one'], g['gas_two'],
                                                 precision, split=scenario == 'binned_split')
                    np.testing.assert_allclose(tied[scenario], normal, rtol=2e-8, atol=1e-14)
                    max_normal_relative = max(max_normal_relative, abs(tied[scenario]/normal-1))
                assert tied['fixed'] >= tied['binned_one']-1e-10 >= tied['binned_split']-2e-10
                for term in ('one', 'two'):
                    assert fixed['conditional_snr'][term] >= fixed['joint_snr'][term]-1e-10
                values = dict(conditional_snr=fixed['conditional_snr'], joint_snr=fixed['joint_snr'],
                              tied_snr=tied, template_overlap=fixed['template_overlap'],
                              amplitude_correlation=fixed['amplitude_correlation'])
                row['halo'][case] = values
                if old:
                    for field in ('conditional_snr', 'joint_snr', 'tied_snr'):
                        for name, actual in values[field].items():
                            target = old['halo'][case][field][name]
                            np.testing.assert_allclose(actual, target, rtol=1e-12, atol=1e-14)
                            max_reference_relative = max(max_reference_relative, abs(actual/target-1))
                    reference_checks += 1
            report['results'].append(row)
            report['component_cache_sha256'][row['component_cache_file']] = row['component_cache_sha256']
            report['elapsed_seconds'] = time.monotonic()-started
            save(OUT / 'history_scan_results.json', report)
            print(f'{index+1}/42 alpha={alpha} C={C} Me={mass:.4g}: '
                  f'{time.monotonic()-row_started:.1f}s ({origin}); '
                  f'elapsed {report["elapsed_seconds"]:.1f}s', flush=True)

    assert reused == 7 and reference_checks == 21
    for hashes in (inputs, analyses, report['component_cache_sha256']):
        verify_hashes(hashes)
    assert source_provenance() == sources
    report['checks'] = dict(all_42_tq4_tables_and_histories_verified=True,
        six_completion_redshifts_in_selected_range=True,
        every_history_and_kSZ_coefficient_matches_independent_tq6_reference=True,
        model_specific_kSZ_coefficient_used_for_each_fit=True,
        seven_reference_curves_reproduce_current_lifetime_scan=True,
        reference_max_relative_difference=max_reference_relative,
        direct_quadrature_max_relative_difference=max_quadrature_relative,
        independent_normal_equation_max_relative_difference=max_normal_relative,
        nested_gas_nuisances_never_increase_snr=True,
        joint_component_snr_never_exceeds_conditional=True,
        original_inputs_and_scientific_sources_unchanged=True)
    report['complete'] = True
    save(OUT / 'history_scan_results.json', report)
    save(OUT / 'history_scan_validation.json', dict(complete=True,
        report_sha256=digest(OUT / 'history_scan_results.json'),
        elapsed_seconds=report['elapsed_seconds'], checks=report['checks']))
    print(json.dumps(report['checks'], indent=2), flush=True)


if __name__ == '__main__':
    main()
