"""Separate bubble components and gas-nuisance choices across the lifetime scan.

Run ``OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -m
forecasts.analysis.halo_component_scan``. The same 35 lifetime-grid models and extra
fiducial host-mass node used by the existing lifetime figure are retained.
Every component sum and the two existing gas-nuisance forecasts are checked
against the current foreground/photo-z/RSD scan before publishing the report.
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from core.survey_inputs import FORECAST_REDSHIFT_RANGE

from forecasts.survey.aso_goal_forecasts import save, shared_galaxy_kernels
from forecasts.analysis.fisher_gas_forecast import amplitude_forecast, nuisance_templates, quadrature_weights
from forecasts.analysis.halo_component_snr import split_forecast
from forecasts.analysis.model_scan_fisher import inverse_variance_density, read_npz, verify_hashes
from forecasts.snr.snr_grid import ROOT, LinearPowerCache, digest, source_provenance


BASE = ROOT / 'output/forecasts/aso_foregrounds'
OUT = ROOT / 'output/forecasts/halo_component_snr'
CACHE = OUT / 'scan_components'
CASES = ('mm_hd', 'vro_aso', 'mm_aso')
KINDS = ('grid', 'fiducial')


def verified_scan_report():
    """Load the completed scan only when all scientific inputs still match."""
    report = json.loads((OUT / 'scan_results.json').read_text())
    if not report['complete'] or report['source_sha256'] != source_provenance():
        raise ValueError('Halo-component scan is incomplete or has stale scientific sources')
    for field in ('analysis_sha256', 'input_sha256', 'component_cache_sha256'):
        verify_hashes(report[field])
    if len(report['results']) != 36 or len({row['data_file'] for row in report['results']}) != 36:
        raise ValueError('Halo-component scan must contain all 36 distinct lifetime models')
    for row in report['results']:
        if report['component_cache_sha256'][row['component_cache_file']] != row['component_cache_sha256']:
            raise ValueError('Inconsistent halo-component cache provenance')
        if not all(case in row['halo'] for case in CASES):
            raise ValueError('Incomplete survey coverage in halo-component scan')
    return report


def main():
    from QLFmodel.qlf_functions import QLF_model
    from QLFmodel.bubble_pdf_cache import cached_bubble_extraction
    from core.camb_wrapper import Power_Spectra
    from core.kszfunctions import KSZ_coeff
    from core.my_units import Mpc
    from core.preamble import H
    from core.surveyclass import VRO, megamapper

    started = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    sources = source_provenance()
    analyses = {str(p.relative_to(ROOT)): digest(p) for p in (
        Path(__file__), ROOT / 'forecasts/analysis/halo_component_snr.py',
        ROOT / 'forecasts/analysis/fisher_gas_forecast.py', ROOT / 'forecasts/analysis/model_scan_fisher.py',
        ROOT / 'QLFmodel/bubble_pdf_cache.py', ROOT / 'forecasts/survey/aso_goal_forecasts.py',
    )}
    inputs = {}

    def load_report(path):
        report = json.loads(path.read_text())
        assert report['complete'], path
        inputs[str(path.relative_to(ROOT))] = digest(path)
        return report

    headline = load_report(BASE / 'results.json')
    assert headline['sources'] == sources and headline['rsd']['enabled']
    verify_hashes(headline['analysis_sha256'])
    verify_hashes(headline['files'], BASE)
    benchmark = load_report(OUT / 'results.json')
    assert benchmark['source_sha256'] == sources
    verify_hashes(benchmark['analysis_sha256'])
    verify_hashes(benchmark['input_sha256'])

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

    rows = []
    for kind in KINDS:
        scan = load_report(BASE / f'scan_fisher_{kind}.json')
        assert scan['source_sha256'] == sources
        assert scan['forecast_report_sha256'] == digest(BASE / 'results.json')
        assert scan['driver_sha256'] == digest(ROOT / 'forecasts/survey/foreground_forecasts.py')
        verify_hashes(scan['fisher_analysis_sha256'])
        verify_hashes(scan['fisher_input_sha256'])
        for case in CASES:
            assert scan['forecast_weights_sha256'][case] == digest(BASE / f'{case}_weights.npz')
        for row in scan['results']:
            assert row['C'] == 2 and row['alpha'] == 2.3
            assert digest(ROOT / row['data_file']) == row['data_sha256']
            inputs[row['data_file']] = row['data_sha256']
            assert digest(ROOT / row['fisher_raw_spectra_file']) == row['fisher_raw_spectra_sha256']
            inputs[row['fisher_raw_spectra_file']] = row['fisher_raw_spectra_sha256']
            rows.append((kind, row))
    assert len(rows) == 36 and len({r['data_file'] for _, r in rows}) == 36
    rows.sort(key=lambda item: (item[1]['mass_msun'], item[1]['log10_tq_yr']))

    report = dict(
        complete=False, source_sha256=sources, analysis_sha256=analyses,
        input_sha256=inputs, results=[], cases=CASES,
        model_grid=dict(C=2, alpha=2.3, log10_tq_yr=list(range(4, 9)),
                        grid_models=35, additional_fiducial_mass_msun=3.5e12),
        photoz=headline['photoz'], foregrounds=headline['foregrounds'], rsd=headline['rsd'],
        redshift_support=list(FORECAST_REDSHIFT_RANGE), k_range_mpc=[.01, 3],
        definitions=dict(
            conditional='Bubble component amplitude with ordinary gas and the other bubble amplitude fixed.',
            joint='Both bubble amplitudes fit independently, with ordinary gas fixed.',
            tied='One amplitude multiplies the sum of the bubble 1h and 2h terms.',
            binned_one='One ordinary-gas 1h amplitude in each of six redshift bins; gas 2h fixed.',
            binned_split='Independent ordinary-gas 1h and 2h amplitudes in each of six redshift bins.',
            covariance='Each model uses its own K(z) coefficient and the current foreground/photo-z/RSD weights; held fixed within its amplitude fit.',
            interpretation='Fixed-history template detection; not a mean-ionization or quasar-parameter forecast.'),
        component_cache_sha256={},
    )
    save(OUT / 'scan_results.json', report)
    linear = LinearPowerCache(Power_Spectra())
    max_sum_relative = max_tied_relative = max_benchmark_relative = 0.
    benchmark_checked = False
    with cached_bubble_extraction(), shared_galaxy_kernels():
        for index, (kind, original) in enumerate(rows):
            row_started = time.monotonic()
            raw_path = ROOT / original['fisher_raw_spectra_file']
            raw = read_npz(raw_path)
            raw_identity = json.loads(str(raw['identity']))
            assert raw_identity['sources'] == sources
            assert raw_identity['data'] == original['data_sha256']
            assert raw_identity['alpha'] == original['alpha']
            np.testing.assert_array_equal(raw_identity['k'], reference['kmean'])
            identity = dict(version=1, sources=sources, analyses=analyses,
                            data=original['data_sha256'], alpha=original['alpha'],
                            raw_spectra_sha256=original['fisher_raw_spectra_sha256'],
                            z=reference['z'].tolist(), k=reference['kmean'].tolist(),
                            mask=reference['mask'].tolist())
            stamp = json.dumps(identity, sort_keys=True)
            key = hashlib.sha256(stamp.encode()).hexdigest()[:24]
            cache_path = CACHE / f'components-{key}.npz'
            cached = cache_path.exists()
            if cached:
                components = read_npz(cache_path)
                assert str(components.pop('identity')) == stamp
            else:
                model = QLF_model(str(ROOT / original['data_file']), profile_alpha=original['alpha'])
                model.ps = linear
                np.testing.assert_array_equal(model.z[reference['mask']], reference['z'])
                components = dict(z=reference['z'], k_mpc=reference['kmean'] * Mpc,
                                  coefficient=KSZ_coeff(model), x_HeIII=model.x_HeIII,
                                  xtot=model.xtot)
                for parent, survey in (('mm_aso', megamapper), ('vro_aso', VRO)):
                    for name, method in (('one', model.Pge1h), ('two', model.Pge2h)):
                        components[f'{parent}_{name}'] = method(reference['kmean'], survey)[reference['mask']]
                np.savez_compressed(cache_path, identity=stamp, **components)
            np.testing.assert_array_equal(components['z'], reference['z'])
            np.testing.assert_allclose(components['coefficient'], raw['coefficient'], rtol=1e-13, atol=0)
            for parent in ('mm_aso', 'vro_aso'):
                summed = components[f'{parent}_one'] + components[f'{parent}_two']
                np.testing.assert_allclose(summed, raw[parent], rtol=1e-12, atol=0)
                relative = np.divide(abs(summed-raw[parent]), abs(raw[parent]),
                                     out=np.zeros_like(summed), where=raw[parent] != 0)
                max_sum_relative = max(max_sum_relative, float(relative.max()))

            row = {key: original[key] for key in (
                'data_file', 'data_sha256', 'log10_tq_yr', 'mass_msun', 'C', 'alpha',
                'fisher_raw_spectra_file', 'fisher_raw_spectra_sha256')}
            row.update(source_scan=kind, component_cache_file=str(cache_path.relative_to(ROOT)),
                       component_cache_sha256=digest(cache_path), halo={})
            is_benchmark = (row['log10_tq_yr'], row['mass_msun']) == (4, 1e12)
            for case in CASES:
                w, g = weights[case], gas[case]
                parent = 'vro_aso' if case.startswith('vro') else 'mm_aso'
                one, two = (components[f'{parent}_{term}'] for term in ('one', 'two'))
                long = w['long_hod' if case.startswith('vro') else 'long_external']
                density = inverse_variance_density(components['coefficient'][w['mask']], hubs[case],
                                                   skies[case], w['short'], long)
                precision = quadrature_weights(w['z'])[:, None] * density
                fixed = split_forecast(one, two, np.empty((*one.shape, 0)), precision)
                tied = {'fixed': fixed['tied_amplitude_snr']}
                for scenario in ('binned_one', 'binned_split'):
                    gas_two = np.zeros_like(g['gas_two']) if scenario == 'binned_one' else g['gas_two']
                    nuisance, _ = nuisance_templates(w['z'], g['gas_one'], gas_two,
                                                    scenario.replace('_one', '_total'))
                    tied[scenario] = amplitude_forecast(one + two, nuisance, precision)['snr']
                for scenario in ('fixed', 'binned_split'):
                    expected = original['fisher'][case][scenario]['snr']
                    np.testing.assert_allclose(tied[scenario], expected, rtol=1e-12, atol=1e-14)
                    max_tied_relative = max(max_tied_relative, abs(tied[scenario] / expected - 1))
                assert tied['fixed'] >= tied['binned_one'] - 1e-10
                assert tied['binned_one'] >= tied['binned_split'] - 1e-10
                for term in ('one', 'two'):
                    assert fixed['conditional_snr'][term] >= fixed['joint_snr'][term] - 1e-10
                row['halo'][case] = dict(conditional_snr=fixed['conditional_snr'],
                    joint_snr=fixed['joint_snr'], tied_snr=tied,
                    template_overlap=fixed['template_overlap'],
                    amplitude_correlation=fixed['amplitude_correlation'])
                if is_benchmark:
                    expected = benchmark['cases'][case]['helium']
                    for field in ('conditional_snr', 'joint_snr'):
                        for term in ('one', 'two'):
                            actual, target = fixed[field][term], expected['fixed'][field][term]
                            np.testing.assert_allclose(actual, target, rtol=1e-12, atol=1e-14)
                            max_benchmark_relative = max(max_benchmark_relative, abs(actual / target - 1))
                    for scenario, value in tied.items():
                        target = expected[scenario]['tied_amplitude_snr']
                        np.testing.assert_allclose(value, target, rtol=1e-12, atol=1e-14)
                        max_benchmark_relative = max(max_benchmark_relative, abs(value / target - 1))
                    benchmark_checked = True
            report['results'].append(row)
            report['component_cache_sha256'][row['component_cache_file']] = row['component_cache_sha256']
            report['elapsed_seconds'] = time.monotonic() - started
            save(OUT / 'scan_results.json', report)
            print(f'{index+1}/36 tq=1e{row["log10_tq_yr"]} Me={row["mass_msun"]:.5g}: '
                  f'{time.monotonic()-row_started:.1f}s ({"cache" if cached else "computed"}); '
                  f'elapsed {report["elapsed_seconds"]:.1f}s', flush=True)

    assert benchmark_checked
    verify_hashes(inputs)
    verify_hashes(analyses)
    verify_hashes(report['component_cache_sha256'])
    assert source_provenance() == sources
    report['checks'] = dict(
        component_sum_max_relative_difference=max_sum_relative,
        existing_tied_snr_max_relative_difference=max_tied_relative,
        benchmark_max_relative_difference=max_benchmark_relative,
        all_36_distinct_models_recomputed_or_strict_cache_validated=True,
        component_sum_matches_current_raw_signal=True,
        model_specific_kSZ_coefficient_matches_current_raw_cache=True,
        fixed_and_binned_split_match_existing_model_forecasts=True,
        nested_gas_nuisances_never_increase_snr=True,
        joint_component_snr_never_exceeds_conditional=True,
        optimistic_matches_current_standalone_report=True,
        original_inputs_and_scientific_sources_unchanged=True)
    report['complete'] = True
    save(OUT / 'scan_results.json', report)
    save(OUT / 'scan_validation.json', dict(
        complete=True, report_sha256=digest(OUT / 'scan_results.json'),
        elapsed_seconds=report['elapsed_seconds'], checks=report['checks']))
    print(json.dumps(report['checks'], indent=2), flush=True)


if __name__ == '__main__':
    main()
