"""Add model-by-model gas marginalization to the foreground/RSD scans.

Run with ``OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -m
forecasts.model_scan_fisher``. Existing scans and their raw spectra are read
only. The new ``scan_fisher_*.json`` files retain the original known-gas SNRs
and add independent Fisher calculations for each quasar model and survey.

The covariance is fixed while differentiating the template amplitudes, as in
the headline Fisher analysis. Between quasar models its kSZ coefficient is
updated using that model's ionization history. The Sorini gas shapes depend
on survey, redshift and k, but not on the quasar parameters.
"""
import copy
import json
from pathlib import Path

import numpy as np

from forecasts.fisher_gas_forecast import (
    LABELS, SCENARIOS, Z_EDGES, amplitude_forecast, digest,
    nuisance_templates, quadrature_weights,
)
from forecasts.snr_grid import ROOT, resolve_saved_path, source_provenance


OUT = ROOT / 'output/forecasts/aso_foregrounds'
RAW = ROOT / 'output/forecasts/aso_goal_photoz'
KINDS = ('grid', 'fiducial', 'allowed', 'rounded')
CASES = ('vro_aso', 'mm_aso', 'mm_hd', 'vro_so')
SUMMARY_FIELDS = (
    'snr', 'sigma_A_He', 'information', 'fixed_information',
    'retained_information', 'nuisance_count', 'nuisance_rank',
    'scaled_fisher_condition',
)


def read_npz(path):
    with np.load(resolve_saved_path(path), allow_pickle=False) as saved:
        return dict(saved)


def inverse_variance_density(coefficient, hubble, fsky, short, long):
    """Return unintegrated precision with this model's kSZ coefficient.

    ``short * long`` is the saved joint photo-z/RSD mode integral; the
    effective short array already contains its angular coupling to long modes.
    """
    coefficient, hubble, short, long = [np.asarray(a, dtype=float) for a in
                                       (coefficient, hubble, short, long)]
    if (coefficient.ndim != 1 or hubble.shape != coefficient.shape
            or short.ndim != 2 or long.shape != short.shape
            or short.shape[0] != len(coefficient)
            or not all(np.all(np.isfinite(a)) for a in
                       (coefficient, hubble, short, long))
            or np.any(hubble <= 0) or np.any(short < 0) or np.any(long < 0)
            or not np.isfinite(fsky) or not 0 < fsky <= 1):
        raise ValueError('finite matching covariance arrays and positive H/fsky required')
    return fsky / (3 * np.pi**2) * coefficient[:, None]**2 / hubble[:, None] * short * long


def forecast_model(z, signal, gas_one, gas_two, weight):
    """Fit an independent helium amplitude using the uncoadded z/k cells."""
    precision = quadrature_weights(z)[:, None] * weight
    forecasts = {}
    for scenario in SCENARIOS:
        nuisance, names = nuisance_templates(z, gas_one, gas_two, scenario)
        result = amplitude_forecast(signal, nuisance, precision)
        forecasts[scenario] = {
            'label': LABELS[scenario], 'parameters': ['A_He', *names],
            **{field: result[field] for field in SUMMARY_FIELDS},
        }
    for fewer, more in (
        ('fixed', 'shared_total'), ('shared_total', 'shared_split'),
        ('shared_total', 'binned_total'), ('shared_split', 'binned_split'),
        ('binned_total', 'binned_split'),
    ):
        assert forecasts[fewer]['snr'] >= forecasts[more]['snr'] - 1e-10
    return forecasts, np.sum(precision * signal**2, axis=0)


def verify_hashes(hashes, directory=ROOT):
    for name, expected in hashes.items():
        if digest(directory / name) != expected:
            raise ValueError(f'Input provenance changed: {directory / name}')


def main():
    from core.my_units import Mpc
    from core.preamble import H
    from core.surveyclass import VRO, megamapper

    sources = source_provenance()
    headline_path = OUT / 'results.json'
    headline = json.loads(headline_path.read_text())
    assert headline['complete'] and headline['sources'] == sources
    assert headline['rsd']['enabled']
    verify_hashes(headline['analysis_sha256'])
    verify_hashes(headline['files'], OUT)
    input_hashes = {str(headline_path.relative_to(ROOT)): digest(headline_path)}
    weights, gas, hubs, skies = {}, {}, {}, {}
    for case in CASES:
        weight_path, gas_path = (OUT / f'{case}_{suffix}.npz'
                                for suffix in ('weights', 'spectra'))
        weights[case], gas[case] = read_npz(weight_path), read_npz(gas_path)
        w, g = weights[case], gas[case]
        np.testing.assert_array_equal(w['z'], g['z'])
        np.testing.assert_allclose(w['kmean'] * Mpc, g['k_mpc'], rtol=1e-14)
        np.testing.assert_allclose(g['gas_one'] + g['gas_two'], g['gas'], rtol=1e-13)
        hubs[case] = H(w['z'])
        skies[case] = (VRO if case.startswith('vro') else megamapper).fsky
        for path in (weight_path, gas_path):
            input_hashes[str(path.relative_to(ROOT))] = digest(path)

    # Each survey's ordinary gas and Fourier grids are identical across its
    # CMB choices. This also checks the compatibility of shared raw signals.
    reference = weights['vro_aso']
    for case in CASES:
        for field in ('z', 'mask', 'kmean'):
            np.testing.assert_array_equal(weights[case][field], reference[field])
        parent = 'vro_aso' if case.startswith('vro') else 'mm_aso'
        for field in ('gas_one', 'gas_two'):
            np.testing.assert_array_equal(gas[case][field], gas[parent][field])

    analyses = {
        str(path.relative_to(ROOT)): digest(path) for path in (
            Path(__file__), ROOT / 'forecasts/fisher_gas_forecast.py',
            ROOT / 'core/gasprofile.py', ROOT / 'forecasts/foreground_forecasts.py',
        )
    }
    setup = {
        'signal_parameter': 'A_He, fiducial value 1 for each separate quasar model',
        'gas_model': 'Sorini halo gas: Pge1h + Pge2h',
        'scenarios': {key: LABELS[key] for key in SCENARIOS},
        'comparison_scenario': 'binned_split',
        'z_nuisance_edges': Z_EDGES.tolist(),
        'gas_templates': 'Survey-dependent Sorini 1h/2h shapes are fixed; amplitudes are unconstrained. The binned_split fit has two independent amplitudes in each of six redshift bins.',
        'covariance': 'Same foreground ILC, photo-z and linear long-mode RSD mode integral as the current scan. The kSZ coefficient is recomputed per model in the validated raw cache and retained here; covariance is held fixed during each amplitude Fisher fit.',
        'quadrature': 'Original positive trapezoidal weights on decreasing redshift nodes; no redshift or k coaddition.',
        'priors': 'No gas priors or amplitude positivity bounds.',
        'interpretation': 'Local helium-template amplitude forecasts at each quasar model, not a joint fit of the quasar parameters.',
        'number_of_redshift_nodes': len(reference['z']),
        'sampled_redshift_range': [float(reference['z'][-1]), float(reference['z'][0])],
    }
    calculated = {}
    verified_headline = False
    for kind in KINDS:
        input_path = OUT / f'scan_{kind}.json'
        report = json.loads(input_path.read_text())
        assert report['complete'] and report['source_sha256'] == sources
        assert report['forecast_report_sha256'] == digest(headline_path)
        assert report['driver_sha256'] == digest(ROOT / 'forecasts/foreground_forecasts.py')
        for case in CASES:
            assert report['forecast_weights_sha256'][case] == digest(OUT / f'{case}_weights.npz')
        result = copy.deepcopy(report)
        result['complete'] = False
        result['fisher_setup'] = setup
        result['fisher_analysis_sha256'] = analyses
        result['fisher_input_sha256'] = {
            **input_hashes, str(input_path.relative_to(ROOT)): digest(input_path),
        }
        max_fixed_relative = 0.
        for row in result['results']:
            data_path = ROOT / row['data_file']
            assert digest(data_path) == row['data_sha256']
            cache_path = RAW / f"model-spectra-{row['data_sha256'][:24]}-{row['alpha']}.npz"
            cache_key = str(cache_path)
            if cache_key not in calculated:
                raw = read_npz(cache_path)
                identity = json.loads(str(raw['identity']))
                assert identity['sources'] == sources
                assert identity['data'] == row['data_sha256']
                assert identity['alpha'] == row['alpha']
                np.testing.assert_array_equal(identity['k'], reference['kmean'])
                model_z = np.unique(np.loadtxt(data_path, delimiter=',', skiprows=1, usecols=2))[::-1]
                np.testing.assert_array_equal(model_z[reference['mask']], reference['z'])
                assert raw['coefficient'].shape == model_z.shape
                forecasts, fixed_bins = {}, {}
                for case in CASES:
                    w, g = weights[case], gas[case]
                    parent = 'vro_aso' if case.startswith('vro') else 'mm_aso'
                    signal = raw[parent]
                    assert signal.shape == g['gas'].shape
                    long = w['long_hod' if case.startswith('vro') else 'long_external']
                    density = inverse_variance_density(raw['coefficient'][w['mask']], hubs[case],
                                                       skies[case], w['short'], long)
                    forecasts[case], fixed_bins[case] = forecast_model(
                        w['z'], signal, g['gas_one'], g['gas_two'], density)
                    if (row['log10_tq_yr'], row['C'], row['alpha'], row['mass_msun']) == (4, 2, 2.3, 1e12):
                        np.testing.assert_array_equal(signal, g['helium'])
                        np.testing.assert_allclose(density, g['weight'], rtol=1e-12, atol=0)
                        for scenario in SCENARIOS:
                            np.testing.assert_allclose(forecasts[case][scenario]['snr'],
                                headline['cases'][case]['forecasts'][scenario]['snr'], rtol=1e-12, atol=1e-14)
                        verified_headline = True
                calculated[cache_key] = forecasts, fixed_bins, digest(cache_path)
            forecasts, fixed_bins, raw_hash = calculated[cache_key]
            for case in CASES:
                np.testing.assert_allclose(fixed_bins[case], row['snr2_bins'][case], rtol=1e-12, atol=1e-20)
                np.testing.assert_allclose(forecasts[case]['fixed']['snr'], row['snr'][case], rtol=1e-12, atol=1e-14)
                if row['snr'][case] > 0:
                    max_fixed_relative = max(max_fixed_relative,
                        abs(forecasts[case]['fixed']['snr'] / row['snr'][case] - 1))
            row['fisher'] = forecasts
            row['fisher_raw_spectra_file'] = str(cache_path.relative_to(ROOT))
            row['fisher_raw_spectra_sha256'] = raw_hash
        assert verified_headline
        result['fisher_checks'] = {
            'fixed_snr_max_relative_difference': max_fixed_relative,
            'every_fixed_snr_and_k_bin_matches_current_scan': True,
            'optimistic_all_scenarios_match_current_headline': True,
            'nested_nuisance_spaces_never_increase_snr': True,
            'model_specific_coefficient_and_redshift_grid_verified': True,
            'all_full_rank_inversions_match_independent_nuisance_projection': True,
        }
        result['complete'] = True
        path = OUT / f'scan_fisher_{kind}.json'
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        for case in CASES:
            fixed = [row['fisher'][case]['fixed']['snr'] for row in result['results']]
            separated = [row['fisher'][case]['binned_split']['snr'] for row in result['results']]
            retention = [row['fisher'][case]['binned_split']['retained_information'] for row in result['results']]
            print(f'{kind:8s} {case:8s}: fixed {min(fixed):.6g}--{max(fixed):.6g}; '
                  f'marginalized {min(separated):.6g}--{max(separated):.6g}; '
                  f'information retained {min(retention):.4f}--{max(retention):.4f}', flush=True)
    verify_hashes(input_hashes)
    verify_hashes(analyses)
    assert source_provenance() == sources
    print(f'Complete: {len(calculated)} distinct model spectra; all source scans unchanged.', flush=True)


if __name__ == '__main__':
    main()
