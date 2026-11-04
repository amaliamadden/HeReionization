"""Add VRO/SO to the saved paper amplitude scans.

Run before ``python -m forecasts.figures.compact_snr_figures``.  Reuse the
paper's historical bubble and gas templates and recompute only the VRO/SO
noise weights and amplitude fits.  The SO foreground comparison assumes the
same radio flux cuts as ASO; they are not independently calibrated for SO.
"""
import copy
import json
from pathlib import Path

import numpy as np

from forecasts.analysis.fisher_gas_forecast import amplitude_forecast, quadrature_weights
from forecasts.analysis.halo_component_snr import split_forecast
from forecasts.analysis.model_scan_fisher import inverse_variance_density, read_npz
from forecasts.common.io_utils import save_json
from forecasts.paper.simple_noise_forecast import forecast_instruments
from forecasts.snr.snr_grid import ROOT, digest, resolve_saved_path
from forecasts.survey.redshift_covariance import integral

BASE = ROOT / 'output/forecasts/aso_foregrounds'
SOURCE = ROOT / 'output/forecasts/simple_noise_forecast/results.json'
OUT = ROOT / 'output/forecasts/so_compact_forecast'


def key(row):
    return tuple(row[field] for field in ('log10_tq_yr', 'mass_msun', 'alpha', 'C'))


def main():
    from core import kszfunctions as ksz
    from core.hotinli_radio import HotinliRadioCMB
    from core.my_units import Mpc
    from core.preamble import H
    from core.surveyclass import CMB_SO, VRO

    report = copy.deepcopy(json.loads(SOURCE.read_text()))
    assert report['complete']
    inputs = {str(SOURCE.relative_to(ROOT)): digest(SOURCE)}
    previous = json.loads((BASE / 'results.json').read_text())
    inputs[str((BASE / 'results.json').relative_to(ROOT))] = digest(BASE / 'results.json')
    for name in ('vro_aso_spectra.npz', 'vro_aso_weights.npz'):
        assert digest(BASE / name) == previous['files'][name]
    covariance_path = BASE / 'vro_full_redshift_covariance.npz'
    assert digest(covariance_path) == previous['covariance_sha256'][covariance_path.name]
    spectra = read_npz(BASE / 'vro_aso_spectra.npz')
    cov = read_npz(covariance_path)
    cov.pop('identity', None)
    weight_path = ROOT / 'output/forecasts/simple_noise_forecast/foreground_vro_aso_weights.npz'
    weights = read_npz(weight_path)
    for path in (BASE / 'vro_aso_spectra.npz', covariance_path, weight_path):
        inputs[str(path.relative_to(ROOT))] = digest(path)
    _, bins, _ = ksz._build_short_mode_grid(.01 / Mpc, 3 / Mpc, 56, 30)
    long = weights['long_hod']
    instruments = {
        # Adopt the ASO mask as an explicit comparison assumption for SO.
        'foreground': HotinliRadioCMB(CMB_SO, [39, 93, 145, 225, 280], 'aso'),
        'no_foreground': CMB_SO,
        'aso_check': forecast_instruments()['vro_aso'],
    }
    short = {}
    for name, instrument in instruments.items():
        print('Calculating VRO weights:', name, flush=True)
        joint = integral(spectra['z'], bins, cov, instrument, scatter=.03)
        assert np.all(joint[long == 0] == 0)
        short[name] = np.divide(joint, long, out=np.zeros_like(joint), where=long > 0)
    np.testing.assert_allclose(short.pop('aso_check'), weights['short'], rtol=1e-10, atol=0)
    OUT.mkdir(parents=True, exist_ok=True)
    for scenario in short:
        np.savez_compressed(OUT / f'{scenario}_vro_so_weights.npz',
                            **{**weights, 'short': short[scenario]})
    for path in (Path(__file__), ROOT / 'core/surveyclass.py', ROOT / 'core/my_units.py',
                 ROOT / 'core/cmb_foregrounds.py', ROOT / 'core/hotinli_radio.py',
                 ROOT / 'core/cmb/hotinli_radio/auto_fit_vals.dat',
                 ROOT / 'core/cmb/hotinli_radio/Para_6degPol_XPS_Scut.dat',
                 ROOT / 'forecasts/survey/redshift_covariance.py',
                 ROOT / 'forecasts/survey/photoz_forecast.py',
                 ROOT / 'forecasts/analysis/fisher_gas_forecast.py',
                 ROOT / 'forecasts/analysis/halo_component_snr.py',
                 ROOT / 'forecasts/analysis/model_scan_fisher.py'):
        inputs[str(path.relative_to(ROOT))] = digest(path)
    background = spectra['gas_one'] + spectra['gas_two']
    max_reduction = 0.
    for kind, filename in (('lifetime', 'scan_results.json'),
                           ('history', 'history_scan_results.json')):
        path = ROOT / 'output/forecasts/halo_component_snr' / filename
        scan = json.loads(path.read_text())
        assert scan['complete']
        inputs[str(path.relative_to(ROOT))] = digest(path)
        for row in scan['results']:
            cache = resolve_saved_path(ROOT / row['component_cache_file'])
            assert digest(cache) == row['component_cache_sha256']
            inputs[str(cache.relative_to(ROOT))] = digest(cache)
            data = read_npz(cache)
            np.testing.assert_array_equal(data['z'], weights['z'])
            np.testing.assert_array_equal(data['k_mpc'], spectra['k_mpc'])
            one, two = data['vro_aso_one'], data['vro_aso_two']
            # Check the historical VRO/ASO forecast, including the amplitude fit.
            density = inverse_variance_density(data['coefficient'][weights['mask']],
                H(weights['z']), VRO.fsky, weights['short'], long)
            precision = quadrature_weights(weights['z'])[:, None] * density
            check = amplitude_forecast(one + two, background[..., None], precision)['snr']
            reference = next(r for r in report['results']['foreground']['combined'][kind]
                             if key(r) == key(row))['forecasts']['vro_aso']['shared_total']
            np.testing.assert_allclose(check, reference, rtol=1e-10, atol=1e-12)
            for scenario in short:
                density = inverse_variance_density(data['coefficient'][weights['mask']],
                    H(weights['z']), VRO.fsky, short[scenario], long)
                precision = quadrature_weights(weights['z'])[:, None] * density
                empty = np.empty((*one.shape, 0))
                fixed = amplitude_forecast(one + two, empty, precision)['snr']
                shared = amplitude_forecast(one + two, background[..., None], precision)['snr']
                baseline = split_forecast(one, two, empty, precision)
                free = split_forecast(one, two, background[..., None], precision)
                results = report['results'][scenario]
                combined = next(r for r in results['combined'][kind] if key(r) == key(row))
                components = next(r for r in results['components'][kind] if key(r) == key(row))
                combined['forecasts']['vro_so'] = {'fixed': fixed, 'shared_total': shared}
                components['forecasts']['vro_so'] = {
                    'conditional': baseline['conditional_snr'],
                    'joint_fixed': baseline['joint_snr'], 'joint_free': free['joint_snr']}
                assert shared <= fixed * (1 + 1e-9)
                if scenario == 'foreground' and fixed:
                    max_reduction = max(max_reduction, 1 - shared / fixed)
        print('Added VRO/SO:', kind, len(scan['results']), 'models', flush=True)
    for kind in ('lifetime', 'history'):
        for row in report['results']['foreground']['combined'][kind]:
            other = next(r for r in report['results']['no_foreground']['combined'][kind]
                         if key(r) == key(row))
            assert row['forecasts']['vro_so']['shared_total'] <= other['forecasts']['vro_so']['shared_total'] * (1 + 1e-9)
    report['inputs'] = inputs
    report['so_setup'] = ('Five-channel SO noise from core.surveyclass; same VRO photo-z and RSD '
                          'response as the existing plots. Foreground scenario assumes ASO radio '
                          'flux cuts of 10, 7 and 10 mJy at 39, 93 and 145 GHz.')
    report['so_max_foreground_background_reduction'] = max_reduction
    save_json(OUT / 'results.json', report)
    print('Maximum SO foreground background-marginalization reduction:', max_reduction, flush=True)


if __name__ == '__main__':
    main()
