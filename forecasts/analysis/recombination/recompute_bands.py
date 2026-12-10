import json
from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d, RegularGridInterpolator

from core import kszfunctions as ksz
from core.gasprofile import cached_gas_spectra
from core.kszfunctions import coadd_bandpowers
from core.my_units import Mpc
from core.preamble import H
from core.surveyclass import VRO, megamapper
from forecasts.aso_goal_forecasts import save, shared_galaxy_kernels
from forecasts.bandpower_utils import combine_bandpowers
from forecasts.figures import aso_goal_figures
from forecasts.model_scan_fisher import read_npz
from forecasts.redshift_covariance import integral
from forecasts.simple_noise_forecast import forecast_instruments
from forecasts.snr_grid import ROOT, digest, resolve_saved_path
from QLFmodel.bubble_pdf_cache import cached_bubble_extraction
from QLFmodel.qlf_functions import QLF_model

WORK = Path('/tmp/he-recombination-rerun')
OUT = WORK / 'updated_forecast'
BASE = ROOT / 'output/forecasts/aso_foregrounds'
OLD_BANDS = json.loads((BASE / 'bands.json').read_text())
OLD_HISTORY = json.loads((ROOT / 'output/forecasts/halo_component_snr/history_scan_results.json').read_text())
weights = read_npz(BASE / 'vro_aso_weights.npz')
grids = [np.array(g) for g in OLD_BANDS['subbin_edges']]
intervals = [(lo, hi) for g in grids for lo, hi in zip(g[:-1], g[1:])]
nodes = np.unique(np.concatenate([np.linspace(hi, lo, 3) for lo, hi in intervals]))[::-1]
centers = np.array([(lo + hi) / 2 for lo, hi in intervals])
indices = [np.array([np.argmin(abs(nodes - z)) for z in np.linspace(hi, lo, 3)]) for lo, hi in intervals]
_, bins, _ = ksz._build_short_mode_grid(0.15 / Mpc, 1.2 / Mpc, 24, 30)
k = np.exp(np.mean(np.log(bins), axis=1))
ksz.ps = ksz.ps  # use the normal production power-spectrum calculation
signals, coeff = {}, {}

with cached_bubble_extraction(), shared_galaxy_kernels():
    for alpha, profile in ((2.3, 'tanh'), (2.3, 'top_hat'), (2.0, 'tanh')):
        table = ROOT / f'QLFmodel/data_files/Nb_tq_4_Me_12.0_C_2_alpha_{alpha:.1f}.csv'
        model = QLF_model(str(table), profile_alpha=alpha, bubble_profile=profile)
        baseline = next(r for r in OLD_HISTORY['results'] if r['alpha'] == alpha and r['C'] == 2 and r['mass_msun'] == 1e12)
        old = read_npz(resolve_saved_path(ROOT / baseline['component_cache_file']))
        np.testing.assert_allclose(ksz.KSZ_coeff(model), old['coefficient'], rtol=1e-11, atol=0)
        coeff[alpha] = interp1d(model.z, ksz.KSZ_coeff(model), bounds_error=True)(nodes)
        np.testing.assert_array_equal(model.z[weights['mask']], weights['z'])
        for parent, survey in (('vro_aso', VRO), ('mm_aso', megamapper)):
            mask = survey.valid_redshift_mask(model.z)
            zz, kk = np.meshgrid(centers, k, indexing='ij')
            values = {}
            for term, method in (('one', model.Pge1h), ('two', model.Pge2h)):
                interpolator = RegularGridInterpolator((model.z[mask], k), method(k, survey)[mask], bounds_error=True)
                values[term] = interpolator(np.column_stack((zz.ravel(), kk.ravel()))).reshape(zz.shape)
                assert np.all(np.isfinite(values[term]))
            signals[parent, alpha, profile] = values
            np.savez_compressed(OUT / f'signal_{parent}_{alpha}_{profile}.npz', **values)
            print('Recomputed band signal:', parent, alpha, profile, flush=True)

cmbs = forecast_instruments()
report = {'complete': False, 'subbin_edges': [g.tolist() for g in grids], 'cases': {},
          'model': 'recomputed bubble tables and spectra with evolving electron density',
          'table_sha256': {str(p.relative_to(ROOT)): digest(p) for p in (
              ROOT/'QLFmodel/data_files/Nb_tq_4_Me_12.0_C_2_alpha_2.0.csv',
              ROOT/'QLFmodel/data_files/Nb_tq_4_Me_12.0_C_2_alpha_2.3.csv')}}
for name, survey in (('vro_aso', VRO), ('mm_aso', megamapper), ('mm_hd', megamapper)):
    tag = 'vro' if name.startswith('vro') else 'mm'
    parent = 'vro_aso' if tag == 'vro' else 'mm_aso'
    covname = tag + '_band_redshift_covariance.npz'
    assert digest(BASE/covname) == OLD_BANDS['covariance_sha256'][covname]
    cov = read_npz(BASE/covname)
    cov.pop('identity', None)
    joint = integral(nodes, bins, cov, cmbs[name], scatter=0.03 if tag == 'vro' else 0.0)
    observed = joint / H(nodes)[:, None]
    errors = {}
    for alpha in (2.0, 2.3):
        info = np.array([-survey.fsky/(3*np.pi**2)*np.trapz(observed[ix]*coeff[alpha][ix, None]**2, nodes[ix], axis=0) for ix in indices])
        assert np.all(np.isfinite(info)) and np.all(info >= 0)
        errors[alpha] = np.divide(1, np.sqrt(info), out=np.full_like(info, np.inf), where=info > 0)
    tanh = signals[parent, 2.3, 'tanh']
    top = signals[parent, 2.3, 'top_hat']
    err = errors[2.3][10:20]
    shape = (10, 3, 8)
    def band(v): return coadd_bandpowers(v.reshape(shape), err.reshape(shape), axis=(0, 2))[0]
    def curve(v): return coadd_bandpowers(v, err, axis=0)[0]
    result = read_npz(ROOT / f'output/forecasts/simple_noise_forecast/bands_{name}.npz')
    gas = cached_gas_spectra(k, centers[10:20][::-1], survey)
    for term in ('one', 'two'):
        result[term] = band(tanh[term][10:20])
        result['fine_' + term] = curve(tanh[term][10:20])
        result['gas_' + term] = band(gas[term][::-1])
        result['fine_gas_' + term] = curve(gas[term][::-1])
    result['fine_top'] = curve(top['one'][10:20] + top['two'][10:20])
    result['delta'] = coadd_bandpowers(tanh['one'][10:20].reshape(shape), err.reshape(shape), axis=(0, 2))[1]
    signal_inputs = {(alpha, profile): {**signals[parent, alpha, profile], 'error': errors[alpha]}
                     for alpha, profile in ((2.3, 'tanh'), (2.3, 'top_hat'), (2.0, 'tanh'))}
    checked, checked_sweep = combine_bandpowers(signal_inputs, gas, grids, result)
    for field in ('one', 'two', 'fine_one', 'fine_two', 'gas_one', 'gas_two',
                  'fine_gas_one', 'fine_gas_two', 'fine_top', 'delta'):
        np.testing.assert_allclose(checked[field], result[field], rtol=1e-12, atol=0)
    np.savez_compressed(OUT / f'bands_{name}.npz', **result)
    report['cases'][name] = {}
    for alpha in (2.0, 2.3):
        signal = signals[parent, alpha, 'tanh']
        power = signal['one'] + signal['two']
        sweep, offset = [], 0
        for grid in grids:
            count = len(grid) - 1
            shape = (count, 3, 8)
            mean, error = coadd_bandpowers(power[offset:offset+count].reshape(shape), errors[alpha][offset:offset+count].reshape(shape), axis=(0, 2))
            sweep.append({'power_mpc3': (mean/Mpc**3).tolist(), 'error_mpc3': (error/Mpc**3).tolist()})
            offset += count
        for actual, expected in zip(sweep, checked_sweep[str(alpha)]):
            for field in ('power_mpc3', 'error_mpc3'):
                np.testing.assert_allclose(actual[field], expected[field], rtol=1e-12, atol=0)
        report['cases'][name][str(alpha)] = sweep
    print('Reweighted bandpowers:', name, flush=True)
report['complete'] = True
save(OUT/'bands.json', report)
aso_goal_figures.OUT = OUT
aso_goal_figures.FIG = OUT/'figures'
aso_goal_figures.FOREGROUNDS = True
aso_goal_figures.pge()
print('Rendered updated bandpower figures.', flush=True)
