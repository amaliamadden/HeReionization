import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from core.camb_wrapper import Power_Spectra
from core.kszfunctions import KSZ_coeff
from core.preamble import H
from core.surveyclass import VRO, megamapper
from forecasts.aso_goal_forecasts import shared_galaxy_kernels
from forecasts.fisher_gas_forecast import amplitude_forecast, quadrature_weights
from forecasts.halo_component_snr import split_forecast
from forecasts.model_scan_fisher import inverse_variance_density, read_npz
from forecasts.snr_grid import ROOT, LinearPowerCache, resolve_saved_path
from QLFmodel.bubble_pdf_cache import cached_bubble_extraction
from QLFmodel import bubble_pdf, bubble_pdf_cache
from QLFmodel.qlf_functions import QLF_model

WORK = Path('/tmp/he-recombination-rerun')
OUTPUT = WORK / 'updated_forecast'
RESULTS = OUTPUT / 'recomputed_models'
RESULTS.mkdir(parents=True, exist_ok=True)
TEMP_TABLES = next((ROOT / 'QLFmodel/data_files').glob('regenerate-*'), None)
BASELINE = ROOT / 'output/forecasts'
CASES = ('mm_hd', 'vro_aso', 'mm_aso')
SCENARIOS = ('foreground', 'no_foreground')


def key(row):
    return f"{row['log10_tq_yr']}-{row['mass_msun']:.8g}-{row['alpha']}-{row['C']}"


def table_for(row):
    if row['data_file'].startswith('output/'):
        return WORK / 'fiducial-current.csv'
    path = ROOT / row['data_file']
    pending = TEMP_TABLES / path.name if TEMP_TABLES is not None else path
    return pending if pending.is_file() else path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


reports = [json.loads((BASELINE / 'halo_component_snr' / name).read_text())
           for name in ('history_scan_results.json', 'scan_results.json')]
rows = {key(row): row for report in reports for row in report['results']}
weights = {(scenario, case): read_npz(OUTPUT / f'{scenario}_{case}_weights.npz')
           for scenario in SCENARIOS for case in CASES}
gas = {case: read_npz(BASELINE / f'aso_foregrounds/{case}_spectra.npz') for case in CASES}
reference = weights['foreground', 'vro_aso']
linear = LinearPowerCache(Power_Spectra())

partition = int(os.environ.get('FORECAST_PARTITION', '0'))
partitions = int(os.environ.get('FORECAST_PARTITIONS', '1'))
tasks = list(rows.values())[partition::partitions]
with cached_bubble_extraction(), shared_galaxy_kernels():
    for index, row in enumerate(tasks, 1):
        identifier = key(row)
        dest = RESULTS / (identifier + '.json')
        table = table_for(row)
        if not table.exists():
            print('Waiting for table:', table, flush=True)
            break
        table_hash = digest(table)
        if dest.exists():
            previous = json.loads(dest.read_text())
            if previous['table_sha256'] == table_hash:
                continue
        start = time.monotonic()
        old = read_npz(resolve_saved_path(ROOT / row['component_cache_file']))
        if identifier == '4-1e+12-2.3-2' and table_hash == digest(Path('/tmp/he-current-bubble-sample.csv')):
            data = read_npz(WORK / 'sample-components.npz')
        else:
            extended = identifier == '4-1e+10-2.0-5'
            bubble_pdf.GRID_MAX_NV = 2**24 if extended else 2**23
            bubble_pdf_cache.CACHE = WORK / 'extended_grid_cache' if extended else ROOT / 'output/cache/bubble_pdf'
            if extended:
                print('Using a larger validated grid for', identifier, flush=True)
            model = QLF_model(str(table), profile_alpha=row['alpha'])
            model.ps = linear
            np.testing.assert_array_equal(model.z[reference['mask']], reference['z'])
            data = {'coefficient': KSZ_coeff(model)}
            for parent, survey in (('vro_aso', VRO), ('mm_aso', megamapper)):
                for term, method in (('one', model.Pge1h), ('two', model.Pge2h)):
                    data[f'{parent}_{term}'] = method(reference['kmean'], survey)[reference['mask']]
        np.testing.assert_allclose(data['coefficient'], old['coefficient'], rtol=1e-11, atol=0)
        identity = {field: row[field] for field in ('log10_tq_yr', 'mass_msun', 'alpha', 'C')}
        result = {'identity': identity, 'table_sha256': table_hash, 'forecasts': {}}
        for scenario in SCENARIOS:
            result['forecasts'][scenario] = {'combined': {}, 'components': {}}
            for case in CASES:
                w, g = weights[scenario, case], gas[case]
                survey = VRO if case.startswith('vro') else megamapper
                parent = 'vro_aso' if case.startswith('vro') else 'mm_aso'
                one, two = data[parent + '_one'], data[parent + '_two']
                assert np.all(np.isfinite(one)) and np.all(np.isfinite(two))
                long = w['long_hod' if case.startswith('vro') else 'long_external']
                density = inverse_variance_density(data['coefficient'][w['mask']], H(w['z']), survey.fsky, w['short'], long)
                precision = quadrature_weights(w['z'])[:, None] * density
                empty = np.empty((*one.shape, 0))
                bg = (g['gas_one'] + g['gas_two'])[..., None]
                fixed = amplitude_forecast(one + two, empty, precision)
                shared = amplitude_forecast(one + two, bg, precision)
                components = split_forecast(one, two, empty, precision)
                components_free = split_forecast(one, two, bg, precision)
                result['forecasts'][scenario]['combined'][case] = {'fixed': fixed['snr'], 'shared_total': shared['snr']}
                result['forecasts'][scenario]['components'][case] = {
                    'conditional': components['conditional_snr'], 'joint_fixed': components['joint_snr'], 'joint_free': components_free['joint_snr']}
        np.savez_compressed(RESULTS / (identifier + '.npz'), **data)
        dest.write_text(json.dumps(result, indent=2) + '\n')
        print(f'part {partition}: {index}/{len(tasks)} {identifier}: {time.monotonic()-start:.1f} seconds', flush=True)
