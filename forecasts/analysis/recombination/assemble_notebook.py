import json
from pathlib import Path
import numpy as np

from core.preamble import H
from core.surveyclass import VRO, megamapper
from forecasts.analysis.model_scan_fisher import read_npz
from forecasts.snr.snr_grid import ROOT, notebook_values

WORK = Path('/tmp/he-recombination-rerun')
BASE = WORK / 'forecasts'
OUTPUT = WORK / 'updated_forecast'
MODELS = OUTPUT / 'recomputed_models'
SPECIAL = OUTPUT / 'notebook_models'

def key(row):
    return f"{row['log10_tq_yr']}-{row['mass_msun']:.8g}-{row['alpha']}-{row['C']}"

grid = json.loads((BASE / 'snr_grid_current.json').read_text())
weights = {case: read_npz(ROOT / f'output/forecasts/completion_snr/weights-{grid["source_signature"]}-{case}.npz')
           for case in ('vro_so', 'mm_hd')}

def from_main(row):
    identifier = key(row)
    info = json.loads((MODELS / f'{identifier}.json').read_text())
    data = read_npz(MODELS / f'{identifier}.npz')
    result = dict(row, data_sha256=info['table_sha256'], snr={}, snr2_bins={})
    if row['data_file'].startswith('output/'):
        result['data_file'] = 'output/forecasts/simple_noise_forecast/reference/fiducial-current.csv'
    for case, survey, parent in [('vro_so', VRO, 'vro_aso'), ('mm_hd', megamapper, 'mm_aso')]:
        w = weights[case]
        signal = data[parent + '_one'] + data[parent + '_two']
        long = w['long_hod' if case == 'vro_so' else 'long_external']
        integrand = data['coefficient'][w['mask'], None]**2 / H(w['z'])[:, None] * signal**2 * w['short'] * long
        bins = -survey.fsky / (3*np.pi**2) * np.trapz(integrand, w['z'], axis=0)
        assert np.all(np.isfinite(bins)) and np.all(bins >= 0)
        result['snr'][case] = float(np.sqrt(bins.sum()))
        result['snr2_bins'][case] = bins.tolist()
    return result

def from_special(row):
    new = json.loads((SPECIAL / (key(row) + '.json')).read_text())
    relative = Path(new['data_file']).relative_to(WORK/'special_tables')
    table = ROOT / 'output/forecasts' / relative.parts[0] / 'reference_tables' / relative.name
    assert table.exists()
    return dict(row, data_file=str(table.relative_to(ROOT)), **{k: new[k] for k in ('data_sha256', 'snr', 'snr2_bins')})

changes = {}
for name in ('grid', 'allowed_tq6_snr', 'rounded_fiducial_snr', 'fiducial_snr'):
    report = grid if name == 'grid' else json.loads((BASE / name / 'results.json').read_text())
    old = report['results']
    new = []
    changes[name] = {case: [] for case in weights}
    for row in old:
        is_main = not row['data_file'].startswith('output/') or (name == 'fiducial_snr' and row['log10_tq_yr'] == 6)
        result = from_main(row) if is_main else from_special(row)
        for field in ('verification', 'imported_from', 'elapsed_seconds', 'timings'):
            result.pop(field, None)
        new.append(result)
        for case in weights:
            before, after = row['snr'][case], result['snr'][case]
            changes[name][case].append({'model': key(row), 'before': before, 'after': after, 'percent': 100*(after/before-1)})
    report['results'] = new
    # The original source and input signatures refer to the old saved reports.
    # Keep this as an isolated diagnostic, not an adoptable production report.
    report['diagnostic_note'] = 'Recomputed from current bubble tables and saved, validated survey weights; original provenance fields refer to baseline report.'
    (OUTPUT / f'notebook_{name}.json').write_text(json.dumps(report, indent=2)+'\n')
    if name == 'allowed_tq6_snr': allowed = report
    if name == 'rounded_fiducial_snr': rounded = report
    if name == 'fiducial_snr': fiducial = next(x for x in new if x['log10_tq_yr'] == 6)

summary = {}
for name, cases in changes.items():
    summary[name] = {}
    for case, rows in cases.items():
        vals = np.array([r['percent'] for r in rows])
        summary[name][case] = {'median_percent':float(np.median(vals)), 'min_percent':float(vals.min()),
                               'max_percent':float(vals.max()), 'largest_change':max(rows,key=lambda r:abs(r['percent']))}
(WORK/'notebook-comparison.json').write_text(json.dumps(summary,indent=2)+'\n')

import forecasts.snr.allowed_tq6_snr as allowed_module
import forecasts.snr.rounded_fiducial_snr as rounded_module
import forecasts.figures.fiducial_snr_figure as fiducial_module
allowed_module.load_results = lambda: allowed
rounded_module.load_results = lambda: rounded
fiducial_module.load_fiducial_point = lambda: fiducial
notebook = json.loads((ROOT / 'test_notebooks/paper figures.ipynb').read_text())
namespace = {}
for i in (0, 1, 2):
    exec(compile(''.join(notebook['cells'][i]['source']), f'notebook-cell-{i}', 'exec'), namespace)
namespace['output_folder'] = str(WORK/'notebook-new')
namespace['snr_results'], namespace['masses_Msolar'] = notebook_values(grid)
for i in (30, 32, 33):
    exec(compile(''.join(notebook['cells'][i]['source']), f'notebook-cell-{i}', 'exec'), namespace)
print(json.dumps(summary,indent=2),flush=True)
