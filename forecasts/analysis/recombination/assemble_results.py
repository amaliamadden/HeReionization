import json
from pathlib import Path
import numpy as np

from forecasts.figures import compact_snr_figures, snr_scan_plots
from forecasts.snr.snr_grid import ROOT, digest, source_provenance

WORK = Path('/tmp/he-recombination-rerun')
OUT = WORK / 'updated_forecast'
MODELS = OUT / 'recomputed_models'
COMPACT = WORK / 'updated_compact'
CASES = ('vro_aso', 'mm_aso', 'mm_hd')
SCENARIOS = ('foreground', 'no_foreground')


def key(row):
    return f"{row['log10_tq_yr']}-{row['mass_msun']:.8g}-{row['alpha']}-{row['C']}"


reports = {kind: json.loads((WORK / 'forecasts/halo_component_snr' / name).read_text())
           for kind, name in [('lifetime', 'scan_results.json'), ('history', 'history_scan_results.json')]}
original = json.loads((WORK / 'forecasts/simple_noise_forecast/results.json').read_text())
results = {scenario: {'combined': {}, 'components': {}} for scenario in SCENARIOS}
changes = {scenario: {case: [] for case in CASES} for scenario in SCENARIOS}
inputs = {}
for kind, report in reports.items():
    old_rows = {scenario: {key(row): row for row in original['results'][scenario]['combined'][kind]}
                for scenario in SCENARIOS}
    for scenario in SCENARIOS:
        results[scenario]['combined'][kind] = []
        results[scenario]['components'][kind] = []
    for row in report['results']:
        path = MODELS / (key(row) + '.json')
        model = json.loads(path.read_text())
        table = WORK/'fiducial-current.csv' if row['data_file'].startswith('output/') else ROOT/row['data_file']
        assert digest(table) == model['table_sha256'], table
        inputs[str(table)] = model['table_sha256']
        inputs[str(path)] = digest(path)
        for scenario in SCENARIOS:
            for component in ('combined', 'components'):
                results[scenario][component][kind].append({**model['identity'], 'forecasts': model['forecasts'][scenario][component]})
            for case in CASES:
                before = old_rows[scenario][key(row)]['forecasts'][case]['shared_total']
                after = model['forecasts'][scenario]['combined'][case]['shared_total']
                changes[scenario][case].append({'model': key(row), 'before': before, 'after': after, 'percent': 100*(after/before-1)})
for scenario in SCENARIOS:
    for case in CASES:
        history = {key(row): row for row in results[scenario]['combined']['history']}
        for row in results[scenario]['combined']['lifetime']:
            if row['log10_tq_yr'] == 4 and row['alpha'] == 2.3 and row['C'] == 2:
                assert row['forecasts'][case] == history[key(row)]['forecasts'][case]
for scenario in SCENARIOS:
    for case in CASES:
        path = OUT / f'{scenario}_{case}_weights.npz'
        inputs[str(path)] = digest(path)
        path = ROOT / f'output/forecasts/aso_foregrounds/{case}_spectra.npz'
        inputs[str(path)] = digest(path)
report = {'complete': True, 'results': results, 'inputs': inputs,
          'current_model_source_sha256': source_provenance(), 'source_note': 'Model calculations began before the workspace unit and folder refactor; source hashes identify the current workspace, not the earlier execution.',
          'method': 'Recomputed bubble spectra from current tables; independently recalculated survey weights and verified saved gas spectra.',
          'comparison_to_saved_forecasts': changes}
(OUT/'results.json').write_text(json.dumps(report, indent=2) + '\n')
(OUT/'figures').mkdir(exist_ok=True)
snr_scan_plots.OUT = OUT/'figures'
for kind in ('lifetime', 'history'):
    for scenario in SCENARIOS:
        snr_scan_plots.render_combined(results[scenario]['combined'][kind], kind, foregrounds=scenario == 'foreground')
        snr_scan_plots.render_components(results[scenario]['components'][kind], kind, foregrounds=scenario == 'foreground')
COMPACT.mkdir(exist_ok=True)
compact_snr_figures.OUT = COMPACT
for kind in ('lifetime', 'history'):
    compact_snr_figures.render(report, kind)
summary = {}
for scenario in SCENARIOS:
    summary[scenario] = {}
    for case in CASES:
        rows=changes[scenario][case]; values=np.array([r['percent'] for r in rows]); largest=max(rows, key=lambda r:abs(r['percent']))
        summary[scenario][case] = {'median_percent': float(np.median(values)), 'min_percent':float(values.min()),
                                   'max_percent':float(values.max()), 'largest_change':largest}
(WORK/'forecast-comparison.json').write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps(summary,indent=2),flush=True)
