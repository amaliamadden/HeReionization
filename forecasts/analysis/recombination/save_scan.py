import json
import shutil
from pathlib import Path

work = Path('/tmp/he-recombination-rerun')
source = work/'updated_forecast'
base = Path('output/forecasts').resolve()
scan = base/'simple_noise_forecast/reference'
diagnostics = scan/'diagnostics'
scan.mkdir(parents=True, exist_ok=True)
diagnostics.mkdir(exist_ok=True)
shutil.copytree(source/'recomputed_models', scan/'recomputed_models', dirs_exist_ok=True)
for path in source.glob('*_weights.npz'):
    shutil.copy2(path, scan/path.name)
shutil.copy2(work/'fiducial-current.csv', scan/'fiducial-current.csv')
for path in (source/'figures').glob('SNR_*'):
    (scan/'figures').mkdir(exist_ok=True)
    shutil.copy2(path, scan/'figures'/path.name)
shutil.copytree(work/'updated_compact', base/'compact_snr_figures/reference', dirs_exist_ok=True)
shutil.copy2(work/'forecast-comparison.json', diagnostics/'forecast-comparison.json')
shutil.copy2(work/'unit-refactor-comparison.json', diagnostics/'unit-refactor-comparison.json')
report = json.loads((source/'results.json').read_text())
inputs = {}
for path, digest in report['inputs'].items():
    original = Path(path)
    if original == work/'fiducial-current.csv':
        path = str(scan/'fiducial-current.csv')
    elif original.is_relative_to(source):
        path = str(scan/original.relative_to(source))
    assert Path(path).exists(), path
    inputs[path] = digest
report['inputs'] = inputs
(scan/'results.json').write_text(json.dumps(report,indent=2)+'\n')
status = json.loads((diagnostics/'status.json').read_text())
status.update(completed='Bubble tables, model figures, paper bandpower figures, 71-model paper SNR scan and Sorini reproduction notebook', main_scan_models=71,
              additional_notebook_models=len(list((source/'notebook_models').glob('*.json'))))
(diagnostics/'status.json').write_text(json.dumps(status,indent=2)+'\n')
print('Saved paper scan and comparison to',scan)
