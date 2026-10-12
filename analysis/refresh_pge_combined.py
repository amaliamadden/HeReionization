"""Replot Figure 7 gas-plus-reionization panels from saved broad bandpowers."""
import hashlib
import json
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/figure7_no_reference'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    import numpy as np
    import matplotlib.pyplot as plt
    from figures.generate_manifest import build_partial_manifest, validate_manifest

    os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    previous = json.loads((ROOT / 'figures/generation_manifest.json').read_text())
    notebook = json.loads((ROOT / 'paper figures.ipynb').read_text())
    report = json.loads((ROOT / 'output/main_pge_refresh/results.json').read_text())
    ns = {'__name__': '__figure7_replot__', 'PGE_FIDUCIAL_ALPHA': 2.3,
          'PGE_Z_ALPHA_VALUES': [2.0, 2.3]}
    cells = (0, 2, 20, 25)
    for index in cells:
        exec(compile(''.join(notebook['cells'][index]['source']),
                     f'paper figures.ipynb:cell{index}', 'exec'), ns)
    # Preserve the cache identity of the numerical run; plotting changes
    # do not alter any covariance, signal, or averaging weights.
    ns['_forecast_source_signature'] = report['scientific_sources']
    ns['pge_alpha_data_file'] = lambda alpha: str(
        Path('QLFmodel/data_files') / f'Nb_tq_4_Me_12.0_C_2_alpha_{alpha:.1f}.csv')
    ns['model_headline_tanh'] = None
    original_plot = ns['plot_Pge_errorbar']
    plotted = []

    def combined_only(*args, **kwargs):
        if not args[4].endswith('_combined.pdf'):
            return
        labels = [line.get('label', '') for line in kwargs['lines']]
        assert labels == ['gas + reionization', 'gas only'], labels
        original_plot(*args, **kwargs)
        plotted.append(args[4])

    ns['plot_Pge_errorbar'] = combined_only
    sources = {str(p.relative_to(ROOT)): digest(p) for p in (
        ROOT / 'paper figures.ipynb', Path(__file__),
        ROOT / 'analysis/plotstyle.py', ROOT / 'analysis/bandpower_plotting.py',
        ROOT / 'analysis/gas_completion.py', ROOT / 'output/main_pge_refresh/results.json')}
    outputs = {}
    for case in ns['PGE_CASES']:
        path = ROOT / f"output/main_pge_refresh/bands_{case['key']}.npz"
        sources[str(path.relative_to(ROOT))] = digest(path)
        with np.load(path) as saved:
            result = dict(saved)
        ns['plot_pge_case'](case, result)
        filename = case['combined_filename']
        shutil.copy2(ROOT / 'figures' / filename, ROOT / 'paper/figures' / filename)
        outputs[filename] = digest(ROOT / 'figures' / filename)
        plt.close('all')
    assert sorted(plotted) == sorted(outputs)
    evidence = OUT / 'generation.json'
    evidence.write_text(json.dumps(dict(sources=sources, outputs=outputs,
        notebook_cells=cells, change='Remove the large-scale reference overlay only',
        forecast_cache_stats=ns['_forecast_cache_stats']), indent=2) + '\n')
    ledger = dict(runs=[dict(id='figure7_no_reference',
        drivers=[str(Path(__file__).relative_to(ROOT))],
        evidence=[str(evidence.relative_to(ROOT))], sources=sources, outputs=outputs,
        execution='standalone_driver', notebook_cells=cells)])
    (OUT / 'figure_ledger.json').write_text(json.dumps(ledger, indent=2) + '\n')
    manifest = build_partial_manifest(ledger, previous)
    assert validate_manifest(manifest) == [], validate_manifest(manifest)
    (ROOT / 'figures/generation_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('Updated two Figure 7 panels; preserved other figures and numerical data.')


if __name__ == '__main__':
    main()
