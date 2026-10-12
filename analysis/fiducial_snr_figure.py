"""Render the current SNR grid with its exact representative fiducial point.

Run ``MPLBACKEND=Agg python -m analysis.fiducial_snr_figure`` after the
targeted calculations have completed. This only executes plotting cells;
it does not rerun the notebook or recalculate the 70-model grid.
"""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil

import numpy as np

from analysis.snr_grid import (
    ROOT, OUTPUT, digest, notebook_values, source_key, source_provenance,
)


OUT = ROOT / 'output/fiducial_snr'
TARGET_RESULTS = OUT / 'results.json'
FIGURE_NAMES = (
    'SNR.pdf', 'SNR_MM_CMB_HD_vary_tq.pdf', 'SNR_VRO_CMB_SO_vary_tq.pdf',
    'SNR_MM_CMB_HD_allowed_histories_tq6.pdf', 'SNR_VRO_CMB_SO_allowed_histories_tq6.pdf',
)
NOTEBOOK_CELLS = (2, 30, 32, 33)
FIDUCIAL = (6, 2, 2.3)
FIDUCIAL_MASS_MSUN = 3.5e12


def verify_hashes(hashes):
    for relative, expected in hashes.items():
        path = ROOT / relative
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f'Stale SNR source or input: {relative}')


def verify_row(row):
    verify_hashes({row['data_file']: row['data_sha256']})
    for case in ('mm_hd', 'vro_so'):
        bins = np.asarray(row['snr2_bins'][case], dtype=float)
        if not np.all(np.isfinite(bins)) or np.any(bins < 0):
            raise ValueError(f'Invalid SNR bins: {case}')
        np.testing.assert_allclose(np.sqrt(bins.sum()), row['snr'][case],
                                   rtol=1e-12, atol=0)


def load_fiducial_point():
    """Read the calculated point, refusing stale physics or model tables."""
    report = json.loads(TARGET_RESULTS.read_text())
    if not report.get('complete'):
        raise ValueError('The targeted fiducial SNR calculations are incomplete')
    sources = report['source_sha256']
    required = {'core/survey_inputs.py', 'core/surveyclass.py',
                'core/kszfunctions.py', 'QLFmodel/qlf_functions.py'}
    if not required.issubset(sources):
        raise ValueError('Targeted SNR report lacks physics/survey provenance')
    verify_hashes(sources)
    verify_hashes(report['input_sha256'])
    if report['survey_support'] != [2.0, 5.0] or report['nbins'] != 56:
        raise ValueError('Targeted SNR support or integration bins changed')
    for result in report['results']:
        verify_row(result)
    rows = [row for row in report['results']
            if (row['log10_tq_yr'], row['C'], row['alpha']) == FIDUCIAL]
    if len(rows) != 1:
        raise ValueError('Expected exactly one calculated fiducial point')
    row = rows[0]
    if not np.isclose(row['mass_msun'], FIDUCIAL_MASS_MSUN, rtol=1e-12):
        raise ValueError('Targeted SNR point has the wrong host threshold')
    verify_row(row)
    return row


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    grid = json.loads(OUTPUT.read_text())
    if not grid.get('complete') or len(grid['results']) != 70:
        raise ValueError('Expected the complete existing 70-model SNR grid')
    if grid['source_signature'] != source_key(source_provenance()):
        raise ValueError('SNR grid is stale for the current physics/survey inputs')
    verify_hashes(grid['source_sha256'])
    for row in grid['results']:
        verify_row(row)
    point = load_fiducial_point()
    from analysis.allowed_tq6_snr import load_results
    lower_forecast = load_results()
    from analysis.rounded_fiducial_snr import load_results as load_rounded
    lower_central = load_rounded()
    snr_results, masses = notebook_values(grid)
    notebook_path = ROOT / 'paper figures.ipynb'
    notebook = json.loads(notebook_path.read_text())
    before = ROOT / 'figures/archive/output/fiducial_snr/before'
    before.mkdir(parents=True, exist_ok=True)
    for name in FIGURE_NAMES:
        for folder in ('figures', 'paper/figures'):
            path = ROOT / folder / name
            saved = before / folder / name
            if path.exists() and not saved.exists():
                saved.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, saved)
    captured = OUT / 'executed_plot_cells.py'
    captured.write_text('\n\n'.join(
        f'# Notebook cell {index}\n' + ''.join(notebook['cells'][index]['source'])
        for index in NOTEBOOK_CELLS) + '\n')
    source_paths = [Path(__file__), ROOT / 'analysis/snr_grid.py',
                    ROOT / 'analysis/plotstyle.py', ROOT / 'analysis/allowed_tq6_snr.py',
                    ROOT / 'analysis/allowed_tq6_snr_figure.py',
                    ROOT / 'analysis/rounded_fiducial_snr.py',
                    ROOT / 'output/rounded_fiducial_snr/results.json',
                    ROOT / 'output/allowed_tq6_snr/results.json', notebook_path, captured,
                    OUTPUT, TARGET_RESULTS]
    sources = {str(path.relative_to(ROOT)): digest(path) for path in source_paths}
    sources.update(grid['source_sha256'])
    target_report = json.loads(TARGET_RESULTS.read_text())
    sources.update(target_report['source_sha256'])
    sources.update(target_report['input_sha256'])
    sources.update({row['data_file']: row['data_sha256'] for row in grid['results']})
    sources[point['data_file']] = point['data_sha256']
    sources.update({row['data_file']: row['data_sha256'] for row in lower_forecast['results']})
    sources.update({row['data_file']: row['data_sha256'] for row in lower_central['results']})
    sources.update(lower_forecast['input_sha256'])
    sources.update(lower_central['input_sha256'])

    from core.surveyclass import megamapper, VRO, CMB_HD, CMB_SO
    from core.preamble import xgfs
    namespace = dict(np=np, plt=plt, os=os, xgfs=xgfs, output_folder='figures',
                     megamapper=megamapper, VRO=VRO, CMB_HD=CMB_HD,
                     CMB_SO=CMB_SO,
                     snr_results=snr_results, masses_Msolar=masses,
                     SNR_OUTPUT_FILENAMES=set(FIGURE_NAMES))
    for index in NOTEBOOK_CELLS:
        exec(compile(''.join(notebook['cells'][index]['source']),
                     f'paper figures.ipynb:cell{index}', 'exec'), namespace)
    # The curve passes through the calculated point, rather than using the
    # interpolation of the original, more widely spaced mass samples.
    from scipy.interpolate import PchipInterpolator
    checks = {}
    for case in ('mm_hd', 'vro_so'):
        curve_masses, curve_values = namespace['fiducial_snr_values'](case)
        np.testing.assert_allclose(
            PchipInterpolator(np.log10(curve_masses), curve_values)(
                np.log10(point['mass_msun'])), point['snr'][case], rtol=1e-12)
        checks[case] = dict(mass_msun=point['mass_msun'], snr=point['snr'][case],
                            curve_masses_msun=curve_masses.tolist(),
                            curve_snr=curve_values.tolist())
    # Fail before recording success if a dependency changed during rendering.
    verify_hashes(sources)
    outputs = {name: digest(ROOT / 'figures' / name) for name in FIGURE_NAMES}
    for name in FIGURE_NAMES:
        shutil.copy2(ROOT / 'figures' / name, ROOT / 'paper/figures' / name)
        assert digest(ROOT / 'paper/figures' / name) == outputs[name]
    plt.close('all')
    generation = dict(
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        scope='All SNR panels from the current grid; not a full notebook execution',
        sources=sources, executed_notebook_cells=list(NOTEBOOK_CELLS),
        numerical_grid_file=str(OUTPUT.relative_to(ROOT)),
        numerical_grid_sha256=digest(OUTPUT),
        targeted_results_file=str(TARGET_RESULTS.relative_to(ROOT)),
        targeted_results_sha256=digest(TARGET_RESULTS),
        numerical_inputs='Current 70-model grid, reference points, 42 fixed-lifetime history forecasts, and seven rounded-fiducial forecasts',
        interpolation='PCHIP in log10 mass; exact fiducial mass inserted only into the dashed curve',
        fiducial_point_and_curve_checks=checks,
        lower_panel_model=lower_central['model'],
        lower_panel_allowed_histories=lower_forecast['allowed_histories'],
        lower_panel_results=lower_central['results'],
        lower_panel_envelope_results=lower_forecast['results'],
        generated_files={f'figures/{name}': value for name, value in outputs.items()},
        copied_paper_figures={f'paper/figures/{name}': value for name, value in outputs.items()},
    )
    generation_path = OUT / 'figure_generation.json'
    generation_path.write_text(json.dumps(generation, indent=2) + '\n')
    ledger = dict(runs=[dict(
        id='representative_fiducial_snr', drivers=['analysis/fiducial_snr_figure.py'],
        evidence=[str(generation_path.relative_to(ROOT)),
                  str(captured.relative_to(ROOT)), str(TARGET_RESULTS.relative_to(ROOT))],
        sources=sources, outputs=outputs, notebook_cells=list(NOTEBOOK_CELLS),
        execution='standalone plotting driver using validated existing and targeted calculations',
    )])
    (OUT / 'figure_ledger.json').write_text(json.dumps(ledger, indent=2) + '\n')
    print(json.dumps(checks, indent=2))


if __name__ == '__main__':
    main()
