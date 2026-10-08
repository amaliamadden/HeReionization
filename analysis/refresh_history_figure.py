"""Regenerate Figure 3 and its notebook output; record numerical checks.

Run from the repository root: MPLBACKEND=Agg python -m analysis.refresh_history_figure
"""
import base64
import contextlib
import hashlib
import io
import json
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
import nbformat
import numpy as np

from analysis.history_region import ALPHA_RANGE, CLUMPING_RANGE, COMPLETION_RANGE

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/figure3_no_plateau'


def main():
    from core.preamble import xgfs
    from core.redshift_ordering import redshift_axis_signature
    from QLFmodel.qlf_functions import x_HeIII_solutions, get_x_HeIII_history

    OUT.mkdir(parents=True, exist_ok=True)
    notebook_path = ROOT/'paper figures.ipynb'
    notebook = nbformat.read(notebook_path, as_version=4)
    ns = dict(np=np, xgfs=xgfs, output_folder=str(ROOT/'figures'),
              redshift_axis_signature=redshift_axis_signature,
              x_HeIII_solutions=x_HeIII_solutions)
    outputs = []

    def show():
        fig = plt.gcf()
        assert len(fig.axes) == 2
        for ax in fig.axes:
            assert len(ax.lines) == 1 and len(ax.collections) == 1
            fractions = ax.lines[0].get_ydata()
            assert fractions[-1] == 1 and np.all(fractions[:-1] < 1)
        np.testing.assert_array_equal(fig.axes[0].lines[0].get_ydata(),
                                      fig.axes[1].lines[0].get_ydata())
        buffer = io.BytesIO()
        fig.savefig(buffer, format='png', dpi=130)
        outputs.append(nbformat.v4.new_output('display_data',
                       data={'image/png': base64.b64encode(buffer.getvalue()).decode()}))
        plt.close(fig)

    old_show, plt.show = plt.show, show
    snapshot = OUT/'executed_cells.py'
    snapshot.write_text('\n\n'.join(f'# Cell {i}\n'+notebook.cells[i].source for i in (8, 9)))
    try:
        for count, i in enumerate((8, 9), 1):
            outputs.clear()
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                exec(compile(notebook.cells[i].source, f'notebook cell {i}', 'exec'), ns)
            notebook.cells[i].outputs = list(outputs)
            if stream.getvalue():
                notebook.cells[i].outputs.insert(0, nbformat.v4.new_output(
                    'stream', name='stdout', text=stream.getvalue()))
            notebook.cells[i].execution_count = count
    finally:
        plt.show = old_show
    result = ns['history_region']
    for field in ('alpha_curves', 'c_curves'):
        curves = result[field]
        assert curves.shape == (5, 801) and np.all(np.isfinite(curves))
        assert np.all((curves >= 0) & (curves <= 1))
        assert np.all(np.diff(curves, axis=1) >= -1e-8)
        assert np.all(np.diff(curves, axis=0) <= 1e-8)
    # The shared fiducial must be identical in both panels.
    np.testing.assert_array_equal(result['alpha_curves'][-1], result['c_curves'][1])
    np.savez_compressed(OUT/'curves.npz', **result)
    nbformat.write(notebook, notebook_path)
    shutil.copy2(ROOT/'figures/xe_hist.pdf', ROOT/'paper/figures/xe_hist.pdf')
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    sources = [Path(__file__), ROOT/'analysis/history_region.py', ROOT/'analysis/plotstyle.py',
               snapshot, *sorted((ROOT/'core').glob('*.py')),
               *sorted((ROOT/'QLFmodel').glob('*.py'))]
    report = dict(complete=True, alpha_range=ALPHA_RANGE, C_range=CLUMPING_RANGE,
                  completion_range=COMPLETION_RANGE,
                  panels=dict(left=dict(alphas=result['alphas'].tolist(), fixed_C=result['fixed_C']),
                              right=dict(C=result['clumping'].tolist(), fixed_alpha=result['fixed_alpha'])),
                  checks=['finite physical fractions', 'monotonic histories and parameter dependence',
                          'identical fiducial history in both panels',
                          'one shaded envelope and one fiducial line per panel',
                          'fiducial lines end at completion without a saturated plateau'],
                  history_interpolation='Existing get_x_HeIII_history: linear in C and z; numerical ODE at each alpha',
                  sources={str(p.relative_to(ROOT)): digest(p) for p in sources},
                  outputs={'xe_hist.pdf': digest(ROOT/'figures/xe_hist.pdf')},
                  notebook_cells=[8, 9], notebook_sha256=digest(notebook_path))
    (OUT/'validation.json').write_text(json.dumps(report, indent=2)+'\n')
    print('Figure 3 complete; two shaded panels with one fiducial line each; checks passed', flush=True)


if __name__ == '__main__':
    main()
