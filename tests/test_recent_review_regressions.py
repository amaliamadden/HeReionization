"""Behavioral checks for regressions missed by the previous audit suite."""

import ast
import json
from pathlib import Path

import numpy as np

from QLFmodel.qlf_functions import DEFAULT_SED_ALPHA

ROOT = Path(__file__).resolve().parents[1]


def test_snr_constructor_and_cache_share_the_sed_slope(tmp_path, monkeypatch):
    import pytest
    from analysis import snr_grid
    from QLFmodel import qlf_functions

    notebook = json.loads((ROOT / 'paper figures.ipynb').read_text())
    cell = next((cell for cell in notebook['cells']
                 if cell['cell_type'] == 'code'
                 and 'from analysis.snr_grid import' in ''.join(cell.get('source', []))), None)
    assert cell is not None, 'The paper SNR calculation must use analysis.snr_grid'
    tree = ast.parse(''.join(cell['source']))
    grid_names = {alias.asname or alias.name
                  for node in ast.walk(tree)
                  if isinstance(node, ast.ImportFrom) and node.module == 'analysis.snr_grid'
                  for alias in node.names if alias.name == 'run_grid'}
    assert any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
               and node.func.id in grid_names for node in ast.walk(tree))

    monkeypatch.setattr(snr_grid, 'ROOT', tmp_path)
    monkeypatch.setattr(snr_grid, 'CACHE', tmp_path / 'cache')
    captured = []

    class ConstructorIntercepted(Exception):
        pass

    def capture_constructor(filename, *, profile_alpha):
        captured.append((filename, profile_alpha))
        raise ConstructorIntercepted

    # Exercise forecast's real arguments, stopping before any model calculation.
    monkeypatch.setattr(qlf_functions, 'QLF_model', capture_constructor)
    tasks = [(4, 2, 2.0, 11.0), (4, 2, 2.3, 11.0)]
    table_names = ['Nb_tq_4_Me_11.0_C_2_alpha_2.0.csv',
                   'Nb_tq_4_Me_11.0_C_2_alpha_2.3.csv']
    cache_paths = []
    for task, table_name in zip(tasks, table_names):
        table = snr_grid.data_file(task)
        assert table == tmp_path / 'QLFmodel/data_files' / table_name
        table.parent.mkdir(parents=True, exist_ok=True)
        table.write_text('bubble distribution version one')
        captured.clear()
        with pytest.raises(ConstructorIntercepted):
            snr_grid.forecast(task)
        assert captured == [(str(table), task[2])]

        path = snr_grid.cache_path(task, 'source-v1')
        assert path.parent == tmp_path / 'cache'
        assert snr_grid.cache_path(task, 'source-v1') == path
        assert snr_grid.cache_path(task, 'source-v2') != path
        cache_paths.append(path)

    # Equal table contents must still produce distinct caches for distinct alphas.
    assert cache_paths[0] != cache_paths[1]
    snr_grid.data_file(tasks[0]).write_text('bubble distribution version two')
    assert snr_grid.cache_path(tasks[0], 'source-v1') != cache_paths[0]
    assert snr_grid.cache_path(tasks[1], 'source-v1') == cache_paths[1]


def test_analysis_cache_tracks_model_experiment_and_exact_redshift(tmp_path, monkeypatch):
    import analysis.pge_separation as separation
    monkeypatch.setattr(separation, 'ROOT', tmp_path)
    model_file = tmp_path / 'model.csv'
    model_file.write_text('bubble distribution version one')
    monkeypatch.setattr(separation, 'MODEL_FILE', model_file)
    monkeypatch.setattr(separation, 'MODEL_OPTIONS', dict(profile_alpha=1.7))
    survey, cmb = separation.experiment_cases()['vro_so']
    z = np.array([3., 3.1, 3.2])
    k = np.geomspace(.15, 1.2, 25)
    def signature(redshifts=z, nk=k, nz=3):
        return separation.forecast_signature('vro_so', survey, cmb, redshifts, nk, nz)
    baseline = signature()
    assert signature() == baseline
    assert signature(z + .001) != baseline
    assert signature(nz=9) != baseline
    assert signature(nk=np.geomspace(.15, 1.2, 49)) != baseline
    separation.MODEL_OPTIONS['profile_alpha'] = 2.0
    assert signature() != baseline
    separation.MODEL_OPTIONS['profile_alpha'] = 1.7
    model_file.write_text('bubble distribution version two')
    assert signature() != baseline
    model_file.write_text('bubble distribution version one')
    monkeypatch.setattr(survey, 'fsky', 0.25)
    assert signature() != baseline


def test_manifest_validation_detects_stale_sources(tmp_path, monkeypatch):
    import figures.generate_manifest as provenance
    notebook = tmp_path / 'notebook.ipynb'
    notebook.write_text(json.dumps({'cells': []}))
    source = tmp_path / 'model.py'
    source.write_text('original')
    monkeypatch.setattr(provenance, 'ROOT', tmp_path)
    monkeypatch.setattr(provenance, 'FIGURE_DIR', tmp_path)
    monkeypatch.setattr(provenance, 'NOTEBOOK', notebook)
    manifest = {'sources': {'model.py': provenance._sha256(source)}, 'generated_outputs': {}}
    assert provenance.validate_manifest(manifest) == []
    source.write_text('changed physics')
    assert provenance.validate_manifest(manifest) == ['source changed or missing: model.py']


def test_qlf_secondary_radius_axis_matches_the_current_photon_budget():
    from QLFmodel.qlf_functions import photon_rate
    from core.my_units import L_sun, Mpc, Year, nHe
    notebook = json.loads((ROOT / 'paper figures.ipynb').read_text())
    tree = ast.parse(''.join(notebook['cells'][6]['source']))
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    namespace = dict(np=np, photon_rate=photon_rate, L_sun=L_sun, Mpc=Mpc,
                     Year=Year, nHe=nHe, DEFAULT_SED_ALPHA=DEFAULT_SED_ALPHA)
    exec(compile(ast.Module(body=functions, type_ignores=[]), '<radius axis>', 'exec'), namespace)
    luminosities = np.geomspace(1e8, 1e14, 7)
    radii = namespace['Rq'](luminosities)
    np.testing.assert_allclose(namespace['inv_Rq'](radii), luminosities, rtol=2e-14)
    atoms = 4 * np.pi / 3 * (radii * Mpc)**3 * nHe
    photons = photon_rate(luminosities * L_sun, alpha=2.3) * 1e4 * Year
    np.testing.assert_allclose(atoms, photons, rtol=2e-14)
