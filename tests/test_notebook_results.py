import hashlib
import json

import pytest

from forecasts.snr import notebook_results


@pytest.fixture
def saved_result(tmp_path, monkeypatch):
    results = tmp_path / 'results'
    (results / 'scan').mkdir(parents=True)
    table = tmp_path / 'table.csv'
    table.write_text('bubble table')
    digest = hashlib.sha256(table.read_bytes()).hexdigest()
    (results / 'scan/results.json').write_text(json.dumps({'current_model_source_sha256': {'physics': 'abc'}}))
    row = {'data_file': 'table.csv', 'data_sha256': digest,
           'snr': {'mm_hd': 3, 'vro_so': 2},
           'snr2_bins': {'mm_hd': [4, 5], 'vro_so': [1, 3]}}
    (results / 'notebook_grid.json').write_text(json.dumps({'complete': True, 'results': [row]}))
    monkeypatch.setattr(notebook_results, 'ROOT', tmp_path)
    monkeypatch.setattr(notebook_results, 'RESULTS', results)
    monkeypatch.setattr(notebook_results, 'ROW_COUNTS', {'grid': 1})
    monkeypatch.setattr(notebook_results, 'source_provenance', lambda: {'physics': 'abc'})
    return table


def test_loads_results_with_matching_physics_and_table(saved_result):
    assert notebook_results.load_notebook_results('grid')['results'][0]['snr']['mm_hd'] == 3


def test_rejects_changed_table(saved_result):
    saved_result.write_text('different bubble table')
    with pytest.raises(ValueError, match='Bubble table does not match'):
        notebook_results.load_notebook_results('grid')


def test_rejects_changed_physics(saved_result, monkeypatch):
    monkeypatch.setattr(notebook_results, 'source_provenance', lambda: {'physics': 'changed'})
    with pytest.raises(ValueError, match='current physics code'):
        notebook_results.load_notebook_results('grid')
