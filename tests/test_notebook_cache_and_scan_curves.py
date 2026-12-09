import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from core import notebook_cache
from forecasts.figures.scan_curves import interpolate_families, mass_grid, scan_families


def test_notebook_cache_tracks_inputs_and_source_overrides(tmp_path):
    table = tmp_path / 'model.csv'
    table.write_text('first model')
    source = {'notebook': 'first', 'python': 'physics'}
    params = {'grid': np.array([1., 2.]), 'case': np.int64(3)}
    path = notebook_cache.cache_path(tmp_path, source, 'bands', params, [table])
    stats = {'hits': 0, 'misses': 0}
    assert notebook_cache.load(path, ('power',), stats) is None
    notebook_cache.save(path, power=np.array([1., 2.]))
    np.testing.assert_array_equal(notebook_cache.load(path, ('power',), stats)[0], [1., 2.])
    assert notebook_cache.load(path, ('other',), stats) is None
    assert notebook_cache.load(path, ('power',), stats, force=True) is None
    assert stats == {'hits': 1, 'misses': 3}
    assert notebook_cache.cache_path(tmp_path, {**source, 'notebook': 'second'},
                                     'bands', params, [table]) != path
    table.write_text('different model')
    assert notebook_cache.cache_path(tmp_path, source, 'bands', params, [table]) != path


def test_cache_key_and_case_signature_match_existing_format(tmp_path):
    obj = SimpleNamespace(fsky=.5, zarray=np.array([3., 4.]))
    signature = notebook_cache.case_signature({'key': 'survey', 'survey': obj, 'cmb': obj})
    assert signature['survey']['attributes']['fsky'] == .5
    params = {'number': 2}
    source = {'notebook': 'old', 'python': 'old'}
    payload = {'schema': 1, 'source': source, 'parameters': params, 'data': []}
    encoded = json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()
    expected = hashlib.sha256(encoded).hexdigest()[:24]
    assert notebook_cache.cache_path(tmp_path, source, 'bands', params).name == f'bands-{expected}.npz'


@pytest.mark.parametrize("reference_lifetime", [4, 5, 6])
def test_scan_interpolation_keeps_samples_and_reference(reference_lifetime):
    rows = [dict(log10_tq_yr=t, mass_msun=mass, value=t + np.log10(mass))
            for t in range(4, 9) for mass in (1e10, 1e12, 1e13)]
    families, reference = scan_families(rows[::-1], 'lifetime', reference_lifetime=reference_lifetime)
    grid = mass_grid(rows)
    curves = interpolate_families(families, grid, lambda row: row['value'])
    assert reference == reference_lifetime - 4
    np.testing.assert_allclose(curves[reference], reference_lifetime + grid)
    with pytest.raises(ValueError, match='Missing'):
        scan_families(rows[:-3], 'lifetime')
    with pytest.raises(ValueError, match='Unknown'):
        scan_families(rows, 'other')


def test_historical_scan_sources_are_verified(tmp_path, monkeypatch):
    import io
    import tarfile

    from forecasts.paper import scan_forecast
    from forecasts.snr import snr_grid

    archive_path = tmp_path / 'sources.tar.gz'
    content = b'historical forecast source'
    with tarfile.open(archive_path, 'w:gz') as archive:
        member = tarfile.TarInfo('analysis/old_forecast.py')
        member.size = len(content)
        archive.addfile(member, io.BytesIO(content))
    monkeypatch.setattr(scan_forecast, 'HISTORICAL_SOURCES', archive_path)
    monkeypatch.setattr(scan_forecast, 'ROOT', tmp_path)
    monkeypatch.setattr(snr_grid, 'ROOT', tmp_path)
    current = tmp_path / 'analysis' / 'current.py'
    current.parent.mkdir()
    current.write_bytes(b'current source')
    scan_forecast.verify_recorded_sources({
        'analysis/current.py': hashlib.sha256(current.read_bytes()).hexdigest(),
    })
    scan_forecast.verify_recorded_sources({
        'analysis/old_forecast.py': hashlib.sha256(content).hexdigest(),
    })
    moved = tmp_path / 'forecasts/survey/photoz_forecast.py'
    moved.parent.mkdir(parents=True)
    moved.write_bytes(b'relocated source')
    scan_forecast.verify_recorded_sources({
        'forecasts/photoz_forecast.py': hashlib.sha256(moved.read_bytes()).hexdigest(),
    })
    with pytest.raises(ValueError, match='Historical source changed'):
        scan_forecast.verify_recorded_sources({'analysis/old_forecast.py': 'wrong'})
    with pytest.raises(ValueError, match='Historical source missing'):
        scan_forecast.verify_recorded_sources({'analysis/missing.py': 'wrong'})


def test_relocated_forecast_inputs_keep_their_recorded_hashes(tmp_path, monkeypatch):
    from forecasts.snr import snr_grid
    from forecasts.analysis.model_scan_fisher import read_npz, verify_hashes

    monkeypatch.setattr(snr_grid, 'ROOT', tmp_path)
    saved = tmp_path / 'output/forecasts/old_run/spectra.npz'
    saved.parent.mkdir(parents=True)
    np.savez(saved, power=[1., 2.])
    recorded = tmp_path / 'output/old_run/spectra.npz'
    verify_hashes({'output/old_run/spectra.npz': snr_grid.digest(saved)}, tmp_path)
    np.testing.assert_array_equal(read_npz(recorded)['power'], [1., 2.])
    assert snr_grid.resolve_saved_path(tmp_path / 'other/missing') == tmp_path / 'other/missing'



def test_relocated_sources_still_require_the_recorded_hash(tmp_path, monkeypatch):
    from forecasts.snr import snr_grid
    from forecasts.analysis.model_scan_fisher import verify_hashes

    monkeypatch.setattr(snr_grid, 'ROOT', tmp_path)
    source = tmp_path / 'forecasts/survey/photoz_forecast.py'
    source.parent.mkdir(parents=True)
    source.write_text('original source')
    recorded = 'forecasts/photoz_forecast.py'
    expected = snr_grid.digest(source)
    assert snr_grid.resolve_saved_path(tmp_path / recorded) == source
    verify_hashes({recorded: expected}, tmp_path)
    source.write_text('changed source')
    with pytest.raises(ValueError, match='Input provenance changed'):
        verify_hashes({recorded: expected}, tmp_path)

def test_default_notebook_digest_follows_relocated_notebook(tmp_path, monkeypatch):
    notebook = tmp_path / 'test_notebooks' / 'paper figures.ipynb'
    notebook.parent.mkdir()
    cells = [{'cell_type': 'code', 'source': ['x = 1\n'], 'outputs': []}]
    notebook.write_text(json.dumps({'cells': cells}))
    monkeypatch.chdir(tmp_path)
    original = notebook_cache.notebook_source_digest()
    cells[0]['outputs'] = [{'output_type': 'stream', 'text': ['result\n']}]
    notebook.write_text(json.dumps({'cells': cells}))
    assert notebook_cache.notebook_source_digest() == original
    cells[0]['source'] = ['x = 2\n']
    notebook.write_text(json.dumps({'cells': cells}))
    assert notebook_cache.notebook_source_digest() != original
