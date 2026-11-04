import json

import numpy as np
import pytest

from forecasts.common.io_utils import load_cache, read_json, read_npz, save_cache, save_json


def test_cache_accepts_existing_stamp_and_rejects_changed_identity(tmp_path):
    path = tmp_path / 'covariance.npz'
    identity = {'z': [3.0, 2.0], 'sources': {'model': 'abc'}}
    # This is the format used by the existing forecast caches.
    np.savez_compressed(path, identity=json.dumps(identity, sort_keys=True), values=[1, 2])
    np.testing.assert_array_equal(load_cache(path, identity)['values'], [1, 2])
    assert load_cache(path, {**identity, 'z': [4.0, 2.0]}) is None
    assert load_cache(tmp_path / 'missing.npz', identity) is None
    assert 'identity' in read_npz(path)
    assert 'identity' not in read_npz(path, exclude=('identity',))


def test_cache_atomic_write_and_identity_round_trip(tmp_path):
    path = tmp_path / 'covariance.npz'
    identity = {'bins': [1, 2]}
    save_cache(path, identity, {'values': np.arange(3)}, atomic=True)
    np.testing.assert_array_equal(load_cache(path, identity)['values'], np.arange(3))
    assert not path.with_suffix('.tmp.npz').exists()
    save_cache(path, {'bins': [3]}, {'values': np.arange(2)}, atomic=True)
    assert load_cache(path, identity) is None


def test_reports_convert_numpy_and_reject_nonfinite_when_requested(tmp_path):
    path = tmp_path / 'report.json'
    save_json(path, {'values': np.array([1, 2]), 'count': np.int64(2)},
              allow_nan=False, numpy_values=True)
    assert read_json(path) == {'values': [1, 2], 'count': 2}
    assert path.read_text().endswith('\n')
    with pytest.raises(ValueError):
        save_json(path, {'value': float('nan')}, allow_nan=False)


def test_aso_cache_uses_current_output_directory(tmp_path, monkeypatch):
    from forecasts.survey import aso_goal_forecasts

    monkeypatch.setattr(aso_goal_forecasts, 'OUT', tmp_path)
    calls = []

    def calculate():
        calls.append(1)
        return {'values': np.array([len(calls)])}

    first = aso_goal_forecasts.cached('example', {'version': 1}, calculate)
    again = aso_goal_forecasts.cached('example', {'version': 1}, calculate)
    updated = aso_goal_forecasts.cached('example', {'version': 2}, calculate)
    assert len(calls) == 2
    np.testing.assert_array_equal(first['values'], again['values'])
    np.testing.assert_array_equal(updated['values'], [2])
