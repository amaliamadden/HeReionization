"""Shared forecast report and identity-stamped NumPy cache I/O."""

import json
from pathlib import Path

import numpy as np

from forecasts.snr.snr_grid import resolve_saved_path


def read_json(path):
    """Read a forecast JSON report."""
    return json.loads(Path(path).read_text())


def save_json(path, value, *, allow_nan=True, numpy_values=False):
    """Write a formatted report, optionally accepting NumPy values."""
    def convert(item):
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(type(item).__name__)

    Path(path).write_text(json.dumps(
        value, indent=2, allow_nan=allow_nan,
        default=convert if numpy_values else None,
    ) + '\n')


def read_npz(path, *, exclude=()):
    """Read an NPZ file, including relocated historical forecast inputs."""
    with np.load(resolve_saved_path(path), allow_pickle=False) as saved:
        return {key: saved[key] for key in saved.files if key not in exclude}


def load_cache(path, identity):
    """Return cached arrays only when their serialized identity matches."""
    path = Path(path)
    if not path.exists():
        return None
    stamp = json.dumps(identity, sort_keys=True)
    with np.load(path, allow_pickle=False) as saved:
        if str(saved['identity']) != stamp:
            return None
        return {key: saved[key] for key in saved.files if key != 'identity'}


def save_cache(path, identity, values, *, atomic=False):
    """Save arrays using the established sorted-JSON identity format."""
    path = Path(path)
    stamp = json.dumps(identity, sort_keys=True)
    target = path.with_suffix('.tmp.npz') if atomic else path
    np.savez_compressed(target, identity=stamp, **values)
    if atomic:
        target.replace(path)
