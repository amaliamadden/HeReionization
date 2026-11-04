"""Persistent caches for the paper-figure notebook's expensive forecasts."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

_file_digest_memo = {}


def file_digest(path):
    path = Path(path)
    stat = path.stat()
    key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    if key not in _file_digest_memo:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        _file_digest_memo[key] = digest.hexdigest()
    return _file_digest_memo[key]


def notebook_source_digest(path="test_notebooks/paper figures.ipynb"):
    notebook = json.loads(Path(path).read_text(encoding="utf-8"))
    cells = [
        {"cell_type": cell["cell_type"], "source": cell.get("source", [])}
        for cell in notebook["cells"]
    ]
    return _digest_json(cells, sort_keys=True)


def source_tree_digest():
    files = (
        sorted(Path("core").glob("*.py"))
        + sorted(Path("QLFmodel").glob("*.py"))
    )
    return _digest_json([(str(path), file_digest(path)) for path in files])


def _digest_json(value, **kwargs):
    encoded = json.dumps(value, separators=(",", ":"), **kwargs).encode()
    return hashlib.sha256(encoded).hexdigest()


def json_value(value):
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        return {
            "shape": array.shape,
            "dtype": array.dtype.str,
            "sha256": hashlib.sha256(array.tobytes()).hexdigest(),
        }
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {
            str(key): json_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f"Unsupported cache-key value: {type(value).__name__}")


def object_signature(obj):
    names = (
        "zarray",
        "ngarray",
        "bgarray",
        "mginterplist",
        "fsky",
        "z_min",
        "z_max",
        "DeltaT",
        "theta",
        "ell_min",
        "ell_max",
        "long_mode_halo_model_bias",
    )
    return {
        "class": type(obj).__name__,
        "attributes": {
            name: json_value(getattr(obj, name)) for name in names if hasattr(obj, name)
        },
    }


def case_signature(case):
    return {
        "key": case["key"],
        "survey": object_signature(case["survey"]),
        "cmb": object_signature(case["cmb"]),
    }


def cache_path(directory, source, kind, parameters, data_files=(), schema=1):
    payload = {
        "schema": schema,
        "source": source,
        "parameters": json_value(parameters),
        "data": [(str(Path(path)), file_digest(path)) for path in data_files],
    }
    return Path(directory) / f"{kind}-{_digest_json(payload, sort_keys=True)[:24]}.npz"


def load(path, fields, stats, force=False):
    if not force and path.exists():
        try:
            with np.load(path, allow_pickle=False) as cached:
                if set(cached.files) != set(fields):
                    raise ValueError("cache fields do not match")
                result = tuple(np.array(cached[field], copy=True) for field in fields)
        except (OSError, ValueError, KeyError):
            pass
        else:
            stats["hits"] += 1
            return result
    stats["misses"] += 1
    return None


def save(path, **arrays):
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)
    return path
