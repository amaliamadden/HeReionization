"""Optional persistent cache of unmodified bubble-PDF extraction results.

This is an analysis-only acceleration. Cache identity includes the entire
bubble table, extractor source and unit/redshift helper sources. The original
extractor still constructs and validates every new PDF at its default grid.
"""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "output/bubble_pdf_cache"
FIELDS = ("Me", "z", "C", "x_HeIII", "V_edges", "V_values", "PV0")


@contextmanager
def cached_bubble_extraction():
    import QLFmodel.bubble_pdf as bubble_pdf
    original = bubble_pdf.extract_bubble_pdf
    sources = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in (ROOT / "QLFmodel/bubble_pdf.py", ROOT / "core/my_units.py",
                         ROOT / "core/cosmology.py", ROOT / "core/redshift_ordering.py")}

    def extract(filename, *args, **kwargs):
        # QLF_model supplies dV/nV=None; only the standard scientific grid is
        # cached here, leaving other callers' explicit grids untouched.
        if args or any(value is not None for key, value in kwargs.items() if key in ("dV", "nV", "nfft")):
            return original(filename, *args, **kwargs)
        identity = dict(data_sha256=hashlib.sha256(Path(filename).read_bytes()).hexdigest(),
                        sources=sources, arguments=kwargs)
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        path = CACHE / f"pdf-{key}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                return tuple(saved[field].item() if saved[field].ndim == 0 else saved[field].copy()
                             for field in FIELDS)
        result = original(filename, *args, **kwargs)
        CACHE.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.stem + f".{os.getpid()}.tmp.npz")
        np.savez_compressed(temporary, **dict(zip(FIELDS, result)), provenance=json.dumps(identity))
        os.replace(temporary, path)
        return result

    bubble_pdf.extract_bubble_pdf = extract
    try:
        yield
    finally:
        bubble_pdf.extract_bubble_pdf = original
