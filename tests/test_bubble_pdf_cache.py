from pathlib import Path

import numpy as np


def test_bubble_cache_reuses_default_grid_and_restores_extractor(tmp_path, monkeypatch):
    from QLFmodel import bubble_pdf, bubble_pdf_cache

    for name in ('QLFmodel/bubble_pdf.py', 'core/my_units.py',
                 'core/cosmology.py', 'core/redshift_ordering.py'):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    table = tmp_path / 'table.csv'
    table.write_text('bubble data')
    monkeypatch.setattr(bubble_pdf_cache, 'ROOT', tmp_path)
    monkeypatch.setattr(bubble_pdf_cache, 'CACHE', tmp_path / 'cache')
    calls = []

    def extract(filename, *args, **kwargs):
        calls.append((filename, args, kwargs))
        return tuple(np.array([i, i+1.]) for i in range(len(bubble_pdf_cache.FIELDS)))

    monkeypatch.setattr(bubble_pdf, 'extract_bubble_pdf', extract)
    with bubble_pdf_cache.cached_bubble_extraction():
        first = bubble_pdf.extract_bubble_pdf(table)
        first[0][0] = -1
        second = bubble_pdf.extract_bubble_pdf(table)
        assert second[0][0] == 0
        assert len(calls) == 1
        bubble_pdf.extract_bubble_pdf(table, nfft=16)
        assert len(calls) == 2
    assert bubble_pdf.extract_bubble_pdf is extract
