"""Read the saved signal-to-noise results used by the paper notebook."""

import json

import numpy as np

from forecasts.snr.snr_grid import ROOT, digest, source_provenance


# The live forecast reports, each recording the sources it was computed with.
REPORTS = {'grid': 'output/forecasts/snr_grid_current.json',
           'allowed_tq6_snr': 'output/forecasts/allowed_tq6_snr/results.json',
           'rounded_fiducial_snr': 'output/forecasts/rounded_fiducial_snr/results.json',
           'fiducial_snr': 'output/forecasts/fiducial_snr/results.json'}
ROW_COUNTS = {'grid': 70, 'allowed_tq6_snr': 42, 'rounded_fiducial_snr': 7,
              'fiducial_snr': 2}


def load_notebook_results(name):
    """Load a complete result only when its physics and bubble tables match."""
    if name not in ROW_COUNTS:
        raise ValueError(f'Unknown notebook result: {name}')

    report = json.loads((ROOT / REPORTS[name]).read_text())
    if report.get('source_sha256') != source_provenance():
        raise ValueError('Notebook results do not match the current physics code')
    if not report['complete'] or len(report['results']) != ROW_COUNTS[name]:
        raise ValueError(f'Incomplete notebook result: {name}')

    for row in report['results']:
        if digest(ROOT / row['data_file']) != row['data_sha256']:
            raise ValueError(f"Bubble table does not match: {row['data_file']}")
        for case in ('mm_hd', 'vro_so'):
            bins = np.asarray(row['snr2_bins'][case])
            if np.any(~np.isfinite(bins)) or np.any(bins < 0):
                raise ValueError(f'Invalid signal-to-noise bins: {case}')
            np.testing.assert_allclose(np.sqrt(bins.sum()), row['snr'][case], rtol=1e-12)
    return report
