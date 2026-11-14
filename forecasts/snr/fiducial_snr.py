"""SNR rows for the t_q = 10^6 and 10^7 yr tables at M_e = 3.5e12 Msun (C=2, alpha=2.3).

Run after ``forecasts.snr.snr_grid``, which builds the shared survey weights:

    OMP_NUM_THREADS=2 MPLBACKEND=Agg python -m forecasts.snr.fiducial_snr

This replaces the deleted ``analysis/fiducial_snr.py``, whose validation inputs
no longer exist. The bubble tables in ``output/forecasts/fiducial_snr/model_tables``
are reused unchanged, and each row is computed exactly as an ``snr_grid`` row.
"""
import os

import numpy as np

from forecasts.snr.snr_grid import (CACHE, NBINS, ROOT, LinearPowerCache, build_weights,
                                    digest, save_json, source_key, source_provenance)

OUT = ROOT / 'output/forecasts/fiducial_snr'
TABLES = {log_tq: OUT / f'model_tables/Nb_tq_{log_tq}_Me_3500000000000Msun_C_2_alpha_2.3.csv'
          for log_tq in (6, 7)}
CASES = ('mm_hd', 'vro_so')


def load_weights(signature):
    weights = {}
    for name in CASES:
        with np.load(CACHE / f'weights-{signature}-{name}.npz', allow_pickle=False) as saved:
            weights[name] = dict(z=saved['z'].copy(), mask=saved['mask'].copy(),
                                 kmean=saved['kmean'].copy(), short={'cmb': saved['short'].copy()},
                                 long={'external_bg': saved['long_external'].copy(),
                                       'hod_beta_g': saved['long_hod'].copy()})
    return weights


def main():
    os.chdir(ROOT)
    import core.kszfunctions as ksz
    from core.camb_wrapper import Power_Spectra
    from core.my_units import MSolar
    from core.survey_inputs import FORECAST_REDSHIFT_RANGE
    from core.surveyclass import VRO, megamapper
    from QLFmodel.bubble_pdf_cache import cached_bubble_extraction
    from QLFmodel.qlf_functions import QLF_model
    from forecasts.snr.survey_bias_comparison import factored_snr

    sources = source_provenance()
    signature = source_key(sources)
    build_weights(signature)
    weights = load_weights(signature)
    ksz.ps = LinearPowerCache(ksz.ps)
    linear = LinearPowerCache(Power_Spectra())
    surveys = {'mm_hd': megamapper, 'vro_so': VRO}
    results = []
    with cached_bubble_extraction():
        for log_tq, path in TABLES.items():
            model = QLF_model(str(path), profile_alpha=2.3)
            model.ps = linear
            row = dict(log10_tq_yr=log_tq, tq_yr=10.0**log_tq, C=2, alpha=2.3,
                       mass_msun=float(model.Me / MSolar),
                       data_file=str(path.relative_to(ROOT)), data_sha256=digest(path),
                       snr={}, snr2_bins={})
            for name in CASES:
                survey = surveys[name]
                convention = ('hod_beta_g' if getattr(survey, 'long_mode_halo_model_bias', False)
                              else 'external_bg')
                values = factored_snr(survey, model, weights[name])['cmb'][convention]
                row['snr'][name] = values['snr']
                row['snr2_bins'][name] = values['snr2_bins']
            print(log_tq, row['snr'], flush=True)
            results.append(row)
    inputs = {str(p.relative_to(ROOT)): digest(p) for p in
              [CACHE / f'weights-{signature}-{name}.npz' for name in CASES] + list(TABLES.values())}
    assert sources == source_provenance()
    save_json(OUT / 'results.json', dict(
        schema=1, complete=True, source_sha256=sources, source_signature=signature,
        input_sha256=inputs, survey_support=list(FORECAST_REDSHIFT_RANGE), nbins=NBINS,
        method='Rows computed as in forecasts.snr.snr_grid, with its cached survey weights.',
        results=results))


if __name__ == '__main__':
    main()
