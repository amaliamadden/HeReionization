"""Forecast ordinary gas plus helium reionization with the paper's covariance.

Run: OMP_NUM_THREADS=2 MPLBACKEND=Agg python -m forecasts.snr.total_snr
The optimistic model and full survey/k support match Figure 10. The total
tests a fixed gas-plus-reionization template against zero cross-power; it is
not a helium-only detection or a fit marginalizing over gas parameters.
"""
import json
import os

import numpy as np

from forecasts.snr.snr_grid import ROOT, CACHE, build_weights, digest, source_key, source_provenance, save_json

OUT = ROOT / 'output/forecasts/total_snr'


def component_snr(z, weight, gas, reion):
    """Integrate signed spectra before squaring, on descending redshifts.

    All arrays except z have shape [redshift, k]; weight includes the survey
    area, kSZ coefficient, H(z), and both Fourier-mode integrals.
    """
    z, weight, gas, reion = [np.asarray(a, dtype=float) for a in (z, weight, gas, reion)]
    if (z.ndim != 1 or len(z) < 2 or not np.all(np.isfinite(z))
            or np.any(np.diff(z) >= 0)):
        raise ValueError('redshifts must be finite and strictly decreasing')
    if (weight.ndim != 2 or weight.shape[0] != len(z)
            or gas.shape != weight.shape or reion.shape != weight.shape
            or not all(np.all(np.isfinite(a)) for a in (weight, gas, reion))
            or np.any(weight < 0)):
        raise ValueError('finite matching [redshift,k] spectra and nonnegative weights required')

    def integrate(product):
        return -np.trapz(weight * product, z, axis=0)

    bins = {name: integrate(signal**2) for name, signal in
            [('gas', gas), ('helium', reion), ('total', gas + reion)]}
    cross = integrate(2 * gas * reion)
    np.testing.assert_allclose(bins['total'], bins['gas'] + bins['helium'] + cross,
                               rtol=1e-12, atol=1e-12)
    return dict(snr={name: float(np.sqrt(values.sum())) for name, values in bins.items()},
                snr2_bins={name: values.tolist() for name, values in bins.items()},
                cross_term_snr2_bins=cross.tolist(), cross_term_snr2=float(cross.sum()))


def main():
    os.chdir(ROOT)
    from QLFmodel.qlf_functions import QLF_model
    from core.kszfunctions import KSZ_coeff
    from core.my_units import Mpc, MSolar
    from core.preamble import H
    from core.surveyclass import megamapper, VRO
    from QLFmodel.bubble_pdf_cache import cached_bubble_extraction
    from core.gasprofile import cached_gas_spectra, SORINI_GAS_MODEL

    OUT.mkdir(parents=True, exist_ok=True)
    sources = source_provenance()
    signature = source_key(sources)
    grid_path = ROOT / 'output/forecasts/snr_grid_current.json'
    grid = json.loads(grid_path.read_text())
    assert grid['complete']
    row = next(r for r in grid['results'] if
               (r['log10_tq_yr'], r['C'], r['alpha'], r['mass_msun']) == (4, 2, 2.3, 1e12))
    filename = ROOT / row['data_file']
    assert digest(filename) == row['data_sha256']
    # Rebuild weights when any current scientific source has changed. The
    # saved helium bins below are an independent numerical regression check.
    build_weights(signature)
    inputs = {str(p.relative_to(ROOT)): digest(p) for p in (grid_path, filename)}
    report = dict(complete=False, model={k: row[k] for k in
                  ('log10_tq_yr', 'C', 'alpha', 'mass_msun', 'data_file')},
                  method=__doc__, redshift_support=grid['survey_support'],
                  k_range_mpc=[.01, 3.], nbins=56,
                  gas_model=SORINI_GAS_MODEL,
                  source_sha256=sources, input_sha256=inputs,
                  analysis_sha256={str(p.relative_to(ROOT)): digest(p) for p in
                                   (ROOT/'core/gasprofile.py', ROOT/'QLFmodel/bubble_pdf_cache.py',
                                    ROOT/'forecasts/snr/total_snr.py')}, cases={})
    with cached_bubble_extraction():
        model = QLF_model(str(filename), profile_alpha=row['alpha'])
        np.testing.assert_allclose(model.Me/MSolar, row['mass_msun'], rtol=1e-12)
        for case, survey in [('mm_hd', megamapper), ('vro_so', VRO)]:
            path = CACHE / f'weights-{signature}-{case}.npz'
            relative = str(path.relative_to(ROOT))
            inputs[relative] = digest(path)
            with np.load(path, allow_pickle=False) as saved:
                w = dict(saved)
            z, k, mask = w['z'], w['kmean'], w['mask']
            np.testing.assert_array_equal(model.z[mask], z)
            assert len(k) == report['nbins']
            convention = 'long_hod' if getattr(survey, 'long_mode_halo_model_bias', False) else 'long_external'
            weight = (survey.fsky/(3*np.pi**2) * KSZ_coeff(model)[mask, None]**2
                      / H(z)[:, None] * w['short'] * w[convention])
            print(f'{case}: evaluating helium and ordinary-gas spectra', flush=True)
            reion = (model.Pge1h(k, survey) + model.Pge2h(k, survey))[mask]
            gas = cached_gas_spectra(k, z, survey)
            values = component_snr(z, weight, gas['total'], reion)
            np.testing.assert_allclose(values['snr2_bins']['helium'], row['snr2_bins'][case], rtol=1e-12)
            spectra_path = OUT / f'{case}_spectra.npz'
            np.savez_compressed(spectra_path, z=z, k_mpc=k*Mpc, weight=weight,
                                gas=gas['total'], gas_one=gas['one'], gas_two=gas['two'], helium=reion)
            report['cases'][case] = dict(**values,
                long_mode_bias=convention, sampled_redshift_range=[float(z[-1]), float(z[0])],
                spectra_file=str(spectra_path.relative_to(ROOT)), spectra_sha256=digest(spectra_path))
            save_json(OUT/'results.json', report)
            print(case, values['snr'], flush=True)
    assert sources == source_provenance()
    report['complete'] = True
    report['checks'] = ['Helium-only bins reproduce the current paper SNR grid to rtol=1e-12.',
                        'Total SNR squared equals gas plus helium plus the signed cross term.']
    save_json(OUT/'results.json', report)


if __name__ == '__main__':
    main()
