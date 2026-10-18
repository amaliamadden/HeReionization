"""Regenerate gas-dependent paper figures with the original Sorini spectra.

Reuse saved bands only after independently recomputing the gas, reionization
and covariance arrays with the current scientific sources.
"""
from pathlib import Path
import hashlib
import json
import shutil
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'output/regular_sorini_update'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    import matplotlib.pyplot as plt
    from analysis.sorini_gas import coadded_spectra, MODEL
    from analysis.sorini_gas_figure import make_sorini_gas_figure
    from analysis.bubble_pdf_cache import cached_bubble_extraction
    from analysis.snr_grid import LinearPowerCache
    from analysis.pge_bandpowers import coadd_bandpowers
    from QLFmodel.qlf_functions import QLF_model
    from scipy.interpolate import RegularGridInterpolator
    import core.kszfunctions as ksz

    OUT.mkdir(parents=True, exist_ok=True)
    notebook = json.loads((ROOT/'paper figures.ipynb').read_text())
    prior = json.loads((ROOT/'output/main_pge_refresh/results.json').read_text())
    ns = dict(__name__='__sorini_update__', PGE_FIDUCIAL_ALPHA=2.3, PGE_Z_ALPHA_VALUES=[2., 2.3])
    for index in (0, 2, 20, 25):
        exec(compile(''.join(notebook['cells'][index]['source']),
                     f'paper figures.ipynb:cell{index}', 'exec'), ns)
    current_scientific_digest = ns['_source_tree_digest']()
    ns['_forecast_source_signature'] = prior['scientific_sources']
    ns['pge_alpha_data_file'] = lambda alpha: str(
        Path('QLFmodel/data_files')/f'Nb_tq_4_Me_12.0_C_2_alpha_{alpha:.1f}.csv')
    ns['model_headline_tanh'] = None
    ksz.ps = LinearPowerCache(ksz.ps)
    print('Loading fiducial reionization model for cache validation', flush=True)
    with cached_bubble_extraction():
        model = QLF_model(ns['pge_alpha_data_file'](2.3), profile_alpha=2.3)
    model.ps = LinearPowerCache(model.ps)
    plot = ns['plot_Pge_errorbar']
    ns['plot_Pge_errorbar'] = lambda *a, **kw: plot(*a, **kw) if a[4].endswith('_combined.pdf') else None
    sources = {str(p.relative_to(ROOT)): digest(p) for p in [
        Path(__file__), ROOT/'paper figures.ipynb', ROOT/'analysis/sorini_gas.py',
        ROOT/'analysis/sorini_gas_figure.py', ROOT/'analysis/plotstyle.py',
        ROOT/'analysis/bandpower_plotting.py', ROOT/'analysis/pge_bandpowers.py',
        ROOT/'output/main_pge_refresh/results.json', *sorted((ROOT/'core').glob('*.py'))]}
    outputs, checks = {}, {}
    for case in ns['PGE_CASES']:
        path = ROOT/f"output/main_pge_refresh/bands_{case['key']}.npz"
        sources[str(path.relative_to(ROOT))] = digest(path)
        with np.load(path, allow_pickle=False) as saved:
            result = dict(saved)
        reference = ns['run_pge_large_scale_reference'](case)
        k, z = reference['fine_k'], reference['z']
        z_edges = np.linspace(ns['PGE_ZMIN'], ns['PGE_ZMAX'], len(z)+1)
        direct_error = np.stack([ksz.Delta_Pge(
            case['survey'], case['cmb'], model, float(lo), float(hi), nzbins=3,
            kSmin=ns['PGE_KMIN'], kSmax=ns['PGE_KMAX'], nkbins=len(k), compute_pge=False)[3]
            for lo, hi in zip(z_edges[:-1], z_edges[1:])])
        np.testing.assert_allclose(direct_error, reference['fine_error'], rtol=1e-11, atol=0)
        supported = case['survey'].valid_redshift_mask(model.z)
        zz, kk = np.meshgrid(z, k, indexing='ij')
        for method, name in [(model.Pge1h, 'fine_one'), (model.Pge2h, 'fine_two')]:
            power = method(k, case['survey'])[supported]
            interpolate = RegularGridInterpolator((model.z[supported], k), power, bounds_error=True)
            direct = interpolate(np.column_stack((zz.ravel(), kk.ravel()))).reshape(zz.shape)
            averaged = coadd_bandpowers(direct, direct_error, axis=0)[0]
            np.testing.assert_allclose(averaged, result[name], rtol=1e-10, atol=0)
        gas = coadded_spectra(reference['fine_k'], reference['z'], reference['fine_error'],
                             case['survey'], k_group=ns['PGE_K_SUBBINS'])
        for new, old in [('bands_one', 'gas_one'), ('bands_two', 'gas_two'),
                         ('fine_one', 'fine_gas_one'), ('fine_two', 'fine_gas_two'), ('error', 'delta')]:
            np.testing.assert_allclose(gas[new], result[old], rtol=1e-11, atol=0)
        checks[case['key']] = dict(original_gas_bands_match_direct=True,
                                   reionization_matches_direct=True, forecast_errors_unchanged=True)
        ns['plot_pge_case'](case, result)
        filename = case['combined_filename']
        shutil.copy2(ROOT/'figures'/filename, ROOT/'paper/figures'/filename)
        outputs[filename] = digest(ROOT/'figures'/filename)
        preview = ROOT/'figures/diagnostics/regular_sorini_update'/filename.replace('.pdf', '.png')
        preview.parent.mkdir(parents=True, exist_ok=True)
        plt.gcf().savefig(preview, dpi=170)
        plt.close('all')
        print('Updated', filename, flush=True)
    filename = 'pge_sorini_gas.pdf'
    make_sorini_gas_figure(ROOT/'figures'/filename, OUT/'gas')
    shutil.copy2(ROOT/'figures'/filename, ROOT/'paper/figures'/filename)
    outputs[filename] = digest(ROOT/'figures'/filename)
    for path, expected in sources.items():
        assert digest(ROOT/path) == expected, path
    (OUT/'figure_generation.json').write_text(json.dumps(dict(
        model=MODEL, sources=sources, outputs=outputs, checks=checks,
        current_scientific_digest=current_scientific_digest,
        reused_cache_digest=prior['scientific_sources']['python'],
        notebook_cells=[0, 2, 20, 25], complete=True), indent=2)+'\n')
    print('Original Sorini paper figures complete', flush=True)


if __name__ == '__main__':
    main()
