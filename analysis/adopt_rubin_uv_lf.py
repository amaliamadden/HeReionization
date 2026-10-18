"""Adopt the verified UV-LF/HOD model across the full SNR grid and fiducials.

Reuses only unchanged MegaMapper results and the independently verified UV
Fourier weights. Recomputes Rubin P_ge for every model. Direct headline tests
check both survey defaults; each fiducial is checked against direct SNR.
Run: OMP_NUM_THREADS=2 MPLBACKEND=Agg python -m analysis.adopt_rubin_uv_lf
"""
import copy
import json
import time
from pathlib import Path
import numpy as np
from analysis import snr_grid as grid
from analysis.bubble_pdf_cache import cached_bubble_extraction

ROOT = grid.ROOT
OUT = ROOT/'output/rubin_uv_lf_update'
BEFORE = OUT/'before'


def main():
    from core.surveyclass import VRO, CMB_SO, megamapper, CMB_HD
    from core.kszfunctions import SNR
    from core.camb_wrapper import Power_Spectra
    from QLFmodel.qlf_functions import QLF_model
    from analysis.survey_bias_comparison import factored_snr
    old = json.loads((BEFORE/'output/snr_grid_current.json').read_text())
    comparison = json.loads((ROOT/'output/rubin_uv_lf_comparison/results.json').read_text())
    assert old['complete'] and comparison['complete'] and VRO.long_mode_halo_model_bias
    changed = {'core/surveyclass.py', 'core/kszfunctions.py', 'analysis/snr_grid.py',
               'analysis/rubin_uv_lf_comparison.py'}
    for record in [old, comparison]:
        for path, expected in record['source_sha256'].items():
            if path not in changed:
                assert grid.digest(ROOT/path) == expected, path
    cache = ROOT/'output/rubin_uv_lf_comparison/weights_uv_lf.npz'
    with np.load(cache) as a:
        weights = dict(z=a['z'], mask=a['mask'], kmean=a['kmean'],
            short={'so':a['short_so']},
            long={'external_bg':a['long_external'], 'hod_beta_g':a['long_hod']})
    sources = grid.source_provenance()
    adoption = dict(generator=str(Path(__file__).relative_to(ROOT)),
        generator_sha256=grid.digest(__file__), survey=VRO.source,
        weights=str(cache.relative_to(ROOT)), weights_sha256=grid.digest(cache),
        comparison_sha256=grid.digest(ROOT/'output/rubin_uv_lf_comparison/results.json'),
        mm_reuse='Inputs and physical dependencies unchanged; direct headline rechecked.',
        bias='Rubin HOD beta_g(k) on all scales; MegaMapper retains external long-mode bias')
    report = dict(old, complete=False, results=[], source_sha256=sources,
        source_signature=grid.source_key(sources), adoption=adoption, bias=adoption['bias'])
    saved_rows = OUT/'model_rows'; saved_rows.mkdir(exist_ok=True)
    linear = grid.LinearPowerCache(Power_Spectra())
    kernels = {}
    started = time.monotonic()
    with cached_bubble_extraction():
        for number, prior in enumerate(old['results']):
            row = copy.deepcopy(prior)
            assert grid.digest(ROOT/row['data_file']) == row['data_sha256']
            row_path = saved_rows/(Path(row['data_file']).stem+'.json')
            headline = (row['log10_tq_yr'],row['C'],row['alpha'],row['mass_msun']) == (4,2,2.3,1e12)
            if row_path.exists() and not headline:
                saved = json.loads(row_path.read_text())
                if saved['source_signature'] == report['source_signature']:
                    report['results'].append(saved['row']); continue
            model = QLF_model(str(ROOT/row['data_file']), profile_alpha=row['alpha'])
            model.ps = linear
            model._galaxy_kernel_cache = kernels.setdefault(row['mass_msun'], {})
            value = factored_snr(VRO,model,weights)['so']['hod_beta_g']
            row['snr']['vro_so'] = value['snr']
            row['snr2_bins']['vro_so'] = value['snr2_bins']
            row['verification'] = []
            if headline:
                direct = SNR(VRO,CMB_SO,model,nbins=56)
                np.testing.assert_allclose(direct,value['snr2_bins'],rtol=1e-12)
                np.testing.assert_allclose(value['snr'],comparison['forecasts']['uv_lf']['hod_beta_g']['snr'],rtol=1e-12)
                direct_mm = SNR(megamapper,CMB_HD,model,nbins=56)
                np.testing.assert_allclose(direct_mm,row['snr2_bins']['mm_hd'],rtol=1e-12)
                row['verification']=[dict(both_survey_defaults_match_direct=True,rtol=1e-12)]
            report['results'].append(row)
            grid.save_json(row_path,dict(source_signature=report['source_signature'],row=row))
            report['elapsed_seconds']=time.monotonic()-started
            grid.save_json(grid.OUTPUT,report)
            print(number+1,row['mass_file_label'],row['log10_tq_yr'],row['C'],row['alpha'],row['snr'],flush=True)
        assert len(report['results'])==70
        report['complete']=True
        grid.save_json(grid.OUTPUT,report)
        fid=json.loads((BEFORE/'output/fiducial_snr/results.json').read_text())
        fid.update(complete=False,source_sha256=sources,
                   input_sha256={str(cache.relative_to(ROOT)):grid.digest(cache)},adoption=adoption)
        fid.pop('baseline_1e12_msun',None)
        for row in fid['results']:
            assert grid.digest(ROOT/row['data_file'])==row['data_sha256']
            fid['input_sha256'][row['data_file']]=row['data_sha256']
            model=QLF_model(str(ROOT/row['data_file']),profile_alpha=row['alpha']);model.ps=linear
            value=factored_snr(VRO,model,weights)['so']['hod_beta_g']
            row['snr']['vro_so']=value['snr'];row['snr2_bins']['vro_so']=value['snr2_bins']
            direct=SNR(VRO,CMB_SO,model,nbins=56)
            np.testing.assert_allclose(direct,value['snr2_bins'],rtol=1e-12)
            row['verification']=[dict(rubin_matches_direct=True,rtol=1e-12)]
            print('fiducial',row['log10_tq_yr'],row['snr'],flush=True)
        fid['complete']=True
        fid['verification']=dict(rubin_fiducials_match_direct=True,mm_headline_matches_direct=True)
        grid.save_json(ROOT/'output/fiducial_snr/results.json',fid)
    assert grid.source_provenance()==sources, 'Sources changed during calculation'
    print('COMPLETE',time.monotonic()-started,flush=True)


if __name__=='__main__':main()
