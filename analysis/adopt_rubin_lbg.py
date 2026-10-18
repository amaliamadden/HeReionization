"""Refresh Rubin forecasts while verifying reuse of unchanged MegaMapper results."""
import copy
import json
from pathlib import Path
import time
import numpy as np
from analysis import snr_grid as grid
from analysis.bubble_pdf_cache import cached_bubble_extraction

ROOT = grid.ROOT
OUT = ROOT / 'output/rubin_lbg_so_update'


def main():
    from core.surveyclass import VRO, CMB_SO
    from core.kszfunctions import SNR, beta_g
    from core.camb_wrapper import Power_Spectra
    from core.my_units import Mpc
    from core.kszfunctions import KSZ_coeff
    from core.preamble import H
    def factored_snr(survey, model, weights):
        np.testing.assert_array_equal(model.z[weights['mask']], weights['z'])
        power = (model.Pge1h(weights['kmean'], survey) +
                 model.Pge2h(weights['kmean'], survey))[weights['mask']]
        integrand = (power**2 * KSZ_coeff(model)[weights['mask'],None]**2 /
                     H(weights['z'])[:,None] * weights['short']['so'] *
                     weights['long']['external_bg'])
        bins = -survey.fsky/(3*np.pi**2)*np.trapz(integrand,weights['z'],axis=0)
        assert np.all(np.isfinite(bins)) and np.all(bins >= 0)
        return {'so':{'external_bg':{'snr':float(np.sqrt(bins.sum())),
                                    'snr2_bins':bins.tolist()}}}
    from QLFmodel.qlf_functions import QLF_model
    old = json.loads((OUT/'before/output/snr_grid_current.json').read_text())
    comparison = json.loads((ROOT/'output/wilson_white_snr_comparison/results.json').read_text())
    # Every physical dependency other than the two explicitly updated survey
    # modules must match the independently verified comparison calculation.
    for path, expected in comparison['source_sha256'].items():
        if path not in ('core/survey_inputs.py', 'core/surveyclass.py'):
            assert grid.digest(ROOT/path) == expected, path
    before = OUT/'before'
    for path in ('core/survey_inputs.py', 'core/surveyclass.py'):
        assert grid.digest(before/path) == comparison['source_sha256'][path]
    # MegaMapper's source arrays, CMB-HD and all signal functions are unchanged.
    for path, expected in old['source_sha256'].items():
        if path not in ('core/survey_inputs.py', 'core/surveyclass.py'):
            assert grid.digest(ROOT/path) == expected, path
    from core.survey_inputs import RUBIN_BIAS, RUBIN_LOG10_NGAL_H3
    np.testing.assert_array_equal(RUBIN_BIAS, comparison['nodes']['bias'])
    np.testing.assert_array_equal(RUBIN_LOG10_NGAL_H3, comparison['nodes']['log10_density_h3_mpc3'])
    cached = ROOT/'output/wilson_white_snr_comparison/wilson_white_linear_weights.npz'
    with np.load(cached) as a:
        weights = dict(z=a['z'], mask=a['mask'], kmean=a['kmean'],
                       short={'so':a['short_so']}, long={'external_bg':a['long']})
    sources = grid.source_provenance()
    report = dict(old, complete=False, results=[], source_sha256=sources,
                  source_signature=grid.source_key(sources),
                  adoption=dict(generator='analysis/adopt_rubin_lbg.py',
                    generator_sha256=grid.digest(__file__),
                    weights=str(cached.relative_to(ROOT)), weights_sha256=grid.digest(cached),
                    comparison_sha256=grid.digest(ROOT/'output/wilson_white_snr_comparison/results.json'),
                    mm_reuse='Unchanged MegaMapper inputs and physical dependencies; direct headline recheck recorded separately.'))
    linear = grid.LinearPowerCache(Power_Spectra())
    kernels = {}
    start = time.monotonic()
    with cached_bubble_extraction():
        for number, prior in enumerate(old['results']):
            row = copy.deepcopy(prior)
            assert grid.digest(ROOT/row['data_file']) == row['data_sha256']
            model = QLF_model(str(ROOT/row['data_file']), profile_alpha=row['alpha'])
            model.ps = linear
            model._galaxy_kernel_cache = kernels.setdefault(row['mass_msun'], {})
            values = factored_snr(VRO, model, weights)['so']['external_bg']
            row['snr']['vro_so'] = values['snr']
            row['snr2_bins']['vro_so'] = values['snr2_bins']
            row['verification'] = []
            if (row['log10_tq_yr'],row['C'],row['alpha'],row['mass_msun']) == (4,2,2.3,1e12):
                direct = SNR(VRO,CMB_SO,model,nbins=56)
                np.testing.assert_allclose(direct,values['snr2_bins'],rtol=1e-12)
                np.testing.assert_allclose(values['snr'],6.859849731586329,rtol=1e-12)
                from core.surveyclass import megamapper,CMB_HD
                check = SNR(megamapper,CMB_HD,model,nbins=56)
                np.testing.assert_allclose(check,row['snr2_bins']['mm_hd'],rtol=1e-12)
                row['verification'] = [{'both_cases_match_direct':True,'rtol':1e-12}]
            report['results'].append(row)
            report['elapsed_seconds'] = time.monotonic()-start
            grid.save_json(grid.OUTPUT,report)
            print(number+1, row['mass_file_label'],row['log10_tq_yr'],row['C'],row['alpha'],row['snr'],flush=True)
        report['complete'] = True
        grid.save_json(grid.OUTPUT,report)
        fid = json.loads((before/'output/fiducial_snr/results.json').read_text())
        fid['source_sha256'] = sources
        fid['input_sha256'] = {str(cached.relative_to(ROOT)):grid.digest(cached)}
        fid['verification'] = {'rubin_weights_verified_against_direct_headline':True,
                               'mm_headline_reuse_checked_against_direct':True}
        fid.pop('baseline_1e12_msun',None)
        for row in fid['results']:
            assert grid.digest(ROOT/row['data_file']) == row['data_sha256']
            fid['input_sha256'][row['data_file']] = row['data_sha256']
            model = QLF_model(str(ROOT/row['data_file']),profile_alpha=row['alpha'])
            model.ps = linear
            values = factored_snr(VRO,model,weights)['so']['external_bg']
            row['snr']['vro_so']=values['snr'];row['snr2_bins']['vro_so']=values['snr2_bins']
            row['verification']=[]
            print('fiducial',row['log10_tq_yr'],row['snr'],flush=True)
        fid['adoption']=report['adoption']
        grid.save_json(ROOT/'output/fiducial_snr/results.json',fid)
    z=np.linspace(5,2,31)
    bias=beta_g(z,np.array([0.]),VRO)[:,0]
    grid.save_json(OUT/'bias.json',dict(z=z.tolist(),bg=VRO.bg(z).tolist(),beta=bias.tolist(),
        fractional_difference=(bias/VRO.bg(z)-1).tolist(),host_mass_msun=(VRO.Mg(z)/__import__('core.my_units',fromlist=['MSolar']).MSolar).tolist()))
    print('COMPLETE',time.monotonic()-start,flush=True)


if __name__ == '__main__':
    main()
