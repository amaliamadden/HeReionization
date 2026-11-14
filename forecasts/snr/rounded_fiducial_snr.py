"""Keep alpha=2 and tune clumping to z_end=2.7 for the lower SNR line."""
import argparse
import json
import numpy as np
from forecasts.snr.snr_grid import ROOT,CACHE,digest,source_provenance,source_key,save_json,LinearPowerCache

OUT=ROOT/'output/forecasts/rounded_fiducial_snr'
RESULTS=OUT/'results.json'


def select_model():
    from scipy.integrate import solve_ivp
    from QLFmodel.qlf_functions import ion_rate
    from forecasts.snr.optimistic_scan import completion_redshift
    clumping=4.5
    def completed(z,x):return x[0]-1
    completed.terminal=True
    sol=solve_ivp(lambda z,x:ion_rate(z,x,clumping,2.),(6.,2.),[0.],rtol=1e-8,atol=1e-10,max_step=.01,events=completed)
    # The production history interpolates between integer C nodes. Both
    # that history and the independently refined ODE must round to z=2.7.
    refined=float(sol.t_events[0][0]);assert abs(refined-2.7)<.01
    assert abs(completion_redshift(2.,clumping)-2.7)<.01
    return dict(alpha=2.,C=clumping,lifetime_yr=1e6,completion_redshift=completion_redshift(2.,clumping),
                refined_ode_completion_redshift=refined,target_completion_redshift=2.7)


def load_results():
    r=json.loads(RESULTS.read_text());assert r['complete'] and len(r['results'])==7
    assert r['source_sha256']==source_provenance()
    for p,h in r['input_sha256'].items():assert digest(ROOT/p)==h
    for row in r['results']:
        assert digest(ROOT/row['data_file'])==row['data_sha256']
        for case in ('mm_hd','vro_so'):
            bins=np.asarray(row['snr2_bins'][case]);assert np.all(np.isfinite(bins)) and np.all(bins>=0)
            np.testing.assert_allclose(np.sqrt(bins.sum()),row['snr'][case],rtol=1e-12)
    return r


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--partition',type=int,choices=(0,1));parser.add_argument('--assemble-only',action='store_true');args=parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True);(OUT/'tables').mkdir(exist_ok=True)
    sources=source_provenance();signature=source_key(sources);spec=select_model();c=spec['C']
    gp=ROOT/'output/forecasts/snr_grid_current.json';grid=json.loads(gp.read_text());assert grid['complete'] and grid['source_sha256']==sources
    masses=sorted({r['mass_msun'] for r in grid['results']});inputs={str(gp.relative_to(ROOT)):digest(gp)}
    weights={}
    for case in ('mm_hd','vro_so'):
        # The snr_grid survey weights use the same 50 model redshifts.
        p=CACHE/f'weights-{signature}-{case}.npz';inputs[str(p.relative_to(ROOT))]=digest(p)
        with np.load(p) as d:weights[case]=dict(z=d['z'],mask=d['mask'],kmean=d['kmean'],short={'cmb':d['short']},long={'external_bg':d['long_external'],'hod_beta_g':d['long_hod']})
    def path(m):return OUT/f'mass-{m:.8g}.json'
    def valid(m):
        if not path(m).exists():return False
        r=json.loads(path(m).read_text())
        return r['source_sha256']==sources and r['input_sha256']==inputs and r['model']==spec and digest(ROOT/r['row']['data_file'])==r['row']['data_sha256']
    print('Model',spec,flush=True)
    if not args.assemble_only:
        from QLFmodel.qlf_functions import QLF_model,write_N_M_V_file
        from core.my_units import Mpc,MSolar,Year
        from core.surveyclass import VRO,megamapper
        from core.camb_wrapper import Power_Spectra
        from forecasts.snr.survey_bias_comparison import factored_snr
        from QLFmodel.bubble_pdf_cache import cached_bubble_extraction
        linear=LinearPowerCache(Power_Spectra());z=np.linspace(5.9,2.,50)
        selected=masses if args.partition is None else masses[args.partition::2]
        with cached_bubble_extraction():
            for m in selected:
                if valid(m):continue
                filename=OUT/'tables'/f'Nb_tq_6_Me_{m:.8g}_C_{c:.12f}_alpha_2.0.csv'
                write_N_M_V_file(filename,z,1e6*Year,m*MSolar,C=c,sed_alpha=2.,Vmin=.001*Mpc**3,Vmax=1e9*Mpc**3,nbins=1200)
                model=QLF_model(str(filename),profile_alpha=2.);model.ps=linear
                np.testing.assert_array_equal(model.z,z)
                row=dict(log10_tq_yr=6,alpha=2.,C=c,mass_msun=m,data_file=str(filename.relative_to(ROOT)),data_sha256=digest(filename),snr={},snr2_bins={})
                for case,survey in [('mm_hd',megamapper),('vro_so',VRO)]:
                    convention='hod_beta_g' if getattr(survey,'long_mode_halo_model_bias',False) else 'external_bg'
                    v=factored_snr(survey,model,weights[case])['cmb'][convention]
                    row['snr'][case]=v['snr'];row['snr2_bins'][case]=v['snr2_bins']
                save_json(path(m),dict(source_sha256=sources,input_sha256=inputs,model=spec,row=row))
                print(m,row['snr'],flush=True)
    assert sources==source_provenance()
    report=dict(complete=all(valid(m) for m in masses),source_sha256=sources,input_sha256=inputs,model=spec,
                generator='forecasts/snr/rounded_fiducial_snr.py',generator_sha256=digest(__file__),
                results=[json.loads(path(m).read_text())['row'] for m in masses if valid(m)])
    save_json(RESULTS if args.partition is None else OUT/f'part{args.partition}.json',report)
    if args.assemble_only:load_results()
    print('COMPLETE',len(report['results']),flush=True)


if __name__=='__main__':main()
