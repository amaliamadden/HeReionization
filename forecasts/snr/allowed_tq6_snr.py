"""Forecast all sampled constraint-allowed histories at t_q=1e6 yr."""
import argparse
import json
import time
import numpy as np
from forecasts.snr.snr_grid import ROOT, CACHE, ALLOWED, digest, source_provenance, source_key, save_json, LinearPowerCache

OUT = ROOT/'output/forecasts/allowed_tq6_snr'
RESULTS = OUT/'results.json'
FIDUCIAL = (2.0, 3)


def load_results():
    report=json.loads(RESULTS.read_text())
    assert report['complete'] and len(report['results'])==42
    assert report['source_sha256']==source_provenance()
    for path,h in report['input_sha256'].items(): assert digest(ROOT/path)==h,path
    for row in report['results']:
        assert row['log10_tq_yr']==6
        assert digest(ROOT/row['data_file'])==row['data_sha256']
        for case in ('mm_hd','vro_so'):
            bins=np.asarray(row['snr2_bins'][case])
            assert np.all(np.isfinite(bins)) and np.all(bins>=0)
            np.testing.assert_allclose(np.sqrt(bins.sum()),row['snr'][case],rtol=1e-12)
    return report


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--partition',type=int,choices=(0,1))
    parser.add_argument('--assemble-only',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True);(OUT/'tables').mkdir(exist_ok=True)
    sources=source_provenance();signature=source_key(sources)
    grid_path=ROOT/'output/forecasts/snr_grid_current.json'
    grid=json.loads(grid_path.read_text())
    assert grid['complete'] and grid['source_sha256']==sources
    from forecasts.snr.optimistic_scan import completion_redshift
    histories=[dict(alpha=a,C=c,completion_redshift=completion_redshift(a,c)) for a,c in ALLOWED]
    assert all(2.5<=r['completion_redshift']<=3.0 for r in histories)
    masses=sorted({r['mass_msun'] for r in grid['results']})
    tasks=[(mass,a,c) for mass in masses for a,c in ALLOWED]
    z=np.linspace(5.9,2.,50)
    inputs={str(grid_path.relative_to(ROOT)):digest(grid_path)}
    weights={}
    for case in ('mm_hd','vro_so'):
        # The snr_grid survey weights use the same 50 model redshifts.
        path=CACHE/f'weights-{signature}-{case}.npz'
        inputs[str(path.relative_to(ROOT))]=digest(path)
        with np.load(path) as d:
            weights[case]=dict(z=d['z'],mask=d['mask'],kmean=d['kmean'],short={'cmb':d['short']},
                long={'external_bg':d['long_external'],'hod_beta_g':d['long_hod']})
    def row_path(task):
        mass,a,c=task
        return OUT/f'mass-{mass:.8g}-alpha-{a:.1f}-C-{c}.json'
    def valid(task):
        p=row_path(task)
        if not p.exists():return False
        saved=json.loads(p.read_text())
        return (saved['source_signature']==signature and saved['input_sha256']==inputs
                and digest(ROOT/saved['row']['data_file'])==saved['row']['data_sha256'])
    if not args.assemble_only:
        from QLFmodel.qlf_functions import QLF_model,write_N_M_V_file
        from core.my_units import Mpc,MSolar,Year
        from core.surveyclass import VRO,megamapper,CMB_SO,CMB_HD
        from core.camb_wrapper import Power_Spectra
        import core.kszfunctions as ksz
        from forecasts.snr.survey_bias_comparison import factored_snr
        from QLFmodel.bubble_pdf_cache import cached_bubble_extraction
        ksz.ps=LinearPowerCache(ksz.ps);linear=LinearPowerCache(Power_Spectra())
        kernels={};cases={'mm_hd':(megamapper,CMB_HD),'vro_so':(VRO,CMB_SO)}
        selected=tasks if args.partition is None else [t for t in tasks if masses.index(t[0])%2==args.partition]
        with cached_bubble_extraction():
            for task in selected:
                mass,a,c=task
                if valid(task):continue
                prior=[r for r in grid['results'] if (r['log10_tq_yr'],r['alpha'],r['C'],r['mass_msun'])==(6,a,c,mass)]
                if prior:
                    assert len(prior)==1
                    row=prior[0]
                else:
                    start=time.monotonic()
                    filename=OUT/'tables'/f'Nb_tq_6_Me_{mass:.8g}_C_{c}_alpha_{a:.1f}.csv'
                    metadata=filename.with_suffix('.json')
                    params=dict(source_signature=signature,alpha=a,C=c,lifetime_yr=1e6,mass_msun=mass)
                    if not (filename.exists() and metadata.exists() and json.loads(metadata.read_text()).get('parameters')==params and json.loads(metadata.read_text()).get('sha256')==digest(filename)):
                        write_N_M_V_file(filename,z,1e6*Year,mass*MSolar,C=c,sed_alpha=a,Vmin=.001*Mpc**3,Vmax=1e9*Mpc**3,nbins=1200)
                        save_json(metadata,dict(parameters=params,sha256=digest(filename)))
                    model=QLF_model(str(filename),profile_alpha=a);model.ps=linear
                    model._galaxy_kernel_cache=kernels.setdefault(mass,{})
                    np.testing.assert_array_equal(model.z,z)
                    row=dict(log10_tq_yr=6,alpha=a,C=c,mass_msun=mass,data_file=str(filename.relative_to(ROOT)),data_sha256=digest(filename),snr={},snr2_bins={},verification=[])
                    for case,(survey,cmb) in cases.items():
                        convention='hod_beta_g' if getattr(survey,'long_mode_halo_model_bias',False) else 'external_bg'
                        value=factored_snr(survey,model,weights[case])['cmb'][convention]
                        row['snr'][case]=value['snr'];row['snr2_bins'][case]=value['snr2_bins']
                        if (a,c)==FIDUCIAL and mass==1e12:
                            direct=ksz.SNR(survey,cmb,model,nbins=56)
                            np.testing.assert_allclose(direct,value['snr2_bins'],rtol=1e-12,atol=0)
                            row['verification'].append(dict(case=case,matches_direct=True,rtol=1e-12))
                    print(task,row['snr'],round(time.monotonic()-start,1),'seconds',flush=True)
                save_json(row_path(task),dict(source_signature=signature,input_sha256=inputs,row=row))
    assert sources==source_provenance()
    complete=all(valid(t) for t in tasks)
    report=dict(complete=complete,source_sha256=sources,source_signature=signature,input_sha256=inputs,
        generator='forecasts/snr/allowed_tq6_snr.py',generator_sha256=digest(__file__),
        verification_model=dict(alpha=2.0,C=3,lifetime_yr=1e6,completion_redshift=completion_redshift(*FIDUCIAL)),
        allowed_histories=histories,validity=dict(completion_redshift_range=[2.5,3.0],sampled_alphas=[1.4,1.7,2.0,2.3],sampled_C=[1,2,3,4,5]),
        survey_support=[2.,5.],nbins=56,photoz_and_rsd='omitted',ordinary_gas='held fixed',
        results=[json.loads(row_path(t).read_text())['row'] for t in tasks if valid(t)])
    path=RESULTS if args.partition is None else OUT/f'part{args.partition}.json'
    save_json(path,report)
    if args.assemble_only:load_results()
    print('COMPLETE' if complete else 'PARTITION COMPLETE',len(report['results']),flush=True)


if __name__=='__main__':main()
