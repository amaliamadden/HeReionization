"""ASO Table 1 goal forecasts for the separate Fisher manuscript.

Run with OMP_NUM_THREADS=2 python -m forecasts.aso_goal_forecasts weights|scan|bands.
Caches include current scientific sources and exact numerical grids. Existing
SO and CMB-HD forecasts remain available as regression references.
"""
import argparse
import json
import os
from pathlib import Path
import time
from contextlib import contextmanager

import numpy as np
from forecasts.snr_grid import ROOT, digest, resolve_saved_path, source_provenance, LinearPowerCache

OUT = ROOT/'output/forecasts/aso_goal_forecasts'
from core.surveyclass import (ASO_GOAL_DEPTHS as DEPTHS, ASO_GOAL_BEAMS as BEAMS,
                              aso_goal_instrument as instrument)


def save(path, value):
    def convert(v):
        if isinstance(v, np.ndarray): return v.tolist()
        if isinstance(v, np.generic): return v.item()
        raise TypeError(type(v).__name__)
    path.write_text(json.dumps(value, indent=2, default=convert, allow_nan=False)+'\n')


def cached(name, identity, calculate):
    path = OUT/(name+'.npz')
    stamp = json.dumps(identity, sort_keys=True)
    if path.exists():
        with np.load(path) as f:
            if str(f['identity']) == stamp:
                print('Cache:', name, flush=True)
                return {k:f[k] for k in f.files if k != 'identity'}
    result = calculate()
    np.savez_compressed(path, identity=stamp, **result)
    return result


@contextmanager
def shared_galaxy_kernels():
    """Memoize unchanged galaxy kernels across histories at identical masses."""
    import QLFmodel.qlf_functions as qlf
    original=qlf.QLF_model._host_galaxy_kernel
    original_beta=qlf.beta_g
    kernels={};betas={}
    def kernel(model,k,survey,mask):
        key=(float(model.Me),model.z.tobytes(),np.asarray(k).tobytes(),model._experiment_cache_key(survey),mask.tobytes())
        if key not in kernels:kernels[key]=original(model,k,survey,mask)
        return kernels[key].copy()
    def beta(z,k,survey):
        key=(np.asarray(z).tobytes(),np.asarray(k).tobytes(),qlf.QLF_model._experiment_cache_key(survey))
        if key not in betas:betas[key]=original_beta(z,k,survey)
        return betas[key].copy()
    qlf.QLF_model._host_galaxy_kernel=kernel;qlf.beta_g=beta
    try:yield
    finally:qlf.QLF_model._host_galaxy_kernel=original;qlf.beta_g=original_beta


def weights():
    from core.surveyclass import megamapper, CMB_HD
    from core.my_units import Mpc
    from core import kszfunctions as ksz
    from forecasts.fisher_gas_forecast import check_inputs, SCENARIOS, nuisance_templates, amplitude_forecast, quadrature_weights
    from forecasts.total_snr import component_snr
    base = json.loads((ROOT/'output/forecasts/total_snr/results.json').read_text())
    check_inputs(base)
    ksz.ps = LinearPowerCache(ksz.ps)
    report = dict(complete=False, sources=source_provenance(), depths=DEPTHS, beams=BEAMS,
                  reference='https://arxiv.org/html/2503.00636v3#S1.T1', cases={})
    for name, old in [('vro_aso', 'vro_so'), ('mm_aso', 'mm_hd')]:
        with np.load(resolve_saved_path(ROOT/base['cases'][old]['spectra_file'])) as f: d=dict(f)
        path=next(p for p in base['input_sha256'] if p.endswith('-'+old+'.npz'))
        with np.load(resolve_saved_path(ROOT/path)) as f: w=dict(f)
        if name=='vro_aso':
            comp=json.loads((ROOT/'output/forecasts/advanced_so_comparison/results.json').read_text())
            for field in ('source_sha256','analysis_sha256','input_sha256'):
                for p,h in comp[field].items(): assert digest(ROOT/p)==h,p
            with np.load(ROOT/'output/forecasts/advanced_so_comparison/weights_aso_goal.npz') as f:
                short=f['short']; np.testing.assert_array_equal(f['z'],d['z'])
        else:
            k,bins,edges=ksz._build_short_mode_grid(.01/Mpc,3/Mpc,56,30)
            def calculate():
                print('Computing MegaMapper short-mode galaxy covariance',flush=True)
                _,one=ksz.Pgg1h(k[0],k[-1],megamapper,d['z'],n=len(k))
                _,two=ksz.Pgg2h(k[0],k[-1],megamapper,d['z'],n=len(k),halo_model_bias=True)
                return dict(pgg=one+two)
            cov=cached('mm_full_covariance',dict(sources=report['sources'],k=k.tolist(),z=d['z'].tolist()),calculate)
            original=ksz._integrate_supported_short_modes(bins,d['z'],cov['pgg'],CMB_HD)[0]
            np.testing.assert_allclose(original,w['short'],rtol=1e-7,atol=0)
            short=ksz._integrate_supported_short_modes(bins,d['z'],cov['pgg'],instrument())[0]
        ratio=np.divide(short,w['short'],out=np.ones_like(short),where=w['short']>0)
        np.testing.assert_array_equal(short==0,w['short']==0)
        d['weight']=d['weight']*ratio
        np.savez_compressed(OUT/(name+'_spectra.npz'),**d)
        np.savez_compressed(OUT/(name+'_weights.npz'),**{**w,'short':short})
        precision=quadrature_weights(d['z'])[:,None]*d['weight']
        entry=dict(total=component_snr(d['z'],d['weight'],d['gas'],d['helium']),forecasts={},cumulative_snr={},redshift_bin_sensitivity={})
        for scenario in SCENARIOS:
            t,_=nuisance_templates(d['z'],d['gas_one'],d['gas_two'],scenario)
            entry['forecasts'][scenario]=amplitude_forecast(d['helium'],t,precision)
            entry['cumulative_snr'][scenario]=[amplitude_forecast(d['helium'][:,:j],t[:,:j],precision[:,:j])['snr'] for j in range(1,57)]
            assert np.all(np.diff(entry['cumulative_snr'][scenario])>=-1e-8)
        for key,edges in [('0.25',np.arange(2,5.01,.25)),('each_redshift_node',np.r_[2.,(d['z'][::-1][:-1]+d['z'][::-1][1:])/2,5.])]:
            t,_=nuisance_templates(d['z'],d['gas_one'],d['gas_two'],'binned_split',edges)
            entry['redshift_bin_sensitivity'][key]=amplitude_forecast(d['helium'],t,precision)
        np.testing.assert_allclose(entry['forecasts']['fixed']['snr'],entry['total']['snr']['helium'],rtol=1e-12)
        if name=='vro_aso':
            for s in SCENARIOS: np.testing.assert_allclose(entry['forecasts'][s]['snr'],comp['gas_marginalization']['aso_goal'][s]['snr'],rtol=1e-12)
        report['cases'][name]=entry
        print(name,{s:v['snr'] for s,v in entry['forecasts'].items()},flush=True)
        save(OUT/'results.json',report)
    report['complete']=True
    report['files']={p.name:digest(p) for p in OUT.glob('*_spectra.npz')}
    report['files'].update({p.name:digest(p) for p in OUT.glob('*_weights.npz')})
    save(OUT/'results.json',report)


def scan(partition=None,partitions=1,assemble_only=False,select_files=None):
    from QLFmodel.qlf_functions import QLF_model
    from core.surveyclass import megamapper,VRO
    from core.camb_wrapper import Power_Spectra
    from core.kszfunctions import KSZ_coeff
    from core.preamble import H
    from QLFmodel.bubble_pdf_cache import cached_bubble_extraction
    reports={name:json.loads((ROOT/path).read_text()) for name,path in [
        ('grid','output/forecasts/snr_grid_current.json'),('fiducial','output/forecasts/fiducial_snr/results.json'),
        ('allowed','output/forecasts/allowed_tq6_snr/results.json'),('rounded','output/forecasts/rounded_fiducial_snr/results.json')]}
    # Only these grid rows appear in the current lifetime panels; the lower
    # panels use the separate fixed-lifetime allowed-history calculations.
    reports['grid']['results']=[r for r in reports['grid']['results'] if r['C']==2 and r['alpha']==2.3]
    reports['fiducial']['results']=[r for r in reports['fiducial']['results'] if r['log10_tq_yr']==6]
    sources=source_provenance(); linear=LinearPowerCache(Power_Spectra())
    weights={}
    for name in ('mm_aso','vro_aso'):
        with np.load(OUT/(name+'_weights.npz')) as f:
            weights[name]=dict(z=f['z'],mask=f['mask'],kmean=f['kmean'],short={'cmb':f['short']},long={'external_bg':f['long_external'],'hod_beta_g':f['long_hod']})
    baseline=json.loads((ROOT/'output/forecasts/total_snr/results.json').read_text())
    for name in ('mm_hd','vro_so'):
        path=next(p for p in baseline['input_sha256'] if p.endswith('-'+name+'.npz'))
        assert digest(ROOT/path)==baseline['input_sha256'][path]
        with np.load(resolve_saved_path(ROOT/path)) as f:weights[name]=dict(z=f['z'],mask=f['mask'],kmean=f['kmean'],short={'cmb':f['short']},long={'external_bg':f['long_external'],'hod_beta_g':f['long_hod']})
    unique={r['data_file']:r for report in reports.values() for r in report['results']}
    unique=dict(sorted(unique.items(),key=lambda item:(item[1]['mass_msun'],item[0])))
    masses=sorted({r['mass_msun'] for r in unique.values()})
    calculated={}; start=time.monotonic()
    with cached_bubble_extraction(),shared_galaxy_kernels():
        for i,(filename,row) in enumerate(unique.items()):
            if select_files is not None and filename not in select_files:continue
            if partition is not None and masses.index(row['mass_msun'])%partitions!=partition:continue
            assert digest(ROOT/filename)==row['data_sha256']
            key=digest(ROOT/filename)[:24]+'-'+str(row['alpha'])
            identity=dict(sources=sources,data=row['data_sha256'],alpha=row['alpha'],k=weights['vro_aso']['kmean'].tolist())
            def calculate():
                if assemble_only:raise ValueError('Missing validated model cache: '+filename)
                model=QLF_model(str(ROOT/filename),profile_alpha=row['alpha']); model.ps=linear
                result={'coefficient':KSZ_coeff(model)}
                for name,survey in [('mm_aso',megamapper),('vro_aso',VRO)]:
                    result[name]=(model.Pge1h(weights[name]['kmean'],survey)+model.Pge2h(weights[name]['kmean'],survey))[weights[name]['mask']]
                return result
            raw=cached('model-spectra-'+key,identity,calculate)
            data={}
            for name,survey,signal_name in [('mm_aso',megamapper,'mm_aso'),('vro_aso',VRO,'vro_aso'),('mm_hd',megamapper,'mm_aso'),('vro_so',VRO,'vro_aso')]:
                w=weights[name];convention='hod_beta_g' if getattr(survey,'long_mode_halo_model_bias',False) else 'external_bg'
                common=raw['coefficient'][w['mask'],None]**2/H(w['z'])[:,None]*raw[signal_name]**2
                data[name]=-survey.fsky/(3*np.pi**2)*np.trapz(common*w['short']['cmb']*w['long'][convention],w['z'],axis=0)
                if name in ('mm_hd','vro_so'):
                    np.testing.assert_allclose(data[name],row['snr2_bins'][name],rtol=1e-7,atol=1e-16)
            calculated[filename]={**row,'snr':{n:float(np.sqrt(v.sum())) for n,v in data.items()},'snr2_bins':data}
            for stale_field in ('elapsed_seconds','verification'):
                calculated[filename].pop(stale_field,None)
            print(f'{i+1}/{len(unique)} {filename}: {calculated[filename]["snr"]} ({time.monotonic()-start:.0f}s)',flush=True)
    if partition is not None:return
    for name,report in reports.items():
        from forecasts.snr_grid import source_key
        result=dict(complete=True,results=[calculated[r['data_file']] for r in report['results']],
            source_sha256=sources,source_signature=source_key(sources),instrument='ASO goal Table 1',
            survey_support=[2.,5.],nbins=56,k_range_mpc=[.01,3.],
            checks=['Every model reproduces the original SO and CMB-HD per-k-bin SNR squared to rtol=1e-7.',
                    'Galaxy kernels cached only at identical mass, survey, redshift and k; each bubble spectrum recomputed.'],
            forecast_weights_sha256={n:digest(OUT/(n+'_weights.npz')) for n in ('vro_aso','mm_aso')},
            driver_sha256=digest(__file__))
        forecast_report=json.loads((OUT/'results.json').read_text())
        result['forecast_report_sha256']=digest(OUT/'results.json')
        result['sigma_z_over_1pz']={n:forecast_report.get('photoz',{}).get('sigma_z_over_1pz',0.) if n=='vro_aso' else 0.
                                  for n in ('mm_hd','vro_so','mm_aso','vro_aso')}
        for field in ('model','allowed_histories'):
            if field in report:result[field]=report[field]
        save(OUT/('scan_'+name+'.json'),result)


def bands():
    from scipy.integrate import simpson
    from scipy.interpolate import interp1d, RegularGridInterpolator
    from core.surveyclass import VRO,megamapper
    from core.my_units import Mpc
    from core.preamble import H
    from core import kszfunctions as ksz
    from QLFmodel.qlf_functions import QLF_model
    from QLFmodel.bubble_pdf_cache import cached_bubble_extraction
    from core.kszfunctions import coadd_bandpowers
    from core.gasprofile import cached_gas_spectra
    ksz.ps=LinearPowerCache(ksz.ps)
    sources=source_provenance()
    grids=[np.linspace(lo,hi,n+1) for lo,hi,n in [(2.1,3.1,10),(3.1,4.1,10),(4.1,5.,8)]]
    intervals=[(lo,hi) for g in grids for lo,hi in zip(g[:-1],g[1:])]
    nodes=np.unique(np.concatenate([np.linspace(hi,lo,3) for lo,hi in intervals]))[::-1]
    centers=np.array([(lo+hi)/2 for lo,hi in intervals])
    indices=[np.array([np.argmin(abs(nodes-z)) for z in np.linspace(hi,lo,3)]) for lo,hi in intervals]
    k,bins,edges=ksz._build_short_mode_grid(.15/Mpc,1.2/Mpc,24,30)
    kc=np.exp(np.mean(np.log(bins),axis=1))
    report=dict(complete=False,sources=sources,subbin_edges=grids,verification=[],cases={})
    with cached_bubble_extraction():
        for name,survey in [('vro_aso',VRO),('mm_aso',megamapper)]:
            identity=dict(sources=sources,nodes=nodes.tolist(),k=k.tolist(),depths=DEPTHS,beams=BEAMS)
            def calculate():
                print('Band covariance',name,len(nodes),'redshift nodes',flush=True)
                _,one=ksz.Pgg1h(k[0],k[-1],survey,nodes,n=len(k))
                _,two=ksz.Pgg2h(k[0],k[-1],survey,nodes,n=len(k),halo_model_bias=True)
                short=ksz._integrate_supported_short_modes(bins,nodes,one+two,instrument())[0]
                cutoff=edges[:-1]/3
                kl,one=ksz.Pgg1h(1e-3/Mpc,max(cutoff),survey,nodes,n=50)
                bias=getattr(survey,'long_mode_halo_model_bias',False)
                _,two=ksz.Pgg2h(kl[0],kl[-1],survey,nodes,n=50,halo_model_bias=bias)
                _,velocity=ksz.Pgv2h(kl[0],kl[-1],survey,nodes,n=50,halo_model_bias=bias)
                integrand=kl[None,:]**2*velocity**2/(one+two)
                long=simpson(integrand[:,None,:]*(kl[None,:]<cutoff[:,None])[None,:,:],x=kl,axis=2)
                return dict(weight=short*long/H(nodes)[:,None])
            cov=cached(name+'_band_covariance',identity,calculate)
            signals={}; errors={}
            for alpha,profile in [(2.3,'tanh'),(2.3,'top_hat'),(2.0,'tanh')]:
                filename=ROOT/f'QLFmodel/data_files/Nb_tq_4_Me_12.0_C_2_alpha_{alpha:.1f}.csv'
                def signal_calc():
                    print('Band signals',name,alpha,profile,flush=True)
                    model=QLF_model(str(filename),profile_alpha=alpha,bubble_profile=profile)
                    mask=survey.valid_redshift_mask(model.z)
                    zz,kk=np.meshgrid(centers,kc,indexing='ij')
                    fields={}
                    for field,fn in [('one',model.Pge1h),('two',model.Pge2h)]:
                        interp=RegularGridInterpolator((model.z[mask],kc),fn(kc,survey)[mask],bounds_error=True)
                        fields[field]=interp(np.column_stack((zz.ravel(),kk.ravel()))).reshape(zz.shape)
                    coeff=interp1d(model.z,ksz.KSZ_coeff(model),bounds_error=True)(nodes)
                    info=np.array([-survey.fsky/(3*np.pi**2)*np.trapz(cov['weight'][ix]*coeff[ix,None]**2,nodes[ix],axis=0) for ix in indices])
                    assert np.all(info>=0) and np.all(np.isfinite(info))
                    fields['error']=np.full_like(info,np.inf)
                    np.divide(1,np.sqrt(info),out=fields['error'],where=info>0)
                    return fields
                sig=cached(name+f'_signal_{alpha}_{profile}',dict(**identity,data=digest(filename),profile=profile,alpha=alpha),signal_calc)
                # Earlier runs encoded zero-information bins as -inf from
                # signed zero after integrating descending redshift nodes.
                # Both infinities represent the same zero precision.
                sig['error']=np.abs(sig['error'])
                signals[(alpha,profile)]=sig;errors[alpha]=sig['error']
            # Compare the batched quadrature with the unmodified production routine.
            model=QLF_model(str(ROOT/'QLFmodel/data_files/Nb_tq_4_Me_12.0_C_2_alpha_2.3.csv'),profile_alpha=2.3)
            for ibin in (10,27):
                lo,hi=intervals[ibin]
                direct=ksz.Delta_Pge(survey,instrument(),model,lo,hi,nzbins=3,kSmin=k[0],kSmax=k[-1],nkbins=24)
                sig=signals[(2.3,'tanh')]
                np.testing.assert_allclose(sig['error'][ibin],direct[3],rtol=1e-5)
                np.testing.assert_allclose(sig['one'][ibin]+sig['two'][ibin],direct[1]+direct[2],rtol=1e-12)
                report['verification'].append(dict(case=name,z=[lo,hi],max_relative_error=float(np.max(abs(sig['error'][ibin]/direct[3]-1)))))
            tanh=signals[(2.3,'tanh')]; top=signals[(2.3,'top_hat')]
            err=tanh['error'][10:20]; shape=(10,3,8)
            def band(v): return coadd_bandpowers(v.reshape(shape),err.reshape(shape),axis=(0,2))[0]
            def curve(v): return coadd_bandpowers(v,err,axis=0)[0]
            gas=cached_gas_spectra(kc,centers[10:20][::-1],survey)
            result=dict(k=np.sqrt(np.geomspace(.15/Mpc,1.2/Mpc,4)[:-1]*np.geomspace(.15/Mpc,1.2/Mpc,4)[1:]),fine_k=kc)
            for field in ('one','two'):
                result[field]=band(tanh[field][10:20]); result['fine_'+field]=curve(tanh[field][10:20])
                result['gas_'+field]=band(gas[field][::-1]); result['fine_gas_'+field]=curve(gas[field][::-1])
            result['fine_top']=curve(top['one'][10:20]+top['two'][10:20])
            result['delta']=coadd_bandpowers(tanh['one'][10:20].reshape(shape),err.reshape(shape),axis=(0,2))[1]
            np.savez_compressed(OUT/('bands_'+name+'.npz'),**result)
            sweep={}
            for alpha in (2.,2.3):
                sig=signals[(alpha,'tanh')]; p=sig['one']+sig['two']; rows=[];offset=0
                for grid in grids:
                    count=len(grid)-1;shape=(count,3,8)
                    mean,error=coadd_bandpowers(p[offset:offset+count].reshape(shape),sig['error'][offset:offset+count].reshape(shape),axis=(0,2))
                    rows.append(dict(power_mpc3=mean/Mpc**3,error_mpc3=error/Mpc**3));offset+=count
                sweep[str(alpha)]=rows
            report['cases'][name]=sweep
            save(OUT/'bands.json',report)
    report['complete']=True;save(OUT/'bands.json',report)


if __name__=='__main__':
    os.chdir(ROOT);OUT.mkdir(parents=True, exist_ok=True)
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['weights','scan','bands']);a=p.parse_args()
    globals()[a.mode]()
