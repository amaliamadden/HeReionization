"""Apply the adopted VRO photo-z model to full ASO and bandpower forecasts.

Requires the validated total_snr and aso_goal_forecasts weights/bands.
Run modes weights and bands, then scan (optionally partitioned by host
mass with --partition N --partitions P). After all partitions finish,
scan --assemble-only validates and combines their cached spectra.
Render with python -m forecasts.figures.aso_goal_figures, then build_fisher_draft.
Use OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg.
"""
import argparse
import json
import shutil
import numpy as np
from forecasts.aso_goal_forecasts import ROOT, OUT as BASE, instrument, save, digest, source_provenance
from forecasts.photoz_forecast import joint_mode_integral

OUT=ROOT/'output/forecasts/aso_goal_photoz'
SCATTER=.03


def covariance(z,k,name):
    from core import kszfunctions as ksz
    from core.surveyclass import VRO
    from core.my_units import Mpc
    sources=source_provenance()
    path=OUT/(name+'_covariance.npz')
    identity=json.dumps(dict(sources=sources,z=z.tolist(),k=k.tolist()),sort_keys=True)
    if path.exists():
        with np.load(path) as f:
            if str(f['identity'])==identity:return {key:f[key] for key in f.files if key!='identity'}
    if name=='full':
        with np.load(ROOT/'output/forecasts/advanced_so_comparison/short_covariance.npz') as f:
            assert str(f['source_sha256'])==json.dumps(sources,sort_keys=True)
            np.testing.assert_array_equal(z,f['z']);np.testing.assert_array_equal(k,f['k'])
            short=f['pgg']
    else:
        print('Computing bandpower galaxy covariance',flush=True)
        _,one=ksz.Pgg1h(k[0],k[-1],VRO,z,n=len(k))
        _,two=ksz.Pgg2h(k[0],k[-1],VRO,z,n=len(k),halo_model_bias=True)
        short=one+two
    edges=np.geomspace(k[0],k[-1],57 if name=='full' else 25)
    kl,one=ksz.Pgg1h(.001/Mpc,max(edges[:-1]/3),VRO,z,n=50)
    _,two=ksz.Pgg2h(kl[0],kl[-1],VRO,z,n=50,halo_model_bias=True)
    _,pgv=ksz.Pgv2h(kl[0],kl[-1],VRO,z,n=50,halo_model_bias=True)
    result=dict(pgg_short=short,kl=kl,pgg_long=one+two,pgv=pgv,shot=1/VRO.ng(z))
    np.savez_compressed(path,identity=identity,**result)
    return result


def integral(z,bins,cov,cmb,order=128,scatter=SCATTER):
    from core.preamble import H,chi
    return joint_mode_integral(bins,chi(z),cmb=cmb,sigma_chi=scatter*(1+z)/H(z),angular_order=order,**cov)


def summarize(d):
    from forecasts.total_snr import component_snr
    from forecasts.fisher_gas_forecast import quadrature_weights,SCENARIOS,nuisance_templates,amplitude_forecast
    precision=quadrature_weights(d['z'])[:,None]*d['weight']
    entry=dict(total=component_snr(d['z'],d['weight'],d['gas'],d['helium']),forecasts={},cumulative_snr={},redshift_bin_sensitivity={})
    for s in SCENARIOS:
        t,_=nuisance_templates(d['z'],d['gas_one'],d['gas_two'],s)
        entry['forecasts'][s]=amplitude_forecast(d['helium'],t,precision)
        entry['cumulative_snr'][s]=[amplitude_forecast(d['helium'][:,:j],t[:,:j],precision[:,:j])['snr'] for j in range(1,57)]
        assert np.all(np.diff(entry['cumulative_snr'][s])>=-1e-8)
    for name,edges in [('0.25',np.arange(2,5.01,.25)),('each_redshift_node',np.r_[2.,(d['z'][::-1][:-1]+d['z'][::-1][1:])/2,5.])]:
        t,_=nuisance_templates(d['z'],d['gas_one'],d['gas_two'],'binned_split',edges)
        entry['redshift_bin_sensitivity'][name]=amplitude_forecast(d['helium'],t,precision)
    np.testing.assert_allclose(entry['forecasts']['fixed']['snr'],entry['total']['snr']['helium'],rtol=1e-12)
    return entry


def weights():
    from core import kszfunctions as ksz
    from core.my_units import Mpc,microKelvin,arcmin
    from core.surveyclass import CMB_SO,CMB_experiment
    from forecasts.aso_goal_forecasts import BEAMS
    from forecasts.fisher_gas_forecast import check_inputs
    baseline=json.loads((ROOT/'output/forecasts/total_snr/results.json').read_text());check_inputs(baseline)
    with np.load(BASE/'vro_aso_spectra.npz') as f:d=dict(f)
    with np.load(BASE/'vro_aso_weights.npz') as f:w=dict(f)
    k,bins,_=ksz._build_short_mode_grid(.01/Mpc,3/Mpc,56,30)
    cov=covariance(d['z'],k,'full')
    original=w['short']*w['long_hod']
    zero=integral(d['z'],bins,cov,instrument(),scatter=0)
    np.testing.assert_allclose(zero,original,rtol=1e-7,atol=0)
    report=dict(complete=False,sources=source_provenance(),photoz=dict(sigma_z_over_1pz=SCATTER,
        reference='Hotinli et al. 2023, Table I; Smith et al. 2018, Sec. VI',
        model='Independent Gaussian radial errors on both galaxy legs; shot noise undamped; local-shell approximation; no RSD, outliers, or bin migration'),
        generator_sha256=digest(__file__),photoz_code_sha256=digest(ROOT/'forecasts/photoz_forecast.py'),cases={},checks={})
    cmbs={'vro_aso':instrument(),'vro_so':CMB_SO,'vro_aso_baseline':CMB_experiment(np.array([61,30,5.3,6.6,15,35])*microKelvin*arcmin,np.array(BEAMS)*arcmin)}
    for name,cmb in cmbs.items():
        print('Photo-z full integral',name,flush=True)
        joint=integral(d['z'],bins,cov,cmb)
        if name=='vro_aso':
            lower=integral(d['z'],bins,cov,cmb,order=64)
            np.testing.assert_allclose(joint,lower,rtol=2e-5,atol=0)
            active=joint>0
            report['checks']['64_vs_128_angular_max_relative']=float(np.max(abs(lower[active]/joint[active]-1)))
            assert np.all(joint<=original*(1+1e-7))
        ratio=np.divide(joint,original,out=np.ones_like(joint),where=original>0)
        assert np.all(joint[original==0]==0)
        updated={**d,'weight':d['weight']*ratio}
        np.savez_compressed(OUT/(name+'_spectra.npz'),**updated)
        newshort=np.divide(joint,w['long_hod'],out=np.zeros_like(joint),where=w['long_hod']>0)
        np.savez_compressed(OUT/(name+'_weights.npz'),**{**w,'short':newshort})
        report['cases'][name]=summarize(updated)
        print(name,{s:r['snr'] for s,r in report['cases'][name]['forecasts'].items()},flush=True)
        save(OUT/'results.json',report)
    base=json.loads((BASE/'results.json').read_text());assert base['sources']==source_provenance()
    report['cases']['mm_aso']=base['cases']['mm_aso']
    for name in ['mm_aso_spectra.npz','mm_aso_weights.npz']:shutil.copy2(BASE/name,OUT/name)
    report['complete']=True;report['checks']['zero_scatter_reproduces_original']=True
    report['files']={p.name:digest(p) for p in OUT.glob('*_spectra.npz')}
    report['files'].update({p.name:digest(p) for p in OUT.glob('*_weights.npz')})
    save(OUT/'results.json',report)


def bands():
    from core import kszfunctions as ksz
    from core.my_units import Mpc
    from core.preamble import H
    from core.surveyclass import VRO
    from core.kszfunctions import coadd_bandpowers
    from core.gasprofile import cached_gas_spectra
    r=json.loads((BASE/'bands.json').read_text());assert r['complete'] and r['sources']==source_provenance()
    grids=[np.array(g) for g in r['subbin_edges']]
    intervals=[(lo,hi) for g in grids for lo,hi in zip(g[:-1],g[1:])]
    nodes=np.unique(np.concatenate([np.linspace(hi,lo,3) for lo,hi in intervals]))[::-1]
    centers=np.array([(lo+hi)/2 for lo,hi in intervals])
    indices=[np.array([np.argmin(abs(nodes-z)) for z in np.linspace(hi,lo,3)]) for lo,hi in intervals]
    k,bins,_=ksz._build_short_mode_grid(.15/Mpc,1.2/Mpc,24,30);kc=np.exp(np.mean(np.log(bins),axis=1))
    cov=covariance(nodes,k,'band')
    joint=integral(nodes,bins,cov,instrument());zero=integral(nodes,bins,cov,instrument(),scatter=0)
    with np.load(BASE/'vro_aso_band_covariance.npz') as f:old=f['weight']*H(nodes)[:,None]
    np.testing.assert_allclose(zero,old,rtol=1e-7,atol=0)
    lower=integral(nodes,bins,cov,instrument(),order=64)
    np.testing.assert_allclose(lower,joint,rtol=2e-5,atol=0)
    # Coefficient is model-dependent; compute the same redshift quadrature
    # for each history before forming the ratio of narrow-bin information.
    from QLFmodel.qlf_functions import QLF_model
    from scipy.interpolate import interp1d
    from QLFmodel.bubble_pdf_cache import cached_bubble_extraction
    signals={}
    with cached_bubble_extraction():
        for alpha,profile in [(2.3,'tanh'),(2.3,'top_hat'),(2.,'tanh')]:
            with np.load(BASE/f'vro_aso_signal_{alpha}_{profile}.npz') as f:s={key:f[key] for key in ('one','two','error')}
            model=QLF_model(str(ROOT/f'QLFmodel/data_files/Nb_tq_4_Me_12.0_C_2_alpha_{alpha:.1f}.csv'),profile_alpha=alpha,bubble_profile=profile)
            coeff=interp1d(model.z,ksz.KSZ_coeff(model),bounds_error=True)(nodes)
            info=np.array([-VRO.fsky/(3*np.pi**2)*np.trapz(joint[ix]/H(nodes[ix])[:,None]*coeff[ix,None]**2,nodes[ix],axis=0) for ix in indices])
            s['error']=np.full_like(info,np.inf);np.divide(1,np.sqrt(info),out=s['error'],where=info>0)
            signals[(alpha,profile)]=s
            np.savez_compressed(OUT/f'vro_aso_signal_{alpha}_{profile}.npz',**s)
    tanh=signals[(2.3,'tanh')];top=signals[(2.3,'top_hat')];err=tanh['error'][10:20];shape=(10,3,8)
    def band(v):return coadd_bandpowers(v.reshape(shape),err.reshape(shape),axis=(0,2))[0]
    def curve(v):return coadd_bandpowers(v,err,axis=0)[0]
    gas=cached_gas_spectra(kc,centers[10:20][::-1],VRO)
    with np.load(BASE/'bands_vro_aso.npz') as f:result=dict(f)
    for field in ('one','two'):
        result[field]=band(tanh[field][10:20]);result['fine_'+field]=curve(tanh[field][10:20])
        result['gas_'+field]=band(gas[field][::-1]);result['fine_gas_'+field]=curve(gas[field][::-1])
    result['fine_top']=curve(top['one'][10:20]+top['two'][10:20])
    result['delta']=coadd_bandpowers(tanh['one'][10:20].reshape(shape),err.reshape(shape),axis=(0,2))[1]
    np.savez_compressed(OUT/'bands_vro_aso.npz',**result);shutil.copy2(BASE/'bands_mm_aso.npz',OUT/'bands_mm_aso.npz')
    sweep={}
    for alpha in (2.,2.3):
        s=signals[(alpha,'tanh')];p=s['one']+s['two'];rows=[];offset=0
        for g in grids:
            count=len(g)-1;shape=(count,3,8)
            mean,error=coadd_bandpowers(p[offset:offset+count].reshape(shape),s['error'][offset:offset+count].reshape(shape),axis=(0,2))
            rows.append(dict(power_mpc3=mean/Mpc**3,error_mpc3=error/Mpc**3));offset+=count
        sweep[str(alpha)]=rows
    r['cases']['vro_aso']=sweep;r['photoz_sigma_z_over_1pz']=SCATTER
    r['photoz_verification']='Zero-scatter matches saved band covariance to 1e-7; 64/128 angular nodes agree to 2e-5.'
    save(OUT/'bands.json',r)


if __name__=='__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['weights','bands','scan'])
    p.add_argument('--partition',type=int);p.add_argument('--partitions',type=int,default=1);p.add_argument('--assemble-only',action='store_true');args=p.parse_args()
    if args.mode=='scan':
        from forecasts import aso_goal_forecasts as base
        base.OUT=OUT;base.scan(args.partition,args.partitions,args.assemble_only)
    else:globals()[args.mode]()
