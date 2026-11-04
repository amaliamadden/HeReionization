"""Reweight Fisher-draft spectra with foreground ILC noise and linear RSD.

Run: OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -m forecasts.foreground_forecasts
The shared angular covariance includes linear long-mode RSD for both
surveys, plus VRO photo-z scatter. Validated intrinsic spectra are reused.
"""
import json
import numpy as np
from forecasts.aso_goal_forecasts import ROOT,OUT as BASE,digest,save,source_provenance
from forecasts.aso_photoz_forecasts import OUT as PHOTO,summarize
from core.cmb_foregrounds import instruments,PARAMETERS,DATA
from forecasts.redshift_covariance import covariance,integral
from forecasts.snr_grid import resolve_saved_path

OUT=ROOT/'output/forecasts/aso_foregrounds'
RSD=dict(enabled=True,model='Linear Kaiser RSD on both clustered long galaxy halo terms; near-transverse short modes retain real-space spectra',
         galaxy_bias=dict(vro='HOD beta_g(k,z)',mm='survey.bg(z)'),
         one_halo='Kaiser enhanced after subtracting Poisson shot noise; photo-z smoothing retained',shot_noise='Undamped',angular_order=128)


def read(path):
    with np.load(resolve_saved_path(path)) as f:return {k:f[k] for k in f.files if k!='identity'}


def weights():
    from core import kszfunctions as ksz
    from core.my_units import Mpc,microKelvin
    from core.surveyclass import VRO,megamapper
    from forecasts.aso_goal_forecasts import LinearPowerCache
    ksz.ps=LinearPowerCache(ksz.ps)
    old=json.loads((PHOTO/'results.json').read_text())
    assert old['complete'] and old['sources']==source_provenance()
    for n,h in old['files'].items():assert digest(PHOTO/n)==h
    cmbs=instruments();_,bins,_=ksz._build_short_mode_grid(.01/Mpc,3/Mpc,56,30)
    report=dict(complete=False,sources=source_provenance(),photoz={**old['photoz'],
        'model':'Independent Gaussian radial errors on both galaxy legs; shot noise undamped; local-shell approximation; no outliers or bin migration'},rsd=RSD,
        foregrounds=dict(parameters=PARAMETERS,model='Standard minimum-variance ILC: tSZ, clustered/Poisson CIB, simple radio power law',
                         reference='https://arxiv.org/html/2108.02207#A1'),
        analysis_sha256={str(p.relative_to(ROOT)):digest(p) for p in [DATA,ROOT/'core/cmb_foregrounds.py',ROOT/'forecasts/foreground_forecasts.py',ROOT/'forecasts/photoz_forecast.py',ROOT/'forecasts/redshift_covariance.py']},
        input_report_sha256=digest(PHOTO/'results.json'),cases={},no_foreground_rsd={},no_rsd={},checks={})
    legacy=read(PHOTO/'full_covariance.npz')
    mmcov=read(BASE/'mm_full_covariance.npz')['pgg']
    total=json.loads((ROOT/'output/forecasts/total_snr/results.json').read_text())
    covariances={}
    for name,cmb in cmbs.items():
        print('Full foreground + RSD weights:',name,flush=True)
        if name.startswith('vro'):
            d=read(PHOTO/(name+'_spectra.npz'));w=read(PHOTO/(name+'_weights.npz'))
            tag='vro';survey=VRO;scatter=.03;long=w['long_hod']
        else:
            if name=='mm_aso':d=read(PHOTO/(name+'_spectra.npz'));w=read(PHOTO/(name+'_weights.npz'))
            else:
                d=read(ROOT/total['cases'][name]['spectra_file'])
                path=next(p for p in total['input_sha256'] if p.endswith('-mm_hd.npz'))
                assert digest(ROOT/path)==total['input_sha256'][path];w=read(ROOT/path)
            tag='mm';survey=megamapper;scatter=0.;long=w['long_external']
        if tag not in covariances:
            covariances[tag]=covariance(d['z'],bins,legacy['pgg_short'] if tag=='vro' else mmcov,
                survey,OUT/(tag+'_full_redshift_covariance.npz'),legacy=legacy if tag=='vro' else None)
        cov=covariances[tag]
        joint=integral(d['z'],bins,cov,cmb,scatter=scatter)
        zero=integral(d['z'],bins,cov,cmb,scatter=scatter,rsd=False)
        instrument_joint=integral(d['z'],bins,cov,cmb.instrument,scatter=scatter)
        assert np.all(joint>=zero*(1-1e-10))
        assert np.all(joint<=instrument_joint*(1+1e-10))
        short=np.divide(joint,long,out=np.zeros_like(joint),where=long>0)
        ratio=np.divide(short,w['short'],out=np.ones_like(short),where=w['short']>0)
        assert np.all(short[w['short']==0]==0)
        updated={**d,'weight':d['weight']*ratio}
        base_joint=w['short']*long
        def reweight(value):
            r=np.divide(value,base_joint,out=np.ones_like(value),where=base_joint>0)
            assert np.all(value[base_joint==0]==0)
            return {**d,'weight':d['weight']*r}
        no_rsd=reweight(zero)
        historical=ROOT/'output/forecasts/rsd_comparison/before_rsd/aso_foregrounds'/(name+'_spectra.npz')
        checks={}
        if historical.exists():
            before=read(historical)
            np.testing.assert_allclose(no_rsd['weight'],before['weight'],rtol=1e-7,atol=0)
            active=before['weight']>0
            checks['zero_rsd_max_relative']=float(np.max(abs(no_rsd['weight'][active]/before['weight'][active]-1)))
            for key in d:
                if key!='weight':np.testing.assert_array_equal(updated[key],before[key])
            checks['intrinsic_arrays_unchanged']=True
        if name in ('vro_aso','mm_aso'):
            lower=integral(d['z'],bins,cov,cmb,scatter=scatter,order=64)
            np.testing.assert_allclose(lower,joint,rtol=2e-5,atol=0)
            active=joint>0
            checks['64_vs_128_angular_max_relative']=float(np.max(abs(lower[active]/joint[active]-1)))
        report['checks'][name]=checks
        np.savez_compressed(OUT/(name+'_spectra.npz'),**updated)
        np.savez_compressed(OUT/(name+'_weights.npz'),**{**w,'short':short})
        report['cases'][name]=summarize(updated)
        report['no_foreground_rsd'][name]=summarize(reweight(instrument_joint))
        report['no_rsd'][name]=summarize(no_rsd)
        for scenario,result in report['cases'][name]['forecasts'].items():
            assert result['snr']>=report['no_rsd'][name]['forecasts'][scenario]['snr']*(1-1e-8)
            assert result['snr']<=report['no_foreground_rsd'][name]['forecasts'][scenario]['snr']*(1+1e-8)
        print(name,{s:v['snr'] for s,v in report['cases'][name]['forecasts'].items()},flush=True)
        ell=np.geomspace(cmb.ell_min,cmb.ell_max,400)
        nell,ilc=cmb.noise_and_weights(ell)
        np.testing.assert_allclose(ilc.sum(axis=1),1,rtol=1e-10)
        assert np.all(nell>=cmb.instrument.noise(ell)*(1-1e-10))
        np.savetxt(OUT/(name+'_cmb_noise.csv'),np.column_stack([ell,nell/microKelvin**2,cmb.instrument.noise(ell)/microKelvin**2]),
                   delimiter=',',header='ell,Cl_noise_plus_foreground_uK2,Cl_instrument_only_uK2')
    report['complete']=True
    report['covariance_sha256']={p.name:digest(p) for p in OUT.glob('*_full_redshift_covariance.npz')}
    report['files']={p.name:digest(p) for p in OUT.glob('*.npz') if p.name.endswith(('_spectra.npz','_weights.npz'))}
    save(OUT/'results.json',report)


def bands():
    from core import kszfunctions as ksz
    from core.my_units import Mpc
    from core.preamble import H
    from core.surveyclass import VRO,megamapper
    from QLFmodel.qlf_functions import QLF_model
    from scipy.interpolate import interp1d
    from forecasts.aso_goal_forecasts import instrument,LinearPowerCache
    from core.kszfunctions import coadd_bandpowers
    from core.gasprofile import cached_gas_spectra
    from QLFmodel.bubble_pdf_cache import cached_bubble_extraction
    ksz.ps=LinearPowerCache(ksz.ps)
    r=json.loads((PHOTO/'bands.json').read_text());assert r['sources']==source_provenance()
    grids=[np.array(g) for g in r['subbin_edges']]
    intervals=[(lo,hi) for g in grids for lo,hi in zip(g[:-1],g[1:])]
    nodes=np.unique(np.concatenate([np.linspace(hi,lo,3) for lo,hi in intervals]))[::-1]
    centers=np.array([(lo+hi)/2 for lo,hi in intervals])
    indices=[np.array([np.argmin(abs(nodes-z)) for z in np.linspace(hi,lo,3)]) for lo,hi in intervals]
    k,bins,_=ksz._build_short_mode_grid(.15/Mpc,1.2/Mpc,24,30);kc=np.exp(np.mean(np.log(bins),axis=1))
    # Only the MM short-mode covariance was not retained by the older pipeline.
    mm_path=OUT/'mm_band_pgg.npz'
    if not mm_path.exists():
        print('Computing MegaMapper band covariance',flush=True)
        _,one=ksz.Pgg1h(k[0],k[-1],megamapper,nodes,n=len(k))
        _,two=ksz.Pgg2h(k[0],k[-1],megamapper,nodes,n=len(k),halo_model_bias=True)
        np.savez_compressed(mm_path,pgg=one+two,k=k,z=nodes,sources=json.dumps(source_provenance(),sort_keys=True))
    mm=read(mm_path)
    assert str(mm['sources'])==json.dumps(source_provenance(),sort_keys=True)
    np.testing.assert_array_equal(mm['z'],nodes);np.testing.assert_array_equal(mm['k'],k)
    cmbs=instruments();r['cases']={};r['rsd']=RSD;r['checks']={}
    legacy=read(PHOTO/'band_covariance.npz')
    covariances={}
    for tag,survey,short in [('vro',VRO,legacy['pgg_short']),('mm',megamapper,mm['pgg'])]:
        covariances[tag]=covariance(nodes,bins,short,survey,OUT/(tag+'_band_redshift_covariance.npz'),
                                   legacy=legacy if tag=='vro' else None)
    # Check the new shared spectroscopic path against the saved factorized
    # zero-RSD covariance before applying the foreground/RSD corrections.
    zero=integral(nodes,bins,covariances['mm'],instrument(),rsd=False)
    np.testing.assert_allclose(zero,read(BASE/'mm_aso_band_covariance.npz')['weight']*H(nodes)[:,None],rtol=1e-7,atol=0)
    with cached_bubble_extraction():
        for name,survey in [('vro_aso',VRO),('mm_aso',megamapper),('mm_hd',megamapper)]:
            print('Foreground + RSD bands:',name,flush=True)
            parent='vro_aso' if name.startswith('vro') else 'mm_aso'
            tag='vro' if name.startswith('vro') else 'mm';scatter=.03 if tag=='vro' else 0.
            joint=integral(nodes,bins,covariances[tag],cmbs[name],scatter=scatter)
            lower=integral(nodes,bins,covariances[tag],cmbs[name],scatter=scatter,order=64)
            np.testing.assert_allclose(lower,joint,rtol=2e-5,atol=0)
            active=joint>0
            r['checks'][name]={'64_vs_128_angular_max_relative':float(np.max(abs(lower[active]/joint[active]-1)))}
            observed_covariance=joint/H(nodes)[:,None]
            signals={}
            for alpha,profile in [(2.3,'tanh'),(2.3,'top_hat'),(2.,'tanh')]:
                s=read(BASE/f'{parent}_signal_{alpha}_{profile}.npz')
                model=QLF_model(str(ROOT/f'QLFmodel/data_files/Nb_tq_4_Me_12.0_C_2_alpha_{alpha:.1f}.csv'),profile_alpha=alpha,bubble_profile=profile)
                coeff=interp1d(model.z,ksz.KSZ_coeff(model),bounds_error=True)(nodes)
                info=np.array([-survey.fsky/(3*np.pi**2)*np.trapz(observed_covariance[ix]*coeff[ix,None]**2,nodes[ix],axis=0) for ix in indices])
                assert np.all(info>=0)
                s['error']=np.full_like(info,np.inf);np.divide(1,np.sqrt(info),out=s['error'],where=info>0)
                signals[(alpha,profile)]=s
            tanh=signals[(2.3,'tanh')];top=signals[(2.3,'top_hat')];err=tanh['error'][10:20];shape=(10,3,8)
            def band(v):return coadd_bandpowers(v.reshape(shape),err.reshape(shape),axis=(0,2))[0]
            def curve(v):return coadd_bandpowers(v,err,axis=0)[0]
            gas=cached_gas_spectra(kc,centers[10:20][::-1],survey)
            result=read(BASE/f'bands_{parent}.npz')
            for field in ('one','two'):
                result[field]=band(tanh[field][10:20]);result['fine_'+field]=curve(tanh[field][10:20])
                result['gas_'+field]=band(gas[field][::-1]);result['fine_gas_'+field]=curve(gas[field][::-1])
            result['fine_top']=curve(top['one'][10:20]+top['two'][10:20])
            result['delta']=coadd_bandpowers(tanh['one'][10:20].reshape(shape),err.reshape(shape),axis=(0,2))[1]
            np.savez_compressed(OUT/f'bands_{name}.npz',**result)
            sweep={}
            for alpha in (2.,2.3):
                s=signals[(alpha,'tanh')];p=s['one']+s['two'];rows=[];offset=0
                for g in grids:
                    count=len(g)-1;shape=(count,3,8)
                    mean,error=coadd_bandpowers(p[offset:offset+count].reshape(shape),s['error'][offset:offset+count].reshape(shape),axis=(0,2))
                    rows.append(dict(power_mpc3=mean/Mpc**3,error_mpc3=error/Mpc**3));offset+=count
                sweep[str(alpha)]=rows
            r['cases'][name]=sweep
    r['complete']=True;r['foregrounds']=True
    r['verification']=['Cached intrinsic signals retained; band means and uncertainties recomputed with foreground, photo-z and linear long-mode RSD covariance.',
                       'Shared zero-RSD MegaMapper path reproduces saved factorized covariance to 1e-7; 64/128 angular nodes agree to 2e-5.']
    r['covariance_sha256']={p.name:digest(p) for p in OUT.glob('*_band_redshift_covariance.npz')}
    save(OUT/'bands.json',r)


def scan():
    from core.preamble import H
    from core.surveyclass import VRO,megamapper
    sources=source_provenance()
    ws={n:read(OUT/(n+'_weights.npz')) for n in ('vro_aso','mm_aso','mm_hd','vro_so')}
    for kind in ('grid','fiducial','allowed','rounded'):
        report=json.loads((PHOTO/('scan_'+kind+'.json')).read_text())
        assert report['source_sha256']==sources and report['complete']
        for row in report['results']:
            assert digest(ROOT/row['data_file'])==row['data_sha256']
            raw=read(PHOTO/('model-spectra-'+row['data_sha256'][:24]+'-'+str(row['alpha'])+'.npz'))
            row['snr2_bins']={};row['snr']={}
            for name,w in ws.items():
                survey=VRO if name.startswith('vro') else megamapper
                signal=raw['vro_aso' if name.startswith('vro') else 'mm_aso']
                long=w['long_hod' if name.startswith('vro') else 'long_external']
                common=raw['coefficient'][w['mask'],None]**2/H(w['z'])[:,None]*signal**2
                bins=-survey.fsky/(3*np.pi**2)*np.trapz(common*w['short']*long,w['z'],axis=0)
                row['snr2_bins'][name]=bins;row['snr'][name]=float(np.sqrt(bins.sum()))
        report['foregrounds']=True
        report['rsd']=RSD
        report['sigma_z_over_1pz']['vro_so']=.03
        report['forecast_weights_sha256']={n:digest(OUT/(n+'_weights.npz')) for n in ws}
        report['forecast_report_sha256']=digest(OUT/'results.json');report['driver_sha256']=digest(__file__)
        report['checks']=['Previously validated raw model spectra reused; foreground, photo-z and linear long-mode RSD weights applied at each redshift and k bin.']
        save(OUT/('scan_'+kind+'.json'),report)
    print('All model scans reweighted.',flush=True)


if __name__=='__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    weights();bands();scan()
