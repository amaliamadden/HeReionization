"""Add the two estimated helium corrections and reuse the paper's Fisher weights.

An additive diagnostic, not a complete first-order clustered forecast. Missing
clustered product shot covariance and retuning of the Poisson product remain.
The ordinary gas, CMB/galaxy noise, optical depth and photo-z assumptions stay
at the baseline values. No manuscript or production forecast is overwritten.
"""
from pathlib import Path
import hashlib
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MPLCONFIGDIR', '/tmp/he-combined-mpl')

import numpy as np
from scipy.interpolate import CubicSpline

OUT = ROOT/'output/combined_corrections_snr'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def z_weights(z):
    assert np.all(np.diff(z) < 0)
    return np.r_[(z[0]-z[1])/2, (z[:-2]-z[2:])/2, (z[-2]-z[-1])/2]


def projected_norm(signal, templates, weight):
    keep = weight > 0
    y = signal[keep]*np.sqrt(weight[keep])
    if templates is None:
        return float(y@y)
    design = templates[keep]*np.sqrt(weight[keep, None])
    scale = np.linalg.norm(design, axis=0)
    design = design[:, scale > 0]/scale[scale > 0]
    u, s, _ = np.linalg.svd(design, full_matrices=False)
    u = u[:, s > s[0]*1e-12]
    residual = y-u@(u.T@y)
    assert residual@residual <= y@y*(1+1e-12)
    return float(residual@residual)


def summarize(data):
    z, k = data['z'], data['k_mpc']
    zw = z_weights(z)
    out = {}
    for case in ['mm_hd', 'vro_so']:
        base = data[case+'_baseline']
        w = data[case+'_weight']
        gas = data[case+'_gas']
        mix = data[case+'_mixed_fixed_mean']
        rows=[]
        for ir,radius in enumerate(data['radii_mpc']):
            prod=data[case+'_product'][ir]
            signals={'baseline':base, 'product_only':base+prod,
                     'mixed_only':base+mix,'both':base+prod+mix,
                     'both_fixed_bubbles':base+prod+data[case+'_mixed_fixed_bubbles']}
            estimates={}
            for name,signal in signals.items():
                estimates[name]={}
                for nuisance in ['fixed_gas','gas_amplitude_per_z','matter_plus_constant_per_z']:
                    values=[]
                    for i in range(len(z)):
                        templates=None
                        if nuisance=='gas_amplitude_per_z': templates=gas[ir,i,:,None]
                        if nuisance=='matter_plus_constant_per_z':
                            templates=np.column_stack((data['matter'][i],np.ones(len(k))))
                        values.append(projected_norm(signal[i],templates,w[i]))
                    estimates[name][nuisance]=float(np.sqrt(zw@values))
                estimates[name]['snr2_by_z']=(zw*np.sum(w*signal**2,axis=1)).tolist()
            rows.append(dict(Rd_mpc=float(radius),estimates=estimates))
        out[case]=rows
    return out


def main():
    from QLFmodel.qlf_functions import QLF_model
    from core.my_units import Mpc
    from core.surveyclass import megamapper,VRO
    from analysis.bubble_pdf_cache import cached_bubble_extraction
    from analysis.mixed_clustering_poisson_check import snapshot as mixed_snapshot
    from analysis.ionization_density_product_check import snapshot as product_snapshot
    OUT.mkdir(parents=True,exist_ok=True)
    report=json.loads((ROOT/'output/total_snr/results.json').read_text())
    for source,sha in report['source_sha256'].items():
        assert digest(ROOT/source)==sha, source
    source=ROOT/report['model']['data_file']
    data={}
    for case in ['mm_hd','vro_so']:
        path=ROOT/report['cases'][case]['spectra_file']
        assert digest(path)==report['cases'][case]['spectra_sha256']
        saved=dict(np.load(path))
        if not data:
            data.update(z=saved['z'],k_mpc=saved['k_mpc'],radii_mpc=saved['radii_mpc'])
        else:
            np.testing.assert_array_equal(data['z'],saved['z'])
            np.testing.assert_array_equal(data['k_mpc'],saved['k_mpc'])
        for name,key,factor in [('baseline','helium',1/Mpc**3),('gas','gas',1/Mpc**3),
                                ('weight','weight',Mpc**6)]:
            data[case+'_'+name]=saved[key]*factor
        actual=np.sqrt(z_weights(data['z'])@np.sum(data[case+'_weight']*data[case+'_baseline']**2,axis=1))
        np.testing.assert_allclose(actual,report['cases'][case]['snr']['helium'],rtol=1e-12)
        print('Baseline',case,actual,flush=True)
    z,k=data['z'],data['k_mpc']
    for case in ['mm_hd','vro_so']:
        data[case+'_product']=np.zeros((3,len(z),len(k)))
        for name in ['mixed_fixed_mean','mixed_fixed_bubbles','mixed_explicit']:
            data[case+'_'+name]=np.zeros((len(z),len(k)))
    for key in ['sigma_A_squared','log_volume_shift','poisson_x','target_x','normalization_ratio']:
        data[key]=np.zeros(len(z))
    data['completed']=np.zeros(len(z),dtype=bool)
    data['matter']=np.zeros((len(z),len(k)))
    with cached_bubble_extraction():
        model=QLF_model(str(source),bubble_profile='tanh',profile_alpha=2.3)
    indices=[int(np.argmin(abs(model.z-v))) for v in z]
    np.testing.assert_allclose(model.z[indices],z,rtol=0,atol=1e-12)
    p,pk=model.ps.lin_spec(z,1e-5/Mpc,5/Mpc,n=2048)
    p,pk=p*Mpc,pk/Mpc**3
    for i,iz in enumerate(indices):
        spline=CubicSpline(np.log(p),np.log(pk[i]))
        data['matter'][i]=np.exp(spline(np.log(k)))
        data['target_x'][i]=model.x_HeIII[iz]
        if model.x_HeIII[iz] >= 1:
            data['poisson_x'][i]=1
            data['normalization_ratio'][i]=1
            data['completed'][i]=True
            continue
        print('Snapshot',i,float(z[i]),flush=True)
        mixed=mixed_snapshot(model,iz,k,spline,qmax=5,refine=1)
        data['sigma_A_squared'][i]=mixed['sigma_A_squared'][-1]
        data['log_volume_shift'][i]=mixed['fixed_mean_log_volume_shift'][-1]
        data['poisson_x'][i]=mixed['poisson_x']
        # Put diagnostics in the production mean-history normalization.
        Qp=1-mixed['poisson_x']; Qg=1-model.x_HeIII[iz]
        ratio=Qg/Qp*(1-model.eps*Qp)/(1-model.eps*Qg)
        data['normalization_ratio'][i]=ratio
        for case,key,survey in [('mm_hd','mm',megamapper),('vro_so','vro',VRO)]:
            values=mixed['surveys'][key]
            for target,origin in [('mixed_fixed_mean','fixed_mean_total_by_cut'),
                                  ('mixed_fixed_bubbles','fixed_bubbles_total_by_cut'),
                                  ('mixed_explicit','mixed_by_cut')]:
                data[case+'_'+target][i]=ratio*np.array(values[origin][-1])
            product=product_snapshot(model,float(z[i]),survey=survey,k_mpc=k,
                                    linear_power=lambda kk:np.exp(spline(np.log(kk))))
            np.testing.assert_allclose(product['x_poisson'],mixed['poisson_x'],atol=1e-12)
            for ir,variant in enumerate(product['variants']):
                data[case+'_product'][ir,i]=ratio*np.array(variant['combined_correction_mpc3'])
            # Native retained power has a slightly different 2h covering-depth
            # normalization; preserve the actual saved production signal.
        data['completed'][i]=True
        np.savez_compressed(OUT/'spectra.npz',**data)
        print('sigmaA2',data['sigma_A_squared'][i],flush=True)
    assert np.all(data['completed'])
    np.savez_compressed(OUT/'spectra.npz',**data)
    results=dict(scope=__doc__,model=report['model'],z_range=[2.,5.],k_range=[.01,3.],
                 source_report='output/total_snr/results.json',
                 source_report_sha256=digest(ROOT/'output/total_snr/results.json'),
                 script_sha256={str(p.relative_to(ROOT)):digest(p) for p in
                   [Path(__file__).resolve(),ROOT/'analysis/mixed_clustering_poisson_check.py',
                    ROOT/'analysis/ionization_density_product_check.py']},
                 cases=summarize(data),
                 assumptions=['Additive diagnostics, not a complete first-order result.',
                 'Mixed correction holds baseline volume-mean history using uniform volume retuning.',
                 'Product term is exact Poisson plus conditional-mean response, evaluated at original bubbles.',
                 'Clustered product shot covariance and retuning of product term remain absent.',
                 'Original Fisher weights unchanged; photo-z errors remain omitted.',
                 'Nuisance fits free separate parameters in each redshift slice.'])
    (OUT/'results.json').write_text(json.dumps(results,indent=2)+'\n')
    for case,rows in results['cases'].items():
        for row in rows:
            print(case,row['Rd_mpc'],{key:value['fixed_gas'] for key,value in row['estimates'].items()},flush=True)


if __name__=='__main__':
    main()
