"""Conditional, joint fixed-background, and full three-amplitude component scans."""
import json
import shutil
import numpy as np
from analysis.snr_grid import ROOT, digest
from analysis.shared_background_forecast import CASES, HISTORIES, NAMES
from analysis.halo_component_scan import verified_scan_report
from analysis.halo_history_scan import verified_history_report
from analysis.halo_component_snr import split_forecast
from analysis.fisher_gas_forecast import quadrature_weights
from analysis.model_scan_fisher import read_npz, inverse_variance_density
from analysis.halo_component_figures import style, format_axis, COMPONENT_COLORS

OUT = ROOT/'output/three_row_components'
STEMS = {'lifetime': 'SNR_components_three_rows_lifetime', 'history': 'SNR_components_three_rows_history'}


def render(rows, kind):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    style()
    keys = list(range(4,9)) if kind == 'lifetime' else list(HISTORIES)
    families = [sorted([r for r in rows if (r['log10_tq_yr'] if kind == 'lifetime' else (r['alpha'], r['C'])) == k], key=lambda r:r['mass_msun']) for k in keys]
    reference = 0 if kind == 'lifetime' else keys.index((2.3,2))
    x = np.unique(np.r_[np.linspace(10,13,301), [np.log10(r['mass_msun']) for r in rows]])
    plotted = {'mass_msun':10**x}
    fig,axes=plt.subplots(3,3,figsize=(12,10),sharex=True,sharey='col')
    fig.subplots_adjust(left=.15,right=.98,bottom=.08,top=.82,wspace=.24,hspace=.19)
    for j,case in enumerate(CASES):
        ymax=max(r['forecasts'][case]['conditional'][h] for r in rows for h in ('one','two'))
        for i,mode in enumerate(('conditional','joint_fixed','joint_free')):
            ax=axes[i,j];format_axis(ax,ymax)
            for h,color in COMPONENT_COLORS.items():
                curves=[]
                for family in families:
                    mass=np.log10([r['mass_msun'] for r in family]); values=[r['forecasts'][case][mode][h] for r in family]
                    curve=np.interp(x,mass,values)
                    np.testing.assert_allclose(np.interp(mass,x,curve),values,rtol=1e-12)
                    curves.append(curve)
                curves=np.array(curves);plotted[f'{case}_{mode}_{h}']=curves
                ax.fill_between(10**x,curves.min(axis=0),curves.max(axis=0),color=color,alpha=.22,lw=0)
                ax.plot(10**x,curves[reference],color=color,lw=2.3)
                if kind=='lifetime':ax.plot(10**x,curves[2],color=color,lw=2.1,ls='--')
            if i==0:ax.set_title(NAMES[case],pad=12,fontsize=13,fontweight='semibold')
            if i==2:ax.set_xlabel(r'$M_e$ [$M_\odot$]')
            if j==0:ax.set_ylabel('Bubble-amplitude SNR')
    for i,label in enumerate(('Other helium fixed\nBackground fixed','Other helium free\nBackground fixed','Other helium free\nBackground free')):
        p=axes[i,0].get_position();fig.text(.035,(p.y0+p.y1)/2,label,rotation=90,va='center',ha='center',fontsize=12.5,fontweight='semibold')
    handles=[Line2D([],[],color=c,lw=2.3) for c in COMPONENT_COLORS.values()]
    labels=['Bubble 1h','Bubble 2h']
    handles += [Line2D([],[],color='.25',lw=2.3),Patch(facecolor='.6',alpha=.22),Patch(facecolor='.90')]
    labels += [r'$t_q=10^4$ yr' if kind=='lifetime' else r'$\alpha=2.3$, $\bar C=2$', 'Five sampled lifetimes' if kind=='lifetime' else 'Six sampled histories',r'Host masses: $10^{12}$-$10^{13}\,M_\odot$']
    if kind=='lifetime':
        handles.insert(3,Line2D([],[],color='.25',lw=2.1,ls='--'));labels.insert(3,r'$t_q=10^6$ yr')
    fig.suptitle(r'Separate bubble components: '+(r'$\alpha=2.3$, $\bar C=2$' if kind=='lifetime' else r'$t_q=10^4$ yr'),y=.975,fontsize=16)
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.56,.94),ncol=3,frameon=False,fontsize=11.5)
    stem=STEMS[kind]
    fig.savefig(OUT/(stem+'.pdf'));fig.savefig(OUT/(stem+'.png'),dpi=150);plt.close(fig)
    np.savez_compressed(OUT/(stem+'_data.npz'),**plotted)
    shutil.copy2(OUT/(stem+'.pdf'),ROOT/'paper/figures'/(stem+'.pdf'))


def main():
    from core.preamble import H
    from core.surveyclass import VRO, megamapper
    OUT.mkdir(parents=True,exist_ok=True)
    reports={'lifetime':verified_scan_report(),'history':verified_history_report()}
    weights={c:read_npz(ROOT/'output/aso_foregrounds'/f'{c}_weights.npz') for c in CASES}
    gas={c:read_npz(ROOT/'output/aso_foregrounds'/f'{c}_spectra.npz') for c in CASES}
    inputs={}
    for c in CASES:
        for suffix in ('weights','spectra'):
            p=ROOT/'output/aso_foregrounds'/f'{c}_{suffix}.npz';inputs[str(p.relative_to(ROOT))]=digest(p)
    combined=json.loads((ROOT/'output/shared_background/results.json').read_text())
    benchmark=json.loads((ROOT/'output/shared_background/bubble_components.json').read_text())
    results={};checks=0
    for kind,report in reports.items():
        results[kind]=[]
        for row in report['results']:
            path=ROOT/row['component_cache_file'];assert digest(path)==row['component_cache_sha256'];inputs[row['component_cache_file']]=digest(path)
            data=read_npz(path);out={k:row[k] for k in ('log10_tq_yr','mass_msun','alpha','C')};out['forecasts']={}
            matching=next(r for r in combined['results'][kind] if all(r[k]==out[k] for k in out if k!='forecasts'))
            for c in CASES:
                w,g=weights[c],gas[c];parent='vro_aso' if c.startswith('vro') else 'mm_aso'
                np.testing.assert_array_equal(data['z'],w['z']);np.testing.assert_array_equal(data['k_mpc'],g['k_mpc'])
                one,two=data[parent+'_one'],data[parent+'_two'];bg=g['gas_one']+g['gas_two']
                density=inverse_variance_density(data['coefficient'][w['mask']],H(w['z']),(VRO if c.startswith('vro') else megamapper).fsky,w['short'],w['long_hod' if c.startswith('vro') else 'long_external'])
                precision=quadrature_weights(w['z'])[:,None]*density
                free=split_forecast(one,two,bg[...,None],precision)
                design=np.stack([one,two,bg],axis=-1).reshape(-1,3)*np.sqrt(precision.ravel())[:,None]
                F=design.T@design;scale=np.sqrt(np.diag(F));cov=np.linalg.inv(F/scale[:,None]/scale[None,:])/scale[:,None]/scale[None,:]
                joint=1/np.sqrt(np.diag(cov))[:2]
                for i,h in enumerate(('one','two')):
                    np.testing.assert_allclose(joint[i],free['joint_snr'][h],rtol=2e-8)
                    np.testing.assert_allclose(scale[i],row['halo'][c]['conditional_snr'][h],rtol=1e-10)
                    assert joint[i]<=row['halo'][c]['joint_snr'][h]*(1+1e-10)
                np.testing.assert_allclose(free['tied_amplitude_snr'],matching['forecasts'][c]['shared_total'],rtol=1e-10)
                if out['mass_msun']==1e12 and out['log10_tq_yr']==4 and out['alpha']==2.3 and out['C']==2:
                    for i,h in enumerate(('one','two')):np.testing.assert_allclose(joint[i],benchmark['cases'][c]['free_background']['joint_snr'][h],rtol=1e-10)
                out['forecasts'][c]={'conditional':row['halo'][c]['conditional_snr'],'joint_fixed':row['halo'][c]['joint_snr'],'joint_free':dict(zip(('one','two'),joint.tolist()))};checks+=1
            results[kind].append(out)
        render(results[kind],kind);print(kind,len(results[kind]),flush=True)
    for r in results['history']:
        if (r['alpha'],r['C'])==(2.3,2):
            other=next(x for x in results['lifetime'] if x['mass_msun']==r['mass_msun'] and x['log10_tq_yr']==4)
            for c in CASES:
                np.testing.assert_allclose(list(r['forecasts'][c]['joint_free'].values()),list(other['forecasts'][c]['joint_free'].values()),rtol=1e-12)
    report=dict(complete=True,results=results,inputs=inputs,generator='analysis/three_row_components.py',generator_sha256=digest(__file__),checks={'model_survey_fits':checks,'full_fisher_vs_projection_rtol':2e-8,'benchmark_and_tied_checks_rtol':1e-10},files={p.name:digest(p) for stem in STEMS.values() for p in OUT.glob(stem+'*')})
    (OUT/'results.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()
