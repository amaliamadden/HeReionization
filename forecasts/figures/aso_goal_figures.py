"""Render the ASO goal figures from the saved, validated numerical forecasts."""
import json
import os
import shutil
import numpy as np
from forecasts.survey.aso_goal_forecasts import ROOT, digest, save
from forecasts.survey.aso_photoz_forecasts import OUT

FIG = OUT/'figures'
FOREGROUNDS = False
NAMES = {'vro_aso':'VRO / ASO','mm_aso':'MegaMapper / ASO','mm_hd':'MegaMapper / CMB-HD'}


def finish(fig,name):
    import matplotlib.pyplot as plt
    if FOREGROUNDS:name=name.replace('.pdf','_fg.pdf')
    fig.savefig(FIG/name)
    fig.savefig(FIG/name.replace('.pdf','.png'),dpi=160)
    plt.close(fig)


def pge():
    import matplotlib.pyplot as plt
    from core.my_units import Mpc
    n=json.loads((ROOT/'test_notebooks/paper figures.ipynb').read_text())
    ns={'PGE_FIDUCIAL_ALPHA':2.3,'PGE_Z_ALPHA_VALUES':[2.,2.3]}
    for i in (0,1,2,20,22,25): exec(compile(''.join(n['cells'][i]['source']),f'notebook:{i}','exec'),ns)
    ns['output_folder']=str(FIG)
    r=json.loads((OUT/'bands.json').read_text());assert r['complete']
    # Retain the established figure renderer, but save previews as well.
    original=ns['save_paper_figure']
    def save_preview(fig,path,**kw):
        filename=str(path)
        is_scale_plot=any(prefix in filename for prefix in ('pge_reion_', 'pge_gas_', '_combined'))
        if 'vro_aso' in filename and is_scale_plot and 'display_scale_edges_mpc' in r:
            from matplotlib.ticker import FixedLocator, LogFormatterSciNotation
            ax=fig.axes[0]
            ax.set_xticks([.2,.3,.4,.6,.8,1.0], labels=['0.2','0.3','0.4','0.6','0.8','1.0'])
            if '_combined' in filename:
                ax.yaxis.set_major_locator(FixedLocator([50,100,200,400]))
                ax.yaxis.set_major_formatter(LogFormatterSciNotation(
                    labelOnlyBase=False, minor_thresholds=(np.inf, np.inf)))
            fig.tight_layout(pad=.3)
        if 'vro_aso' in filename and 'display_scale_edges_mpc' not in r:
            right=any(prefix in str(path) for prefix in ('pge_z_','pge_reion_'))
            fig.axes[0].text(.97 if right else .03,.03,r'$\sigma_z=0.03(1+z)$',transform=fig.axes[0].transAxes,
                va='bottom',ha='right' if right else 'left',fontsize=15,bbox=dict(facecolor='white',edgecolor='none',alpha=.85,pad=2))
        if os.path.basename(filename).startswith('pge_z_'):
            # Automatic ticks depend on the axis width, which varies with the
            # y labels; fix them so every redshift panel has the same x axis.
            fig.axes[0].set_xticks(np.arange(2.,5.01,.5))
        original(fig,path,**kw);fig.savefig(str(path).replace('.pdf','.png'),dpi=150)
    ns['save_paper_figure']=save_preview
    original_plot=ns['plot_Pge_errorbar']
    def plot_with_display_edges(*args, **kwargs):
        if 'display_scale_edges_mpc' in r:
            kwargs['x_edges']=np.asarray(r['display_scale_edges_mpc'])/Mpc
        return original_plot(*args, **kwargs)
    ns['plot_Pge_errorbar']=plot_with_display_edges
    for name in (('vro_aso','mm_aso','mm_hd') if FOREGROUNDS else ('vro_aso','mm_aso')):
        tag=name+('_goal' if name!='mm_hd' else '')+('_fg' if FOREGROUNDS else '')
        case=dict(title=NAMES[name],reion_filename=f'pge_reion_{tag}.pdf',
                  gal_filename=f'pge_gas_{tag}.pdf',combined_filename=f'pge_{tag}_combined.pdf')
        with np.load(OUT/f'bands_{name}.npz') as f: d=dict(f)
        ns['PGE_NKBINS'] = len(d['k'])
        ns['plot_pge_case'](case,d);plt.close('all')
        series=[]
        for alpha in (2.,2.3):
            rows=r['cases'][name][str(alpha)]
            if 'display_redshift_edges' in r:
                edges=np.asarray(r['display_redshift_edges'])
                z=(edges[:-1]+edges[1:])/2
                xerr=np.diff(edges)/2
                power=[x['power_mpc3'] for x in rows]
                error=[x['error_mpc3'] for x in rows]
            else:
                z=np.array([2.6,3.6,4.55]);xerr=np.array([.5,.5,.45])
                power=[x['power_mpc3'][1] for x in rows]
                error=[x['error_mpc3'][1] for x in rows]
            series.append(dict(z=z,y=np.array(power)*Mpc**3,
                yerr=np.array(error)*Mpc**3,xerr=xerr,
                label=fr'$\alpha={alpha}$',color=ns['xgfs'][2 if alpha==2. else 0],linestyle='--' if alpha==2. else '-',xoffset=.04 if alpha==2. else 0))
        ns['plot_Pge_vs_z'](series,str(FIG),f'pge_z_{tag}.pdf',xlim=(2,5.1),ylim=None,
                            legend_title=r'$0.3<k<0.6\ \mathrm{Mpc}^{-1}$')
        plt.close('all')


def fisher():
    import matplotlib.pyplot as plt
    from forecasts.analysis.fisher_gas_forecast import SCENARIOS
    r=json.loads((OUT/'results.json').read_text());assert r['complete']
    old=json.loads((ROOT/'output/forecasts/fisher_forecast/results.json').read_text())
    cases={'mm_hd':old['cases']['mm_hd'],**r['cases']}
    plt.rcParams.update({'font.size':9,'axes.labelsize':9,'axes.titlesize':9,'legend.fontsize':9,'xtick.labelsize':9,'ytick.labelsize':9})
    fig,axes=plt.subplots(1,3,figsize=(7.05,3.6),sharex=True,sharey=True)
    styles=[('#222222','-'),('#386cb0','-'),('#d07822','-'),('#386cb0','--'),('#d07822','--')]
    labels=['Gas fixed','One amplitude, shared in z','1h and 2h, shared in z','One amplitude per z bin','1h and 2h per z bin']
    for ax,name in zip(axes,['mm_hd','vro_aso','mm_aso']):
        for scenario,label,(color,ls) in zip(SCENARIOS,labels,styles):
            ax.plot(np.geomspace(.01,3,57)[1:],cases[name]['cumulative_snr'][scenario],color=color,ls=ls,lw=1.5,label=label)
        ax.set(xscale='log',xlim=(.01,3),ylim=(0,12),xlabel=r'Maximum $k_S$ [Mpc$^{-1}$]',title=NAMES[name])
        ax.grid(alpha=.22)
        if name=='vro_aso':
            ax.text(.04,.94,r'$\sigma_z=0.03(1+z)$',transform=ax.transAxes,va='top',fontsize=8)
    axes[0].set_ylabel(r'Cumulative $1/\sigma(A_{\rm He})$')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,.005))
    fig.tight_layout(rect=(0,.23,1,1));finish(fig,'fisher_aso_goal.pdf')


def scan():
    import matplotlib.pyplot as plt
    from scipy.interpolate import PchipInterpolator
    reports={n:json.loads((OUT/('scan_'+n+'.json')).read_text()) for n in ['grid','fiducial','allowed','rounded']}
    old={n:json.loads((ROOT/('output/forecasts/'+p+'/results.json')).read_text()) for n,p in [('fiducial','fiducial_snr'),('allowed','allowed_tq6_snr'),('rounded','rounded_fiducial_snr')]}
    old['grid']=json.loads((ROOT/'output/forecasts/snr_grid_current.json').read_text())
    colors={'mm_hd':'#2557a7','vro_aso':'#8b3b9d','mm_aso':'#258779'}
    def rows(kind,case,**params):
        report=old if case=='mm_hd' and not FOREGROUNDS else reports
        return sorted([r for r in report[kind]['results'] if all(r[k]==v for k,v in params.items())],key=lambda r:r['mass_msun'])
    def curve(rs,case,x):
        return PchipInterpolator(np.log10([r['mass_msun'] for r in rs]),[r['snr'][case] for r in rs])(x)
    x=np.linspace(10,13,300)
    def draw(ax,case,kind):
        color=colors[case]
        if kind=='lifetime':
            curves=[curve(rows('grid',case,log10_tq_yr=t,C=2,alpha=2.3),case,x) for t in range(4,9)]
            ax.plot(10**x,curves[0],color=color,lw=2,label=r'$t_q=10^4\,\mathrm{yr}$')
            ax.fill_between(10**x,np.min(curves,axis=0),np.max(curves,axis=0),color=color,alpha=.22,lw=0,label=r'$10^4\!\leq t_q/\mathrm{yr}\leq10^8$')
            rs=sorted(rows('grid',case,log10_tq_yr=6,C=2,alpha=2.3)+rows('fiducial',case,log10_tq_yr=6),key=lambda r:r['mass_msun'])
            ax.plot(10**x,curve(rs,case,x),color=color,ls='--',lw=2,label=r'$t_q=10^6\,\mathrm{yr}$')
            subtitle=r'$\alpha=2.3$, $\bar C=2$'
        else:
            curves=[curve(rows('allowed',case,alpha=a,C=c),case,x) for a,c in [(2.,2),(2.,3),(2.,4),(2.,5),(2.3,1),(2.3,2)]]
            central=curve(rows('rounded',case),case,x)
            assert np.all(central>=np.min(curves,axis=0)) and np.all(central<=np.max(curves,axis=0))
            ax.plot(10**x,central,color=color,lw=2,label=r'$\alpha=2$, $\bar C=4.5$')
            ax.fill_between(10**x,np.min(curves,axis=0),np.max(curves,axis=0),color=color,alpha=.22,lw=0,label=r'allowed $(\alpha,\bar C)$')
            subtitle=r'$t_q=10^6\,\mathrm{yr}$'
        ax.axvspan(1e12,1e13,color='.92',lw=0,zorder=0)
        ax.set(xscale='log',xlim=(1e10,1e13),ylim=(0,max(np.max(curves)*1.45,.1)),xlabel=r'$M_e$ [$M_\odot$]',ylabel='SNR',title=NAMES[case]+'; '+subtitle)
        ax.set_xticks(10.**np.arange(10,14));ax.grid(alpha=.25);ax.legend(loc='upper left',framealpha=.95,handlelength=1.2,labelspacing=.2)
        if case=='vro_aso':ax.text(.97,.94,r'$\sigma_z=0.03(1+z)$',transform=ax.transAxes,ha='right',va='top',fontsize=13)
    plt.rcParams.update({'font.size':15.3,'axes.labelsize':15.3,'axes.titlesize':15.3,'legend.fontsize':15.3,'xtick.labelsize':15.3,'ytick.labelsize':15.3})
    fig,axes=plt.subplots(2,2,figsize=(12,9))
    for j,case in enumerate(['mm_hd','vro_aso']):
        for i,kind in enumerate(['lifetime','history']):draw(axes[i,j],case,kind)
    fig.tight_layout();finish(fig,'SNR_aso_goal.pdf')
    fig,axes=plt.subplots(1,2,figsize=(12,4.8))
    for ax,kind in zip(axes,['lifetime','history']):draw(ax,'mm_aso',kind)
    fig.tight_layout();finish(fig,'SNR_mm_aso_goal.pdf')


def main():
    os.chdir(ROOT);FIG.mkdir(parents=True, exist_ok=True)
    pge();fisher();scan()
    for p in FIG.glob('*.pdf'): shutil.copy2(p,ROOT/'paper/figures'/p.name)
    save(OUT/'figure_manifest.json',dict(generator=digest(__file__),outputs={p.name:digest(p) for p in FIG.glob('*.pdf')},
        inputs={p.name:digest(p) for p in OUT.glob('*.json') if p.name!='figure_manifest.json'},
        band_inputs={p.name:digest(p) for p in OUT.glob('bands_*.npz')},
        source_sha256={str(p.relative_to(ROOT)):digest(p) for p in [ROOT/'test_notebooks/paper figures.ipynb',ROOT/'forecasts/figures/plotstyle.py',ROOT/'forecasts/survey/photoz_forecast.py',ROOT/'forecasts/survey/aso_photoz_forecasts.py']}))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--foregrounds',action='store_true')
    FOREGROUNDS=parser.parse_args().foregrounds
    if FOREGROUNDS:
        from forecasts.survey.foreground_forecasts import OUT
        FIG=OUT/'figures'
    main()
