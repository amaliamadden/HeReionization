"""Plot the alpha=2 example and allowed-history envelope at t_q=1e6 yr."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from forecasts.figures.plotstyle import DEFAULT_GRID


def draw_allowed_tq6_panel(ax, case_key, report, central_report):
    curves=[]
    grid=None
    for history in report['allowed_histories']:
        pair=(history['alpha'],history['C'])
        rows=sorted([r for r in report['results'] if (r['alpha'],r['C'])==pair],key=lambda r:r['mass_msun'])
        masses=np.array([r['mass_msun'] for r in rows])
        values=np.array([r['snr'][case_key] for r in rows])
        if grid is None:grid=np.linspace(np.log10(masses.min()),np.log10(masses.max()),300)
        curve=PchipInterpolator(np.log10(masses),values)(grid)
        curves.append(curve)
    central_rows=sorted(central_report['results'],key=lambda r:r['mass_msun'])
    central=PchipInterpolator(np.log10([r['mass_msun'] for r in central_rows]),
                             [r['snr'][case_key] for r in central_rows])(grid)
    lower=np.min(curves,axis=0);upper=np.max(curves,axis=0)
    assert np.all(lower<=central) and np.all(central<=upper)
    color={'mm_hd':'#2557a7','vro_so':'#8b3b9d'}[case_key]
    survey={'mm_hd':'MegaMapper','vro_so':'VRO'}[case_key]
    cmb={'mm_hd':'CMB-HD','vro_so':'CMB-SO'}[case_key]
    ax.plot(10**grid,central,color=color,lw=2.2,label=r'$\alpha=2$, $\bar C=4.5$')
    ax.fill_between(10**grid,lower,upper,color=color,alpha=.22,linewidth=0,
                    label=r'allowed $(\alpha,\bar C)$')
    ax.axvspan(1e12,1e13,color='0.92',linewidth=0,zorder=0)
    ax.set(xscale='log',xlim=(masses.min(),masses.max()),xlabel=r'$M_e$ [$M_\odot$]',ylabel='SNR',
           title=rf'{survey} $\times$ {cmb}; $t_q=10^6\,\mathrm{{yr}}$')
    ax.set_xticks(10.**np.arange(10,14))
    ax.grid(which='major',**DEFAULT_GRID)
    ax.legend(loc='upper left',handlelength=1.25,labelspacing=.2,borderpad=.25)
    ax.set_ylim(0,max(upper)*1.4)
    assert len(ax.lines)==1 and ax.lines[0].get_marker() in (None,'None','')
