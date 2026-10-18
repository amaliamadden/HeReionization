"""Draw the selected z_end=2.7 model without rerunning its forecasts."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from analysis.completion_snr import REFERENCE_MASS
from analysis.plotstyle import DEFAULT_GRID


def draw_completion_panel(ax, case_key, report):
    rows=sorted(report['results'],key=lambda r:r['mass_msun'])
    masses=np.array([r['mass_msun'] for r in rows])
    values=np.array([r['snr'][case_key] for r in rows])
    color={'mm_hd':'#2557a7','vro_so':'#8b3b9d'}[case_key]
    survey={'mm_hd':'MegaMapper','vro_so':'VRO'}[case_key]
    cmb={'mm_hd':'CMB-HD','vro_so':'CMB-SO'}[case_key]
    model=report['model']
    grid=np.sort(np.r_[np.linspace(np.log10(masses.min()),np.log10(masses.max()),300),np.log10(REFERENCE_MASS)])
    curve=PchipInterpolator(np.log10(masses),values)
    ax.plot(10**grid,curve(grid),color=color,lw=2.2,
            label=rf'$\bar C={model["C"]}$, $\alpha={model["alpha"]:.4f}$; $z_{{\rm end}}=2.7$')
    point=next(r for r in rows if np.isclose(r['mass_msun'],REFERENCE_MASS,rtol=1e-12))
    ax.plot([REFERENCE_MASS],[point['snr'][case_key]],marker='*',markersize=12,
            color=color,markeredgecolor='black',markeredgewidth=.7,linestyle='none',zorder=5,
            label=r'$M_e=3.5\times10^{12}\,M_\odot$')
    ax.axvspan(1e12,1e13,color='0.92',linewidth=0,zorder=0)
    ax.set(xscale='log',xlim=(masses.min(),masses.max()),xlabel=r'$M_e$ [$M_\odot$]',ylabel='SNR',
           title=rf'{survey} $\times$ {cmb}; $t_q=10^6\,\mathrm{{yr}}$')
    ax.set_xticks(10.**np.arange(10,14))
    ax.grid(which='major',**DEFAULT_GRID)
    ax.legend(loc='upper left',handlelength=1.25,labelspacing=.2,borderpad=.25)
    ax.set_ylim(0,max(curve(grid))*1.4)
    np.testing.assert_allclose(curve(np.log10(REFERENCE_MASS)),point['snr'][case_key],rtol=1e-12)
