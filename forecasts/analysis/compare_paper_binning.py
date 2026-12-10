"""Compare display binning of Figs. 7–8 using the paper's saved fine forecasts.

Run: MPLBACKEND=Agg python -m forecasts.analysis.compare_paper_binning
Writes diagnostics only; does not change paper figures or forecast inputs.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import interp1d

from core import kszfunctions as ksz
from core.my_units import Mpc
from core.preamble import H
from core.surveyclass import VRO, megamapper, CMB_HD, CMB_experiment, aso_goal_instrument
from forecasts.common.bandpower_utils import redshift_grid
from forecasts.common.io_utils import read_npz
from forecasts.snr.snr_grid import ROOT, digest, resolve_saved_path
from forecasts.survey.redshift_covariance import integral

SAVED = ROOT / 'output/forecasts/simple_noise_forecast/reference'
BASE = ROOT / 'output/forecasts/aso_foregrounds'
OUT = ROOT / 'output/forecasts/binning_comparison'
NAMES = {'vro_aso': 'VRO / ASO', 'mm_hd': 'MegaMapper / CMB-HD', 'mm_aso': 'MegaMapper / ASO'}


def coadd(value, error):
    return tuple(float(x) for x in ksz.coadd_bandpowers(value, error))


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    report = json.loads((SAVED / 'bands.json').read_text())
    previous = json.loads((OUT / 'original_bands.json').read_text())
    old = json.loads((BASE / 'bands.json').read_text())
    for path, expected in report['table_sha256'].items():
        assert digest(ROOT / path) == expected
    grids = [np.asarray(g) for g in report['subbin_edges']]
    _, nodes, centers, indices = redshift_grid(grids)
    _, bins, edges = ksz._build_short_mode_grid(.15 / Mpc, 1.2 / Mpc, 24, 30)
    edges = edges * Mpc
    history = json.loads((ROOT / 'output/forecasts/halo_component_snr/history_scan_results.json').read_text())
    coeff = {}
    for alpha in (2.0, 2.3):
        row = next(r for r in history['results'] if r['alpha'] == alpha and r['C'] == 2 and r['mass_msun'] == 1e12)
        cache = resolve_saved_path(ROOT / row['component_cache_file'])
        assert digest(cache) == row['component_cache_sha256']
        z = np.unique(np.loadtxt(resolve_saved_path(ROOT / row['data_file']), delimiter=',', skiprows=1, usecols=(2,)))[::-1]
        coeff[alpha] = interp1d(z, read_npz(cache)['coefficient'], bounds_error=True)(nodes)
    aso = aso_goal_instrument()
    cmbs = {'vro_aso': CMB_experiment(aso.DeltaT[1:], aso.theta[1:]), 'mm_aso': CMB_experiment(aso.DeltaT[1:], aso.theta[1:]), 'mm_hd': CMB_HD}
    cases = {}
    for case, survey in [('vro_aso', VRO), ('mm_hd', megamapper), ('mm_aso', megamapper)]:
        tag = 'vro' if case.startswith('vro') else 'mm'
        parent = 'vro_aso' if tag == 'vro' else 'mm_aso'
        covpath = BASE / f'{tag}_band_redshift_covariance.npz'
        assert digest(covpath) == old['covariance_sha256'][covpath.name]
        cov = read_npz(covpath)
        cov.pop('identity', None)
        joint = integral(nodes, bins, cov, cmbs[case], scatter=.03 if tag == 'vro' else 0.)
        observed = joint / H(nodes)[:, None]
        errors, signals = {}, {}
        for alpha in (2.0, 2.3):
            info = np.array([-survey.fsky/(3*np.pi**2)*np.trapz(observed[ix]*coeff[alpha][ix, None]**2, nodes[ix], axis=0) for ix in indices])
            assert np.all(np.isfinite(info)) and np.all(info >= 0)
            errors[alpha] = np.divide(1, np.sqrt(info), out=np.full_like(info, np.inf), where=info > 0) / Mpc**3
            data = read_npz(SAVED / f'signal_{parent}_{alpha}_tanh.npz')
            signals[alpha] = (data['one'] + data['two']) / Mpc**3
        # Reproduce the plotted three k bins and redshift sweep before comparisons.
        existing = read_npz(OUT / f'original_bands_{case}.npz')
        for i in range(3):
            y, e = coadd(signals[2.3][10:20, 8*i:8*(i+1)], errors[2.3][10:20, 8*i:8*(i+1)])
            np.testing.assert_allclose([y,e], [(existing['one'][i]+existing['two'][i])/Mpc**3, existing['delta'][i]/Mpc**3], rtol=1e-10)
        for alpha in (2.,2.3):
            for i, (a,b) in enumerate(((0,10),(10,20),(20,28))):
                y,e = coadd(signals[alpha][a:b,8:16], errors[alpha][a:b,8:16])
                row = previous['cases'][case][str(alpha)][i]
                np.testing.assert_allclose([y,e],[row['power_mpc3'][1],row['error_mpc3'][1]],rtol=1e-10)
        out = {'k': {}, 'z': {}}
        for label, groups in {'3': [(0,8),(8,16),(16,24)], '4_equal': [(0,6),(6,12),(12,18),(18,24)], '5_high_split': [(0,6),(6,12),(12,18),(18,21),(21,24)], '5_uneven': [(0,8),(8,12),(12,16),(16,20),(20,24)]}.items():
            rows = []
            for a,b in groups:
                y,e = coadd(signals[2.3][10:20,a:b], errors[2.3][10:20,a:b])
                rows.append({'lo':edges[a], 'hi':edges[b], 'value':y, 'error':e})
            out['k'][label] = rows
        for label, groups in {'current':[(0,10),(10,20),(20,28)], 'half_width':[(0,5),(5,10),(10,15),(15,20),(20,24),(24,28)], 'middle_split':[(0,10),(10,15),(15,20),(20,28)]}.items():
            rows=[]
            for a,b in groups:
                lo = grids[0][0] if a == 0 else (centers[a-1]+centers[a])/2
                hi = grids[-1][-1] if b == len(centers) else (centers[b-1]+centers[b])/2
                values = {}
                for alpha in (2.,2.3):
                    y,e=coadd(signals[alpha][a:b,8:16], errors[alpha][a:b,8:16])
                    values[str(alpha)]={'value':y,'error':e}
                rows.append({'lo':lo, 'hi':hi, **values})
            out['z'][label]=rows
        cases[case]=out
        print('Computed and validated',case,flush=True)
    (OUT/'comparison.json').write_text(json.dumps({'cases':cases, 'k_unit':'Mpc^-1', 'power_unit':'Mpc^3'},indent=2)+'\n')
    plot(cases)


def plot(cases):
    plt.rcParams.update({'font.size': 9, 'pdf.fonttype':42})
    fig,axs=plt.subplots(3,3,figsize=(12,8),sharex=True,sharey='row',layout='constrained')
    for row,case in enumerate(NAMES):
        for col,n in enumerate(('3','4_equal','5_uneven')):
            ax=axs[row,col]; bands=cases[case]['k'][n]
            for b in bands:
                x=np.sqrt(b['lo']*b['hi'])
                ax.errorbar(x,b['value'],xerr=[[x-b['lo']],[b['hi']-x]],yerr=b['error'],fmt='o',color='#245bb0',capsize=2)
            ax.axhline(0,color='.6',lw=.7); ax.set_xscale('log');ax.set_xlim(.13,1.35);ax.set_xticks([.15,.3,.6,1.2], labels=['0.15','0.3','0.6','1.2']);ax.grid(alpha=.2)
            if row==0: ax.set_title({'3':'Current 3 bands', '4_equal':'4 equal log bands', '5_uneven':'5 uneven bands'}[n])
            if col==0: ax.set_ylabel(NAMES[case]+'\n'+r'$P_{ge}^{\rm reion}$ [Mpc$^3$]')
            if row==2: ax.set_xlabel(r'$k$ [Mpc$^{-1}$]')
    fig.savefig(OUT/'figure7_binning_comparison.pdf');fig.savefig(OUT/'figure7_binning_comparison.png',dpi=170);plt.close(fig)
    fig,axs=plt.subplots(3,3,figsize=(12,8),sharex=True,sharey='row',layout='constrained')
    for row,case in enumerate(NAMES):
        for col,label in enumerate(('current','middle_split','half_width')):
            ax=axs[row,col]
            for alpha,color,shift in [('2.3','#245bb0',-.025),('2.0','#c96714',.025)]:
                for b in cases[case]['z'][label]:
                    x=(b['lo']+b['hi'])/2
                    ax.errorbar(x+shift,b[alpha]['value'],xerr=[[x+shift-b['lo']],[b['hi']-x-shift]],yerr=b[alpha]['error'],fmt='o',color=color,capsize=2)
            ax.axhline(0,color='.6',lw=.7);ax.grid(alpha=.2)
            if row==0: ax.set_title({'current':'Current 3 bins','middle_split':'Split middle-z bin','half_width':'Six bins'}[label])
            if col==0: ax.set_ylabel(NAMES[case]+'\n'+r'$P_{ge}^{\rm reion}$ [Mpc$^3$]')
            if row==2: ax.set_xlabel('Redshift z')
    fig.suptitle(r'$0.3<k<0.6$ Mpc$^{-1}$; blue: $\alpha=2.3$, orange: $\alpha=2.0$')
    fig.savefig(OUT/'figure8_binning_comparison.pdf');fig.savefig(OUT/'figure8_binning_comparison.png',dpi=170);plt.close(fig)


if __name__=='__main__':
    run()
