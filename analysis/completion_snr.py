"""Forecast a t_q=1e6 yr, C=3 example completing HeIII reionization at z=2.7.

Solve for the quasar spectral index using the production ionization history,
then independently check the completion redshift with a refined ODE solve.
All bubble tables and spectra use that same unrounded alpha. This result is
separate from the optimistic grid and does not change its model choices.
Run: OMP_NUM_THREADS=2 MPLBACKEND=Agg python -m analysis.completion_snr
"""
import json
import time
import numpy as np
from analysis.snr_grid import ROOT, digest, source_provenance, source_key, save_json, LinearPowerCache

OUT = ROOT / 'output/completion_snr'
RESULTS = OUT / 'results.json'
CLUMPING = 3
TARGET_Z = 2.7
LIFETIME_YR = 1e6
REFERENCE_MASS = 3.5e12


def select_model():
    from scipy.optimize import brentq
    from scipy.integrate import solve_ivp
    from QLFmodel.qlf_functions import get_x_HeIII_history, ion_rate
    from analysis.optimistic_scan import completion_redshift
    alpha = brentq(lambda a: float(get_x_HeIII_history(a)((CLUMPING, TARGET_Z))) - 1,
                   2., 2.3, xtol=1e-10)
    def completed(z, x):
        return x[0] - 1
    completed.terminal = True
    solution = solve_ivp(lambda z, x: ion_rate(z, x, CLUMPING, alpha),
                         (6., 2.), [0.], rtol=1e-8, atol=1e-10,
                         max_step=.01, events=completed)
    refined = float(solution.t_events[0][0])
    assert abs(refined-TARGET_Z) < 2e-3
    return dict(alpha=alpha, C=CLUMPING, lifetime_yr=LIFETIME_YR,
                target_completion_redshift=TARGET_Z,
                completion_redshift=completion_redshift(alpha, CLUMPING),
                refined_ode_completion_redshift=refined,
                definition='First crossing of uncapped x_HeIII=1; cap at unity thereafter.',
                selection='Fix C=3 and solve for alpha. Completion does not depend on lifetime or host mass in this history model.')


def load_results():
    """Refuse stale numerical inputs when rendering the selected example."""
    report = json.loads(RESULTS.read_text())
    if not report.get('complete'):
        raise ValueError('Completion-model forecasts are not complete')
    if source_provenance() != report['source_sha256']:
        raise ValueError('Completion-model forecasts have stale scientific inputs')
    for row in report['results']:
        assert digest(ROOT/row['data_file']) == row['data_sha256']
        for case in ('mm_hd', 'vro_so'):
            np.testing.assert_allclose(np.sqrt(np.sum(row['snr2_bins'][case])), row['snr'][case], rtol=1e-12)
    return report


def main():
    from QLFmodel.qlf_functions import write_N_M_V_file, QLF_model
    from core.surveyclass import VRO, megamapper, CMB_SO, CMB_HD
    from core.my_units import Mpc, MSolar, Year
    import core.kszfunctions as ksz
    from core.camb_wrapper import Power_Spectra
    from analysis.survey_bias_comparison import survey_weights, factored_snr
    from analysis.bubble_pdf_cache import cached_bubble_extraction
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'tables').mkdir(exist_ok=True)
    sources = source_provenance()
    signature = source_key(sources)
    model_spec = select_model()
    alpha = model_spec['alpha']
    # Preserve the paper's actual mass samples, including 5e12 at label 12.5.
    grid = json.loads((ROOT/'output/rubin_uv_lf_update/before/output/snr_grid_current.json').read_text())
    masses = sorted({float(r['mass_msun']) for r in grid['results']} | {REFERENCE_MASS})
    z = np.linspace(5.9, 2., 50)
    report = dict(complete=False, model=model_spec, source_sha256=sources,
                  generator='analysis/completion_snr.py', generator_sha256=digest(__file__),
                  source_signature=signature, survey_support=[2.,5.], nbins=56,
                  photoz_and_rsd='omitted', ordinary_gas='held fixed',
                  bias='VRO HOD on all scales; MegaMapper external long-mode bias', results=[])
    started = time.monotonic()
    print('Selected model:', model_spec, flush=True)
    ksz.ps = LinearPowerCache(ksz.ps)
    linear = LinearPowerCache(Power_Spectra())
    cases = {'mm_hd': (megamapper, CMB_HD), 'vro_so': (VRO, CMB_SO)}
    weights = {}
    for case, (survey, cmb) in cases.items():
        path = OUT/f'weights-{signature}-{case}.npz'
        if path.exists():
            with np.load(path) as d:
                weights[case] = dict(z=d['z'], mask=d['mask'], kmean=d['kmean'],
                    short={'cmb':d['short']}, long={'external_bg':d['long_external'], 'hod_beta_g':d['long_hod']})
        else:
            print('Computing weights', case, flush=True)
            w = survey_weights(survey, z, {'cmb':cmb}, 56)
            weights[case] = w
            np.savez_compressed(path, z=w['z'], mask=w['mask'], kmean=w['kmean'],
                short=w['short']['cmb'], long_external=w['long']['external_bg'], long_hod=w['long']['hod_beta_g'])
    with cached_bubble_extraction():
        for mass in masses:
            name = f'Nb_tq_6_Me_{mass:.8g}_C_3_alpha_{alpha:.12f}.csv'
            filename = OUT/'tables'/name
            metadata = filename.with_suffix('.json')
            table_signature = dict(source_signature=signature,alpha=alpha,C=CLUMPING,lifetime_yr=LIFETIME_YR,mass_msun=mass)
            if not (filename.exists() and metadata.exists() and json.loads(metadata.read_text()).get('parameters')==table_signature and json.loads(metadata.read_text()).get('sha256')==digest(filename)):
                print('Generating bubble table', mass, flush=True)
                write_N_M_V_file(filename,z,LIFETIME_YR*Year,mass*MSolar,C=CLUMPING,sed_alpha=alpha,
                                 Vmin=.001*Mpc**3,Vmax=1e9*Mpc**3,nbins=1200)
                save_json(metadata,dict(parameters=table_signature,sha256=digest(filename)))
            row_path = OUT/f'mass-{mass:.8g}.json'
            if row_path.exists():
                saved=json.loads(row_path.read_text())
                if saved['source_signature']==signature and saved['row']['data_sha256']==digest(filename):
                    report['results'].append(saved['row']);continue
            model=QLF_model(str(filename),profile_alpha=alpha);model.ps=linear
            np.testing.assert_allclose(model.z,z,rtol=0,atol=0)
            row=dict(mass_msun=float(model.Me/MSolar),log10_tq_yr=6,C=CLUMPING,alpha=alpha,
                data_file=str(filename.relative_to(ROOT)),data_sha256=digest(filename),snr={},snr2_bins={},verification=[])
            for case,(survey,cmb) in cases.items():
                convention='hod_beta_g' if getattr(survey,'long_mode_halo_model_bias',False) else 'external_bg'
                values=factored_snr(survey,model,weights[case])['cmb'][convention]
                row['snr'][case]=values['snr'];row['snr2_bins'][case]=values['snr2_bins']
                if mass==REFERENCE_MASS:
                    direct=ksz.SNR(survey,cmb,model,nbins=56)
                    np.testing.assert_allclose(direct,values['snr2_bins'],rtol=1e-12)
                    row['verification'].append(dict(case=case,matches_direct=True,rtol=1e-12))
            report['results'].append(row)
            save_json(row_path,dict(source_signature=signature,row=row))
            report['elapsed_seconds']=time.monotonic()-started;save_json(RESULTS,report)
            print('Forecast',mass,row['snr'],flush=True)
    assert source_provenance()==sources
    report['complete']=True;report['elapsed_seconds']=time.monotonic()-started
    save_json(RESULTS,report)
    load_results()
    print('COMPLETE',report['elapsed_seconds'],flush=True)


if __name__=='__main__':
    main()
