"""Most optimistic forecast consistent with current observational constraints.

Constraints imposed on the model parameters:
  * helium reionization completes at 2.5 <= z_end <= 3.0, bracketing the
    z ~ 2.7 inferred from the He II Lyman-alpha forest;
  * far-UV slope alpha within 1 sigma of Lusso et al. (2015), 1.70 +/- 0.61;
  * clumping factor 1 <= C <= 5, the range explored in the paper;
  * episodic lifetime t_q = 1e4 yr, the shortest allowed by proximity zones
    (shorter episodes raise the SNR at every sampled host threshold);
  * host-mass threshold 1e12 <= M_e <= 1e13 Msun, from quasar clustering.

Every (alpha, C) pair meeting the completion constraint is forecast for both
survey combinations, and the results are written to output/forecasts/optimistic_scan.json.
Reproduce: PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 python -m forecasts.snr.optimistic_scan
"""
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ALPHAS = (1.4, 1.7, 2.0, 2.3)
CLUMPING = (1, 2, 3, 4, 5)
Z_END_RANGE = (2.5, 3.0)
MASSES = {"12.0": 1e12, "12.5": 5e12, "13.0": 1e13}
LIFETIME_YR = 1e4


def completion_redshift(alpha, C):
    """Redshift at which the capped history reaches x_HeIII = 1 (nan if never)."""
    from scipy.optimize import brentq
    from QLFmodel.qlf_functions import get_x_HeIII_history
    history = get_x_HeIII_history(alpha)
    remaining = lambda z: float(history((C, z))) - 1.0
    return brentq(remaining, 2.0, 6.0) if remaining(2.0) > 0 else float("nan")


def table_path(alpha, C, mass_label):
    return ROOT / f"QLFmodel/data_files/Nb_tq_4_Me_{mass_label}_C_{C}_alpha_{alpha:.1f}.csv"


def forecast(task):
    alpha, C, mass_label = task
    import matplotlib
    matplotlib.use("Agg")
    from QLFmodel.qlf_functions import QLF_model
    from core.surveyclass import megamapper, VRO, CMB_HD, CMB_SO
    from core.kszfunctions import SNR
    from core.my_units import MSolar
    model = QLF_model(str(table_path(alpha, C, mass_label)), profile_alpha=alpha)
    return dict(alpha=alpha, C=C, Me_msun=float(model.Me / MSolar),
                mm_hd=float(np.sqrt(np.sum(SNR(megamapper, CMB_HD, model)))),
                vro_so=float(np.sqrt(np.sum(SNR(VRO, CMB_SO, model)))))


def main():
    os.chdir(ROOT)
    from QLFmodel.qlf_functions import write_N_M_V_file
    from core.my_units import MSolar, Year

    z_end = {(a, C): completion_redshift(a, C) for a in ALPHAS for C in CLUMPING}
    allowed = [key for key, z in z_end.items() if Z_END_RANGE[0] <= z <= Z_END_RANGE[1]]
    tasks = [(a, C, label) for a, C in allowed for label in MASSES]
    for a, C, label in tasks:
        path = table_path(a, C, label)
        if not path.exists():
            write_N_M_V_file(path, np.linspace(5.9, 2, 50), LIFETIME_YR * Year,
                             MASSES[label] * MSolar, C=C, sed_alpha=a)
    # The same validated grid also supplies the paper SNR figure. Reuse its
    # survey/CMB weights and model caches rather than repeating every integral.
    from forecasts.snr.snr_grid import run_grid
    grid = run_grid(workers=1)
    results = [dict(alpha=row['alpha'], C=row['C'], Me_msun=row['mass_msun'],
                    mm_hd=row['snr']['mm_hd'], vro_so=row['snr']['vro_so'])
               for row in grid['results']
               if row['log10_tq_yr'] == 4
               and (row['alpha'], row['C']) in allowed
               and row['mass_file_label'] in (12.0, 12.5, 13.0)]
    results.sort(key=lambda row: (row['alpha'], row['C'], row['Me_msun']))
    if len(results) != len(tasks):
        raise ValueError('The SNR grid does not cover every allowed history and mass')
    best = {case: max(results, key=lambda r: r[case]) for case in ("mm_hd", "vro_so")}
    report = dict(
        survey_support=grid['survey_support'], bias=grid['bias'],
        source_sha256=grid['source_sha256'], source_signature=grid['source_signature'],
        numerical_grid=dict(nbins=grid['nbins'], samples_per_short_bin=grid['samples_per_short_bin'],
                            long_samples=grid['long_samples']),
        criteria=dict(z_end_range=Z_END_RANGE, alphas=ALPHAS, clumping=CLUMPING,
                      lifetime_yr=LIFETIME_YR, masses_msun=list(MASSES.values())),
        completion_redshift={f"alpha={a},C={C}": z for (a, C), z in z_end.items()},
        allowed=[dict(alpha=a, C=C) for a, C in allowed],
        results=results, best=best)
    out = ROOT / "output/forecasts/optimistic_scan.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n")
    for case, row in best.items():
        print(f"best {case}: alpha={row['alpha']} C={row['C']} Me={row['Me_msun']:.0e} SNR={row[case]:.2f}")


if __name__ == "__main__":
    main()
