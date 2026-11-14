"""Recompute and cache the paper SNR grid with the current survey prescriptions.

Only the unchanged survey/CMB Fourier weights are shared across histories.
Each bubble model and its P_ge are recomputed using QLF_model's defaults.
Run: OMP_NUM_THREADS=2 python -m forecasts.snr.snr_grid --workers 1
Two independent processes can use --partition 0/1 --partitions 2.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
from core.survey_inputs import FORECAST_REDSHIFT_RANGE
CACHE = ROOT / 'output/cache/snr_grid_cache'
OUTPUT = ROOT / 'output/forecasts/snr_grid_current.json'
MASS_LABELS = (10.0, 10.5, 11.0, 11.5, 12.0, 12.5, 13.0)
HEADLINE = (4, 2, 2.3)
ALLOWED = ((2.0, 2), (2.0, 3), (2.0, 4), (2.0, 5), (2.3, 1), (2.3, 2))
TRIPLES = tuple(sorted({(t, 2, 2.3) for t in range(4, 9)} |
                       {(4, C, a) for a, C in ALLOWED}))
NBINS = 56
_WORKER_STATE = None


_RELOCATED_SOURCES = {
    **{name + '.py': 'paper' for name in (
        'simple_noise_forecast', 'band_forecast', 'scan_forecast')},
    **{name + '.py': 'snr' for name in (
        'snr_grid', 'allowed_tq6_snr', 'rounded_fiducial_snr',
        'optimistic_scan', 'total_snr', 'survey_bias_comparison')},
    **{name + '.py': 'analysis' for name in (
        'fisher_gas_forecast', 'model_scan_fisher', 'shared_background_forecast',
        'halo_component_snr', 'halo_component_scan', 'halo_history_scan')},
    **{name + '.py': 'survey' for name in (
        'aso_goal_forecasts', 'aso_photoz_forecasts', 'foreground_forecasts',
        'photoz_forecast', 'redshift_covariance')},
    **{name + '.py': 'common' for name in ('bandpower_utils', 'io_utils')},
}


def resolve_saved_path(path):
    """Find reorganized inputs and sources referenced by older reports.

    Callers still compare the file contents with the recorded hash; relocation
    alone never makes changed source code pass a provenance check.
    """
    path = Path(path)
    if path.exists():
        return path
    if path.parent == ROOT / 'forecasts':
        group = _RELOCATED_SOURCES.get(path.name)
        if group:
            candidate = ROOT / 'forecasts' / group / path.name
            if candidate.exists():
                return candidate
    try:
        relative = path.relative_to(ROOT / 'output')
    except ValueError:
        return path
    for folder in ('forecasts', 'cache', 'validation'):
        candidate = ROOT / 'output' / folder / relative
        if candidate.exists():
            return candidate
    return path


def digest(path):
    return hashlib.sha256(resolve_saved_path(path).read_bytes()).hexdigest()


def source_provenance():
    paths = sorted((ROOT/'core').glob('*.py')) + sorted((ROOT/'QLFmodel').glob('*.py'))
    paths += [ROOT/'forecasts/snr/survey_bias_comparison.py', Path(__file__)]
    paths += sorted((ROOT/'core/cmb').glob('*.csv'))
    paths += sorted((ROOT/'QLFmodel/qc').glob('qlf_z*.txt'))
    # Its redshift grid determines the reusable survey weights.
    paths += [data_file((*HEADLINE, 12.0))]
    return {str(p.relative_to(ROOT)): digest(p) for p in paths}


def source_key(provenance):
    return hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()[:24]


def data_file(task):
    log_tq, C, alpha, label = task
    return ROOT / f'QLFmodel/data_files/Nb_tq_{log_tq}_Me_{label:.1f}_C_{C}_alpha_{alpha:.1f}.csv'


def cache_path(task, signature):
    payload = [signature, list(task), digest(data_file(task)), NBINS]
    key = hashlib.sha256(json.dumps(payload).encode()).hexdigest()[:24]
    return CACHE / f'model-{key}.json'


def save_json(path, values):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(values, indent=2)+'\n')
    temporary.replace(path)


class LinearPowerCache:
    """Exact copies of CAMB results for one fixed-cosmology spectrum object."""
    def __init__(self, spectra):
        self.spectra = spectra
        self.values = {}

    def lin_spec(self, zarray, kmin, kmax, n=1000):
        z = np.asarray(zarray, dtype=float)
        key = (z.shape, z.tobytes(), float(kmin), float(kmax), int(n))
        if key not in self.values:
            self.values[key] = tuple(np.array(x, copy=True) for x in
                                     self.spectra.lin_spec(zarray, kmin, kmax, n=n))
        return tuple(x.copy() for x in self.values[key])

    def __getattr__(self, name):
        return getattr(self.spectra, name)


def build_weights(signature):
    from forecasts.snr.survey_bias_comparison import survey_weights
    from core.surveyclass import megamapper, VRO, CMB_HD, CMB_SO
    import core.kszfunctions as ksz
    ksz.ps = LinearPowerCache(ksz.ps)
    filename = data_file((*HEADLINE, 12.0))
    model_z = np.unique(np.loadtxt(filename, delimiter=',', skiprows=1, usecols=2))[::-1]
    cases = {'mm_hd': (megamapper, CMB_HD), 'vro_so': (VRO, CMB_SO)}
    for name, (survey, cmb) in cases.items():
        path = CACHE / f'weights-{signature}-{name}.npz'
        if path.exists():
            continue
        print(f'Building exact survey weights: {name}', flush=True)
        weights = survey_weights(survey, model_z, {'cmb': cmb}, NBINS)
        np.savez_compressed(path, z=weights['z'], mask=weights['mask'],
                            kmean=weights['kmean'], short=weights['short']['cmb'],
                            long_external=weights['long']['external_bg'],
                            long_hod=weights['long']['hod_beta_g'],
                            diagnostics=json.dumps(weights['diagnostics']))


def initialize_worker(signature):
    global _WORKER_STATE
    os.chdir(ROOT)
    from core.surveyclass import megamapper, VRO, CMB_HD, CMB_SO
    import core.kszfunctions as ksz
    from core.camb_wrapper import Power_Spectra
    ksz.ps = LinearPowerCache(ksz.ps)
    state = {'linear_power': LinearPowerCache(Power_Spectra())}
    for name, survey, cmb in [('mm_hd', megamapper, CMB_HD), ('vro_so', VRO, CMB_SO)]:
        with np.load(CACHE/f'weights-{signature}-{name}.npz', allow_pickle=False) as saved:
            weights = dict(z=saved['z'].copy(), mask=saved['mask'].copy(),
                           kmean=saved['kmean'].copy(), short={'cmb': saved['short'].copy()},
                           long={'external_bg': saved['long_external'].copy(),
                                 'hod_beta_g': saved['long_hod'].copy()})
        state[name] = (survey, cmb, weights)
    _WORKER_STATE = state


def forecast(task):
    from QLFmodel.qlf_functions import QLF_model
    from forecasts.snr.survey_bias_comparison import factored_snr
    from core.kszfunctions import SNR
    from core.my_units import MSolar
    started = time.monotonic()
    log_tq, C, alpha, label = task
    filename = data_file(task)
    model = QLF_model(str(filename), profile_alpha=alpha)
    # Cosmology and requested spectra are identical across these histories.
    model.ps = _WORKER_STATE['linear_power']
    result = dict(log10_tq_yr=log_tq, C=C, alpha=alpha, mass_file_label=label,
                  mass_msun=float(model.Me/MSolar), data_file=str(filename.relative_to(ROOT)),
                  data_sha256=digest(filename), snr={}, snr2_bins={}, verification=[])
    for name in ('mm_hd', 'vro_so'):
        survey, cmb, weights = _WORKER_STATE[name]
        convention = 'hod_beta_g' if getattr(survey, 'long_mode_halo_model_bias', False) else 'external_bg'
        values = factored_snr(survey, model, weights)['cmb'][convention]
        result['snr'][name] = values['snr']
        result['snr2_bins'][name] = values['snr2_bins']
        if task == (*HEADLINE, 12.0):
            direct = SNR(survey, cmb, model, nbins=NBINS, long_mode_halo_model_bias=None)
            np.testing.assert_allclose(values['snr2_bins'], direct, rtol=1e-12, atol=0)
            result['verification'].append(dict(case=name, direct_snr=float(np.sqrt(direct.sum())),
                                               maximum_absolute_bin_difference=float(np.max(abs(direct-values['snr2_bins']))),
                                               rtol=1e-12))
    result['elapsed_seconds'] = time.monotonic()-started
    return result


def run_grid(workers=1, partition=None, partitions=1):
    os.chdir(ROOT)
    CACHE.mkdir(parents=True, exist_ok=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    provenance = source_provenance()
    signature = source_key(provenance)
    # Compute the constrained models first, then the headline long lifetimes.
    priority = [(*HEADLINE, 12.0)]
    priority += [(4, C, a, label) for label in (12.0, 12.5, 13.0) for a, C in ALLOWED]
    priority += [(t, 2, 2.3, 12.0) for t in (7, 8, 5, 6)]
    tasks = list(dict.fromkeys(priority + [(*triple, label) for label in MASS_LABELS for triple in TRIPLES]))
    missing = [str(data_file(t)) for t in tasks if not data_file(t).exists()]
    if missing:
        raise FileNotFoundError('Missing bubble model tables: '+', '.join(missing))
    rows, pending = [], []
    for task in tasks:
        path = cache_path(task, signature)
        if path.exists():
            rows.append(json.loads(path.read_text()))
        else:
            pending.append(task)
    if partition is not None:
        if not 0 <= partition < partitions:
            raise ValueError('partition must be between 0 and partitions-1')
        selected = set(tasks[partition::partitions])
        pending = [task for task in pending if task in selected]
    output = OUTPUT if partition is None else OUTPUT.with_name(f'snr_grid_current_part{partition}.json')
    started = time.monotonic()
    report = dict(complete=False, source_sha256=provenance, source_signature=signature,
                  survey_support=list(FORECAST_REDSHIFT_RANGE), bias='Rubin: HOD on all scales; MegaMapper: external long-mode bias, HOD short-mode bias',
                  nbins=NBINS, samples_per_short_bin=30, long_samples=50,
                  ordinary_gas='held fixed', photoz_and_rsd='omitted as in the existing forecast',
                  mass_file_labels=MASS_LABELS, parameter_triples=TRIPLES, results=rows,
                  partition=partition, partitions=partitions)
    def save():
        report['elapsed_seconds']=time.monotonic()-started
        save_json(output, report)
    save()
    print(f'{len(rows)}/{len(tasks)} models cached; {len(pending)} models to compute', flush=True)
    if pending:
        build_weights(signature)
        def record(task, result):
            rows.append(result)
            save_json(cache_path(task, signature), result)
            save()
            print(f'{len(rows)}/{len(tasks)} {task}: '+str(result['snr'])+
                  f' ({result["elapsed_seconds"]:.1f}s)', flush=True)
        if workers == 1:
            # In-process execution also works in sandboxes that prohibit the
            # shared-memory registration used by spawned OpenMP runtimes.
            initialize_worker(signature)
            for task in pending:
                record(task, forecast(task))
        else:
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn'),
                                     initializer=initialize_worker, initargs=(signature,)) as pool:
                futures={pool.submit(forecast, task):task for task in pending}
                for future in as_completed(futures):
                    record(futures[future], future.result())
    # Include rows completed by an independent partition in the meantime.
    rows[:] = [json.loads(cache_path(task, signature).read_text()) for task in tasks
               if cache_path(task, signature).exists()]
    report['complete']=len(rows)==len(tasks)
    save()
    return report


def notebook_values(report):
    if not report['complete']:
        raise ValueError('SNR grid is not yet complete')
    values={case: {triple:{} for triple in TRIPLES} for case in ('mm_hd','vro_so')}
    masses={}
    for row in report['results']:
        triple=(row['log10_tq_yr'],row['C'],row['alpha'])
        label=row['mass_file_label']
        masses[label]=row['mass_msun']
        for case in values:
            values[case][triple][label]=row['snr'][case]
    return values, np.array([masses[label] for label in MASS_LABELS])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--partition',type=int)
    parser.add_argument('--partitions',type=int,default=1)
    args=parser.parse_args()
    run_grid(args.workers, args.partition, args.partitions)
