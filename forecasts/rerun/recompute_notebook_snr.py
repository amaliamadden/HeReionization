import hashlib
import json
import os
import time
from pathlib import Path
import numpy as np
from core.camb_wrapper import Power_Spectra
from core.kszfunctions import KSZ_coeff
from core.my_units import MSolar
from core.preamble import H
from core.surveyclass import VRO, megamapper
from forecasts.survey.aso_goal_forecasts import shared_galaxy_kernels
from forecasts.analysis.model_scan_fisher import read_npz
from forecasts.snr.snr_grid import ROOT, LinearPowerCache, resolve_saved_path
from QLFmodel.bubble_pdf_cache import cached_bubble_extraction
from QLFmodel.qlf_functions import QLF_model

WORK = Path('/tmp/he-recombination-rerun')
BASE = ROOT/'output/forecasts'
OUT = WORK/'updated_forecast/notebook_models'
OUT.mkdir(parents=True, exist_ok=True)

def key(row):
    return f"{row['log10_tq_yr']}-{row['mass_msun']:.8g}-{row['alpha']}-{row['C']}"

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

entries = {}
for kind in ('allowed_tq6_snr', 'rounded_fiducial_snr', 'fiducial_snr'):
    report=json.loads((WORK/f'forecasts/{kind}/results.json').read_text())
    for row in report['results']:
        if not row['data_file'].startswith('output/'): continue
        if kind == 'fiducial_snr' and row['log10_tq_yr'] == 6: continue
        entries[key(row)] = (kind, row)
reference_reports = {kind: json.loads((BASE/f'aso_foregrounds/scan_fisher_{name}.json').read_text())
                     for kind,name in [('allowed_tq6_snr','allowed'),('rounded_fiducial_snr','rounded')]}
reference_coeff = {}
for kind,report in reference_reports.items():
    for row in report['results']:
        if row['data_file'].startswith('output/'):
            reference_coeff[key(row)] = resolve_saved_path(ROOT/row['fisher_raw_spectra_file'])
other = json.loads((BASE/'halo_component_snr/scan_results.json').read_text())
reference_coeff['fiducial7'] = resolve_saved_path(ROOT/next(r for r in other['results'] if r['log10_tq_yr']==4 and r['mass_msun']==1e12)['component_cache_file'])
grid = json.loads((BASE/'snr_grid_current.json').read_text())
weights = {case: read_npz(BASE/f'completion_snr/weights-{grid["source_signature"]}-{case}.npz')
           for case in ('vro_so','mm_hd')}
linear = LinearPowerCache(Power_Spectra())
tasks = list(entries.items())
if os.environ.get('FORECAST_REVERSE') == '1':
    tasks.reverse()
partition = int(os.environ.get('FORECAST_PARTITION', '0'))
partitions = int(os.environ.get('FORECAST_PARTITIONS', '1'))
tasks = tasks[partition::partitions]
with cached_bubble_extraction(), shared_galaxy_kernels():
    for index,(identifier,(kind,row)) in enumerate(tasks,1):
        table = WORK/'special_tables'/Path(row['data_file']).relative_to('output')
        dest = OUT/(identifier+'.json')
        table_hash = digest(table)
        if dest.exists() and json.loads(dest.read_text())['data_sha256']==table_hash: continue
        start=time.monotonic()
        model=QLF_model(str(table),profile_alpha=row['alpha']);model.ps=linear
        np.testing.assert_allclose(model.Me/MSolar,row['mass_msun'],rtol=1e-14)
        coeff=KSZ_coeff(model)
        expected=read_npz(reference_coeff[identifier if identifier in reference_coeff else 'fiducial7'])['coefficient']
        np.testing.assert_allclose(coeff,expected,rtol=1e-11,atol=0)
        result={k:row[k] for k in ('log10_tq_yr','mass_msun','alpha','C')}
        result.update(data_file=str(table),data_sha256=table_hash,snr={},snr2_bins={})
        for case,survey in [('vro_so',VRO),('mm_hd',megamapper)]:
            w=weights[case];np.testing.assert_array_equal(model.z[w['mask']],w['z'])
            signal=(model.Pge1h(w['kmean'],survey)+model.Pge2h(w['kmean'],survey))[w['mask']]
            assert np.all(np.isfinite(signal))
            long=w['long_hod' if case=='vro_so' else 'long_external']
            common=coeff[w['mask'],None]**2/H(w['z'])[:,None]*signal**2
            bins=-survey.fsky/(3*np.pi**2)*np.trapz(common*w['short']*long,w['z'],axis=0)
            assert np.all(np.isfinite(bins)) and np.all(bins>=0)
            result['snr'][case]=float(np.sqrt(bins.sum()));result['snr2_bins'][case]=bins.tolist()
        dest.write_text(json.dumps(result,indent=2)+'\n')
        print(f'{index}/{len(entries)} {identifier}: {time.monotonic()-start:.1f} seconds',flush=True)
