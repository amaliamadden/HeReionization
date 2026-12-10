import json
from pathlib import Path
import numpy as np
from core.preamble import H
from core.surveyclass import VRO, megamapper
from forecasts.fisher_gas_forecast import amplitude_forecast, quadrature_weights
from forecasts.halo_component_snr import split_forecast
from forecasts.model_scan_fisher import inverse_variance_density, read_npz
from forecasts.snr_grid import ROOT, resolve_saved_path
work=Path('/tmp/he-recombination-rerun');base=ROOT/'output/forecasts'
reference=json.loads((work/'forecasts/simple_noise_forecast/results.json').read_text())['results']
reports={kind:json.loads((work/'forecasts/halo_component_snr'/name).read_text()) for kind,name in [('lifetime','scan_results.json'),('history','history_scan_results.json')]}
def key(r):return tuple(r[k] for k in ('log10_tq_yr','mass_msun','alpha','C'))
maxdiff=0.;count=0
for kind,report in reports.items():
 combined={s:{key(r):r for r in reference[s]['combined'][kind]} for s in ('foreground','no_foreground')}
 components={s:{key(r):r for r in reference[s]['components'][kind]} for s in ('foreground','no_foreground')}
 for row in report['results']:
  d=read_npz(resolve_saved_path(ROOT/row['component_cache_file']))
  for case in ('vro_aso','mm_aso','mm_hd'):
   parent='vro_aso' if case.startswith('vro') else 'mm_aso';survey=VRO if case.startswith('vro') else megamapper
   gas=read_npz(base/f'aso_foregrounds/{case}_spectra.npz');one,two=d[parent+'_one'],d[parent+'_two'];bg=(gas['gas_one']+gas['gas_two'])[...,None]
   for scenario in ('foreground','no_foreground'):
    w=read_npz(work/f'updated_forecast/{scenario}_{case}_weights.npz');long=w['long_hod' if case.startswith('vro') else 'long_external']
    precision=quadrature_weights(w['z'])[:,None]*inverse_variance_density(d['coefficient'][w['mask']],H(w['z']),survey.fsky,w['short'],long)
    empty=np.empty((*one.shape,0));fc=amplitude_forecast(one+two,bg,precision)['snr'];free=split_forecast(one,two,bg,precision)['joint_snr']
    expected=combined[scenario][key(row)]['forecasts'][case]['shared_total']; maxdiff=max(maxdiff,abs(fc/expected-1))
    for term in ('one','two'):
     target=components[scenario][key(row)]['forecasts'][case]['joint_free'][term];maxdiff=max(maxdiff,abs(free[term]/target-1))
    count+=1
print('Reproduced',count,'baseline model/survey/scenario combinations; maximum fractional difference:',maxdiff,flush=True)
assert maxdiff<1e-10
