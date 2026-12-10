import json
from pathlib import Path
import numpy as np
from core.preamble import H
from core.surveyclass import VRO, megamapper
from forecasts.snr.snr_grid import ROOT,resolve_saved_path
from forecasts.analysis.model_scan_fisher import read_npz

work=Path('/tmp/he-recombination-rerun');base=work/'forecasts'
def key(r):return f"{r['log10_tq_yr']}-{r['mass_msun']:.8g}-{r['alpha']}-{r['C']}"
rows={}
for name in ('scan_results.json','history_scan_results.json'):
 for r in json.loads((base/'halo_component_snr'/name).read_text())['results']:rows[key(r)]=r
grid=json.loads((base/'snr_grid_current.json').read_text())
weights={case:read_npz(ROOT/f'output/forecasts/completion_snr/weights-{grid["source_signature"]}-{case}.npz') for case in ('vro_so','mm_hd')}
maxerr=0
for row in grid['results']:
 path=resolve_saved_path(ROOT/rows[key(row)]['component_cache_file'])
 data=read_npz(path)
 for case,survey,parent in [('vro_so',VRO,'vro_aso'),('mm_hd',megamapper,'mm_aso')]:
  w=weights[case]; long=w['long_hod' if case=='vro_so' else 'long_external'];signal=data[parent+'_one']+data[parent+'_two']
  bins=-survey.fsky/(3*np.pi**2)*np.trapz(data['coefficient'][w['mask'],None]**2/H(w['z'])[:,None]*signal**2*w['short']*long,w['z'],axis=0)
  err=float(np.max(abs(bins-np.asarray(row['snr2_bins'][case]))));maxerr=max(maxerr,err)
  np.testing.assert_allclose(bins,row['snr2_bins'][case],rtol=1e-11,atol=1e-14)
print('Baseline notebook bin comparison:',len(grid['results']),'models, 2 surveys; largest absolute error',maxerr,flush=True)
