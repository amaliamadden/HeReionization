import json
from pathlib import Path
import numpy as np
from QLFmodel.bubble_pdf_cache import cached_bubble_extraction
from QLFmodel.qlf_functions import QLF_model
from core.camb_wrapper import Power_Spectra
from core.surveyclass import VRO, megamapper
from forecasts.snr.snr_grid import LinearPowerCache
from forecasts.survey.aso_goal_forecasts import shared_galaxy_kernels
from forecasts.analysis.model_scan_fisher import read_npz

work=Path('/tmp/he-recombination-rerun/updated_forecast')
before=read_npz(work/'recomputed_models/4-1e+12-2.3-2.npz')
w=read_npz(work/'foreground_vro_aso_weights.npz')
table=Path('QLFmodel/data_files/Nb_tq_4_Me_12.0_C_2_alpha_2.3.csv')
with cached_bubble_extraction(), shared_galaxy_kernels():
 model=QLF_model(str(table),profile_alpha=2.3);model.ps=LinearPowerCache(Power_Spectra())
 comparisons={}
 for name,survey in [('vro_aso',VRO),('mm_aso',megamapper)]:
  for term,method in [('one',model.Pge1h),('two',model.Pge2h)]:
   old=before[f'{name}_{term}'];new=method(w['kmean'],survey)[w['mask']]
   scale=np.max(abs(old)); err=np.max(abs(old-new))/scale
   assert err < 1e-9, (name,term,err)
   comparisons[f'{name}_{term}']={'max_difference_relative_to_peak':float(err)}
Path('/tmp/he-recombination-rerun/current-spectrum-check.json').write_text(json.dumps(comparisons,indent=2)+'\n')
print(json.dumps(comparisons,indent=2),flush=True)
