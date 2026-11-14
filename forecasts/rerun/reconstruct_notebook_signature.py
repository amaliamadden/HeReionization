import hashlib
import json
from pathlib import Path
from core import notebook_cache

notebook=json.loads(Path('test_notebooks/paper figures.ipynb').read_text())
for cell in notebook['cells']:
    cell['source']=[line.replace('forecasts.snr.snr_grid','forecasts.snr_grid').replace('forecasts.snr.allowed_tq6_snr','forecasts.allowed_tq6_snr').replace('forecasts.snr.rounded_fiducial_snr','forecasts.rounded_fiducial_snr').replace('forecasts/snr/','forecasts/') for line in cell.get('source',[])]
cells=[{'cell_type':cell['cell_type'],'source':cell.get('source',[])} for cell in notebook['cells']]
old_notebook=hashlib.sha256(json.dumps(cells,separators=(',',':'),sort_keys=True).encode()).hexdigest()
ns={'__name__':'__main__'}
for i in (0,1,2,25):exec(compile(''.join(notebook['cells'][i]['source']),f'cell-{i}','exec'),ns)
source={'notebook':old_notebook,'python':notebook_cache.source_tree_digest(),'cache':notebook_cache.file_digest('core/notebook_cache.py')}
for case in ns['PGE_CASES']:
 parameters=dict(case=notebook_cache.case_signature(case),zmin=ns['PGE_ZMIN'],zmax=ns['PGE_ZMAX'],kmin=ns['PGE_KMIN'],kmax=ns['PGE_KMAX'],nkbins=ns['PGE_NKBINS'],k_subbins=ns['PGE_K_SUBBINS'],z_subbin_width=ns['PGE_Z_SUBBIN_WIDTH'],fiducial_alpha=2.3,averaging='inverse_variance')
 path=notebook_cache.cache_path(Path('output/cache/notebook_cache'),source,'pge_bands',parameters,('QLFmodel/data_files/Nb_tq_4_Me_12.0_C_2_alpha_2.3.csv',),1)
 print(case['key'],path,path.exists(),flush=True)
 if not path.exists():raise ValueError('Cannot verify old notebook cache signature')
Path('/tmp/he-recombination-rerun/notebook-old-signature.json').write_text(json.dumps(source,indent=2)+'\n')
