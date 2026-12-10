import json
import os
from pathlib import Path
import shutil
import sys
from QLFmodel.bubble_pdf_cache import cached_bubble_extraction

work=Path('/tmp/he-recombination-rerun')
notebook=json.loads(Path('test_notebooks/paper figures.ipynb').read_text())
for cell in notebook['cells']:
    cell['source']=[line.replace('forecasts.snr.snr_grid','forecasts.snr_grid').replace('forecasts.snr.allowed_tq6_snr','forecasts.allowed_tq6_snr').replace('forecasts.snr.rounded_fiducial_snr','forecasts.rounded_fiducial_snr').replace('forecasts/snr/','forecasts/') for line in cell.get('source',[])]
case_key,alpha=sys.argv[1],float(sys.argv[2])
namespace={'__name__':'__main__'}
with cached_bubble_extraction():
    for i in (0,1,2,20,21,22,23,25):
        print(case_key,alpha,'cell',i,flush=True)
        exec(compile(''.join(notebook['cells'][i]['source']),f'paper notebook cell {i}','exec'),namespace)
    namespace['_forecast_source_signature']=json.loads((work/'notebook-old-signature.json').read_text())
    stage=work/f'sweep-cache-{case_key}-{alpha}'
    stage.mkdir(exist_ok=True)
    namespace['FORECAST_CACHE_DIR']=stage
    case=next(c for c in namespace['PGE_CASES'] if c['key']==case_key)
    z,p,e=namespace['run_pge_z_sweep'](case,alpha)
    assert len(z)==3 and p.shape==e.shape==(3,3)
    paths=list(stage.glob('pge_z_bands-*.npz'))
    assert len(paths)==1
    target=Path('output/cache/notebook_cache')/paths[0].name
    temp=target.with_name(target.stem+f'.{os.getpid()}.tmp.npz')
    shutil.copy2(paths[0],temp)
    os.replace(temp,target)
    print(case_key,alpha,'sweep cached at',target,flush=True)
