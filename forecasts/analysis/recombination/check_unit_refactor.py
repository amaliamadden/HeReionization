import importlib.util
import json
from pathlib import Path
import numpy as np
from core.my_units import Mpc
from QLFmodel import bubble_profiles as current
from core import uv_luminosity_function as uv

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

old=load('old_profiles','/tmp/he-recombination-rerun/old-bubble-profiles.py')
old_uv=load('old_uv','/tmp/he-recombination-rerun/old-uv-luminosity.py')
k=np.geomspace(.01,3.,56);r=np.geomspace(.1,200.,60)
results={}
for alpha in (2.,2.3):
    for z in (2.5,3.5,4.5):
        before=old.tanh_window_interpolated_mpc(k,r,z,alpha=alpha)
        after=current.tanh_window_interpolated(k/Mpc,r*Mpc,z,alpha=alpha)
        assert np.allclose(before,after,rtol=1e-9,atol=1e-11)
        results[f'window_alpha{alpha}_z{z}']={'max_abs':float(np.max(abs(after-before))),
           'relative_l2':float(np.linalg.norm(after-before)/np.linalg.norm(before))}
z=np.array([2.,2.5,3.,3.8,4.9]);a=old_uv.number_density(z,24.5,completeness=1)/Mpc**3;b=uv.number_density(z,24.5,completeness=1)
assert np.allclose(a,b,rtol=1e-12)
results['uv_density_max_relative']=float(np.max(abs(b/a-1)))
Path('/tmp/he-recombination-rerun/unit-refactor-comparison.json').write_text(json.dumps(results,indent=2)+'\n')
print(json.dumps(results,indent=2),flush=True)
