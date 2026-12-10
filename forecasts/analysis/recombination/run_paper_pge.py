import json
from pathlib import Path

path = Path('test_notebooks/paper figures.ipynb')
notebook = json.loads(path.read_text())
namespace = {'__name__':'__main__'}
for index in (0,1,2,20,21,22,23,25,26,35):
    print('Running paper notebook cell', index, flush=True)
    exec(compile(''.join(notebook['cells'][index]['source']), f'{path}:cell-{index}', 'exec'), namespace)
    if index == 0:
        namespace['output_folder'] = '/tmp/he-recombination-rerun/notebook-new'
print('Paper notebook Pge and gas sections completed', flush=True)
