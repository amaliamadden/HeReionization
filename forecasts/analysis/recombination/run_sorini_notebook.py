import json
from pathlib import Path
import traceback

path = Path('test_notebooks/sorini reproduction.ipynb')
notebook = json.loads(path.read_text())
namespace = {'__name__': '__main__'}
for index, cell in enumerate(notebook['cells']):
    if cell['cell_type'] != 'code':
        continue
    print('Running Sorini notebook cell', index, flush=True)
    try:
        exec(compile(''.join(cell['source']), f'{path}:cell-{index}', 'exec'), namespace)
        if index == 0:
            namespace['SORINI_DIR'] = Path('/tmp/he-recombination-rerun/notebook-new/sorini')
    except Exception:
        traceback.print_exc()
        raise
print('Sorini notebook completed', flush=True)
