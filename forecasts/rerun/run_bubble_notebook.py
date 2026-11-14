import json
from pathlib import Path
from QLFmodel.bubble_pdf_cache import cached_bubble_extraction

path = Path('test_notebooks/bubble_profile_tests.ipynb')
notebook = json.loads(path.read_text())
namespace = {'__name__':'__main__'}
with cached_bubble_extraction():
    for index, cell in enumerate(notebook['cells']):
        if cell['cell_type'] != 'code':
            continue
        print('Running bubble profile notebook cell', index, flush=True)
        exec(compile(''.join(cell['source']), f'{path}:cell-{index}', 'exec'), namespace)
        if index == 1:
            namespace['OUTPUT_DIR'] = Path('/tmp/he-recombination-rerun/notebook-new/bubble_profiles')
            namespace['OUTPUT_DIR'].mkdir(parents=True, exist_ok=True)
print('Bubble profile notebook completed', flush=True)
