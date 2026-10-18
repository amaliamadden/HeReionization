"""Regenerate the gas appendix figure for the adopted UV galaxy population."""
from pathlib import Path
import hashlib
import json
import shutil
from analysis.sorini_gas_figure import make_sorini_gas_figure

ROOT = Path(__file__).resolve().parents[1]


def main():
    out = ROOT/'output/rubin_uv_lf_update'
    paths = [*ROOT.glob('core/*.py'), *ROOT.glob('QLFmodel/*.py'),
             ROOT/'analysis/sorini_gas_figure.py', ROOT/'analysis/sorini_gas.py',
             ROOT/'analysis/plotstyle.py', Path(__file__)]
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    sources = {str(p.relative_to(ROOT)):sha(p) for p in paths}
    make_sorini_gas_figure(
        ROOT/'figures/pge_sorini_gas.pdf', out/'gas',
        preview_path=ROOT/'figures/diagnostics/rubin_uv_lf_update/gas/preview.png')
    for p,h in sources.items(): assert sha(ROOT/p)==h,p
    shutil.copy2(ROOT/'figures/pge_sorini_gas.pdf',ROOT/'paper/figures/pge_sorini_gas.pdf')
    report = dict(sources=sources, outputs={'pge_sorini_gas.pdf':sha(ROOT/'figures/pge_sorini_gas.pdf')})
    (out/'gas_generation.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Gas figure complete',flush=True)


if __name__=='__main__':main()
