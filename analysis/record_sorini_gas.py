"""Record the Sorini gas replacement and refresh the manuscript SNR table."""
from pathlib import Path
import hashlib
import json
import re
import shutil

from figures.generate_manifest import build_partial_manifest, validate_manifest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'output/regular_sorini_update'


def read(path):
    return json.loads((ROOT/path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    figure = read('output/regular_sorini_update/figure_generation.json')
    separation = read('output/pge_separation_simple.json')
    snr = read('output/total_snr/results.json')
    assert figure['complete'] and snr['complete']
    assert snr['gas_model'] == 'Sorini halo gas: Pge1h + Pge2h'
    for path, expected in figure['sources'].items():
        assert digest(ROOT/path) == expected, path
    for path, expected in {**snr['source_sha256'], **snr['analysis_sha256']}.items():
        assert digest(ROOT/path) == expected, path
    assert all(c['reused_covariance_matches_direct'] for c in separation['covariance_checks'].values())
    assert separation['refresh_generator_sha256'] == digest(ROOT/'analysis/refresh_pge_separation.py')
    assert separation['generator_sha256'] == digest(ROOT/'analysis/pge_separation_demo.py')
    assert separation['sorini_gas_sha256'] == digest(ROOT/'analysis/sorini_gas.py')
    manuscript = ROOT/'paper/draft new.tex'
    text = manuscript.read_text()
    for key, label in [('mm_hd', 'MegaMapper/CMB-HD'), ('vro_so', 'VRO/CMB-SO')]:
        values = snr['cases'][key]['snr']
        row = label+' & '+' & '.join(f'{values[c]:.0f}' for c in ['gas', 'helium', 'total'])+r' \\'
        pattern = re.escape(label)+r' & \d+ & \d+ & \d+ \\\\'
        text, count = re.subn(pattern, lambda match: row, text)
        assert count == 1, (key, count)
    assert not re.search(r'compensat|gas_completion|gas_smoothing|R_d', text, re.I)
    manuscript.write_text(text)

    previous = read('output/regular_sorini_update/before/figures/generation_manifest.json')
    old_name = 'pge_gas_smoothing.pdf'
    archive = ROOT/'figures/archive/output/regular_sorini_update'/old_name
    archive.parent.mkdir(parents=True, exist_ok=True)
    old = ROOT/'figures'/old_name
    if old.exists():
        assert digest(old) == previous['generated_outputs'][old_name]['sha256']
        shutil.move(old, archive)
    assert digest(archive) == previous['generated_outputs'][old_name]['sha256']
    old = ROOT/'paper/figures'/old_name
    if old.exists():
        destination = OUT/'retired/paper/figures'/old_name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(old, destination)
    sources = {**snr['source_sha256'], **snr['analysis_sha256'], **figure['sources']}
    for path in ['analysis/record_sorini_gas.py', 'analysis/refresh_pge_separation.py',
                 'analysis/pge_separation_demo.py', 'analysis/pge_separation.py', 'analysis/total_snr.py']:
        sources[path] = digest(ROOT/path)
    outputs = dict(figure['outputs'], **{'pge_separation_simple.pdf': separation['pdf_sha256']})
    ledger = dict(runs=[dict(id='original_sorini_gas',
        drivers=['analysis/adopt_sorini_gas.py', 'analysis/refresh_pge_separation.py'],
        sources=sources, outputs=outputs, execution='standalone_driver',
        evidence=['output/regular_sorini_update/figure_generation.json',
                  'output/regular_sorini_update/gas/validation.json',
                  'output/pge_separation_simple.json', 'output/total_snr/results.json'],
        numerical_validation='Both original gas terms, reionization bands, and every narrow-bin covariance were recomputed and matched to the reused inputs.')],
        retired_outputs={old_name: str(archive.relative_to(ROOT))})
    manifest = build_partial_manifest(ledger, previous)
    assert validate_manifest(manifest) == [], validate_manifest(manifest)
    (OUT/'figure_ledger.json').write_text(json.dumps(ledger, indent=2)+'\n')
    (ROOT/'figures/generation_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    names = set(re.findall(r'(?:includegraphics(?:\[[^\]]*\])?|sepfigure)\{figures/([^}]+)\}', text))
    for name in names:
        assert (ROOT/'paper/figures'/name).is_file(), name
        if (ROOT/'figures'/name).exists():
            assert digest(ROOT/'paper/figures'/name) == digest(ROOT/'figures'/name), name
    report = dict(complete=True, gas_model=snr['gas_model'],
                  regenerated_figures=sorted(outputs), manuscript_figure_count=len(names),
                  manuscript_copies_match=True, figure_manifest_valid=True,
                  snr={key: case['snr'] for key, case in snr['cases'].items()})
    (OUT/'completion.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
