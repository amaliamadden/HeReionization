"""Record completed figure regeneration and retirement of the S4 panels."""
import json
from pathlib import Path
from figures.generate_manifest import build_partial_manifest, _sha256, MANIFEST

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/rubin_lbg_so_update'


def read(p):return json.loads((ROOT/p).read_text())


def main():
    sources=read('output/rubin_lbg_so_update/figure_sources.json')
    for path,expected in sources.items():assert _sha256(ROOT/path)==expected,path
    broad=read('output/main_pge_refresh/results.json')
    assert broad['broad_figures_complete'] and set(broad['broad_band_results'])=={'mm_hd','vro_so'}
    redshift=read('output/main_pge_refresh/rubin_redshift_results.json')
    assert redshift['complete'] and set(redshift['results'])=={'vro_so'}
    assert all(r['max_relative_error']<1e-5 and r['signal_matches_direct'] for r in redshift['verification'])
    gas=read('output/rubin_lbg_so_update/gas_generation.json')
    fit=read('output/pge_separation_simple.json')
    assert all(r['reused_covariance_matches_direct'] for r in fit['covariance_checks'].values())
    snr=read('output/fiducial_snr/figure_generation.json')
    def run(name,driver,evidence,outputs,recorded=sources):
        return dict(id=name,drivers=[driver],evidence=evidence,sources=recorded,outputs=outputs,
                    execution='standalone_driver')
    runs=[
        run('lbg_broad','analysis/refresh_pge_figures.py',['output/main_pge_refresh/results.json'],
            {r['filename']:r['sha256'] for r in broad['figures']}),
        run('lbg_redshift','analysis/refresh_pge_rubin_batched.py',['output/main_pge_refresh/rubin_redshift_results.json'],
            {r['filename']:r['sha256'] for r in redshift['figures']}),
        run('lbg_gas','analysis/gas_smoothing_figure.py',['output/rubin_lbg_so_update/gas_generation.json','output/rubin_lbg_so_update/gas/validation.json'],
            gas['outputs'],gas['sources']),
        run('lbg_separation','analysis/refresh_pge_separation.py',['output/pge_separation_simple.json'],
            {'pge_separation_simple.pdf':fit['pdf_sha256']}),
        run('lbg_snr','analysis/fiducial_snr_figure.py',['output/fiducial_snr/figure_generation.json','output/snr_grid_current.json','output/fiducial_snr/results.json'],
            {Path(p).name:h for p,h in snr['generated_files'].items()},snr['sources']),
    ]
    previous=read('output/rubin_lbg_so_update/before/figures/generation_manifest.json')
    retired={name:'output/rubin_lbg_so_update/retired/figures/'+name
             for name in previous['generated_outputs'] if 's4' in name.lower()}
    ledger=dict(runs=runs,retired_outputs=retired,
                preserved_note='MegaMapper redshift figure and non-survey figures are unchanged; MegaMapper physics and input arrays are unchanged and the headline is directly rechecked in adopt_rubin_lbg.py.')
    (OUT/'figure_ledger.json').write_text(json.dumps(ledger,indent=2)+'\n')
    manifest=build_partial_manifest(ledger,previous)
    manifest['cmb_noise_policy']=('Analytic SO and HD channel-noise model plus the common sky templates. '
                                  'Post-component-separation noise curves are intentionally not used.')
    MANIFEST.write_text(json.dumps(manifest,indent=2)+'\n')
    print('Updated figure manifest:',len(manifest['generated_outputs']),'active outputs;',len(retired),'retired panels')


if __name__=='__main__':main()
