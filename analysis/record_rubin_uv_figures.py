"""Audit current manuscript figure copies and record the UV-model refresh."""
import hashlib
import json
import re
import shutil
from pathlib import Path
from figures.generate_manifest import build_partial_manifest, validate_manifest

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/rubin_uv_lf_update'


def read(p):return json.loads((ROOT/p).read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    previous=read('output/rubin_uv_lf_update/before/figures/generation_manifest.json')
    grid=read('output/snr_grid_current.json');assert grid['complete']
    sources=dict(grid['source_sha256'])
    for p,h in sources.items():assert sha(ROOT/p)==h,p
    sources['paper figures.ipynb']=sha(ROOT/'paper figures.ipynb')
    sources['analysis/plotstyle.py']=sha(ROOT/'analysis/plotstyle.py')
    broad=read('output/main_pge_refresh/results.json');assert broad['broad_figures_complete']
    redshift=read('output/main_pge_refresh/rubin_redshift_results.json');assert redshift['complete']
    gas=read('output/rubin_uv_lf_update/gas_generation.json')
    fit=read('output/pge_separation_simple.json')
    assert all(v['reused_covariance_matches_direct'] for v in fit['covariance_checks'].values())
    snr=read('output/fiducial_snr/figure_generation.json')
    def run(name,driver,evidence,outputs,recorded=None):
        src=dict(sources if recorded is None else recorded)
        src[driver]=sha(ROOT/driver)
        return dict(id=name,drivers=[driver],evidence=evidence,sources=src,
                    outputs=outputs,execution='standalone_driver')
    runs=[
        run('uv_broad','analysis/refresh_pge_figures.py',['output/main_pge_refresh/results.json'],
            {r['filename']:r['sha256'] for r in broad['figures']}),
        run('uv_redshift','analysis/refresh_pge_rubin_batched.py',['output/main_pge_refresh/rubin_redshift_results.json'],
            {r['filename']:r['sha256'] for r in redshift['figures']}),
        run('uv_gas','analysis/refresh_uv_gas_figure.py',['output/rubin_uv_lf_update/gas_generation.json','output/rubin_uv_lf_update/gas/validation.json'],gas['outputs'],gas['sources']),
        run('uv_separation','analysis/refresh_pge_separation.py',['output/pge_separation_simple.json'],
            {'pge_separation_simple.pdf':fit['pdf_sha256']}),
        run('uv_snr','analysis/fiducial_snr_figure.py',['output/fiducial_snr/figure_generation.json','output/snr_grid_current.json','output/fiducial_snr/results.json'],
            {Path(p).name:h for p,h in snr['generated_files'].items()},snr['sources']),
    ]
    models=read('output/current_paper_refresh/model_figures.json')
    assert models['complete']
    notebook=read('paper figures.ipynb')
    captured=ROOT/models['captured_source']
    expected='\n\n'.join(f'# Cell {i}\n'+''.join(notebook['cells'][i]['source']) for i in models['notebook_cells'])
    assert captured.read_text()==expected
    runs.append(run('model_figures','tmp/refresh_non_survey_figures.py',
        ['output/current_paper_refresh/model_figures.json',models['captured_source']],models['outputs']))
    retired={name:'output/rubin_uv_lf_update/before/figures/'+name for name in
             ['SNR_MM_CMB_HD_allowed_histories.pdf','SNR_VRO_CMB_SO_allowed_histories.pdf']}
    for name,archive in retired.items():
        assert sha(ROOT/archive)==previous['generated_outputs'][name]['sha256']
        for folder in ['figures','paper/figures']:
            path=ROOT/folder/name
            if path.exists():
                destination=OUT/'retired'/folder/name
                destination.parent.mkdir(parents=True,exist_ok=True)
                shutil.move(path,destination)
    # Old, unmanaged forecast exports are archived rather than left beside
    # the active figures under names that suggest current predictions.
    ledger_path=OUT/'figure_ledger.json'
    archived=json.loads(ledger_path.read_text()).get('archived_unmanaged_forecasts',[]) if ledger_path.exists() else []
    obsolete=previous.get('legacy_unmanaged_pdfs',[])+['pge_z_MM_CMBHD.pdf','pge_z_VRO_CMBSO.pdf']
    for folder in ['figures','paper/figures']:
        for name in obsolete:
            path=ROOT/folder/name
            if path.exists():
                dst=OUT/'retired'/folder/name;dst.parent.mkdir(parents=True,exist_ok=True)
                shutil.move(path,dst)
                archived.append(dict(path=str(path.relative_to(ROOT)),archive=str(dst.relative_to(ROOT)),sha256=sha(dst)))
    ledger=dict(runs=runs,retired_outputs=retired,archived_unmanaged_forecasts=archived,
        preserved_note='Model figures regenerated from their captured notebook cells. MegaMapper redshift inputs and external-bias convention unchanged; headline verified against direct SNR.')
    (OUT/'figure_ledger.json').write_text(json.dumps(ledger,indent=2)+'\n')
    manifest=build_partial_manifest(ledger,previous)
    (ROOT/'figures/generation_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    assert validate_manifest(manifest)==[],validate_manifest(manifest)
    text=(ROOT/'paper/draft new.tex').read_text()
    names=set(re.findall(r'(?:includegraphics(?:\[[^\]]*\])?|sepfigure)\{figures/([^}]+)\}',text))
    copies={}
    for name in sorted(names):
        paper=ROOT/'paper/figures'/name;assert paper.is_file(),name
        generated=ROOT/'figures'/name
        if generated.exists():assert sha(paper)==sha(generated),name
        copies[name]=sha(paper)
    audit=dict(all_manuscript_figures_present=True,copies_match=True,figures=copies,
               regenerated_outputs=sorted(n for r in runs for n in r['outputs']),
               preserved_outputs=manifest['preserved_outputs'],
               archived_unmanaged_forecasts=archived)
    (OUT/'figure_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print('Verified',len(names),'manuscript figure files;',len(audit['regenerated_outputs']),'regenerated outputs')


if __name__=='__main__':main()
