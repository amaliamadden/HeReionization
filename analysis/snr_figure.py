"""Render the paper's SNR panels from the validated current-survey grid.

Uses the notebook's styling and plotting cells without recomputing earlier
figures. Reproduce: MPLBACKEND=Agg python -m analysis.snr_figure
"""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from analysis.snr_grid import ROOT, OUTPUT, notebook_values, source_key, source_provenance, digest


def main():
    os.chdir(ROOT)
    report = json.loads(OUTPUT.read_text())
    if report['source_signature'] != source_key(source_provenance()):
        raise ValueError('SNR grid is stale for the current physics/survey source files')
    for row in report['results']:
        if row['data_sha256'] != digest(ROOT/row['data_file']):
            raise ValueError(f"SNR grid is stale for {row['data_file']}")
    snr_results, masses = notebook_values(report)
    notebook = json.loads((ROOT/'paper figures.ipynb').read_text())
    source_paths = [Path(__file__), ROOT/'analysis/snr_grid.py',
                    ROOT/'analysis/optimistic_scan.py', ROOT/'analysis/plotstyle.py',
                    ROOT/'paper figures.ipynb']
    generation = dict(scope='SNR plotting cells only; not a full notebook execution',
                      sources={str(p.relative_to(ROOT)): digest(p) for p in source_paths},
                      executed_notebook_cells=[2,30,32,33], numerical_grid_file=str(OUTPUT.relative_to(ROOT)),
                      numerical_grid_sha256=digest(OUTPUT), physics_source_sha256=report['source_sha256'],
                      model_data_sha256={r['data_file']:r['data_sha256'] for r in report['results']})
    captured = '\n\n'.join(f"# Notebook cell {i}\n"+''.join(notebook['cells'][i]['source']) for i in (2,30,32,33))
    captured_path = ROOT/'output/snr_z5_update/executed_plot_cells.py'
    captured_path.write_text(captured+'\n')
    generation['captured_plot_source_sha256'] = digest(captured_path)
    from core.surveyclass import megamapper, VRO, CMB_HD, CMB_SO, CMB_S4
    from core.preamble import xgfs
    namespace = dict(np=np, plt=plt, os=os, xgfs=xgfs, output_folder='figures',
                     megamapper=megamapper, VRO=VRO, CMB_HD=CMB_HD,
                     CMB_SO=CMB_SO, CMB_S4=CMB_S4,
                     snr_results=snr_results, masses_Msolar=masses)
    for index in (2, 30, 32, 33):
        exec(compile(''.join(notebook['cells'][index]['source']),
                     f'paper figures.ipynb:cell{index}', 'exec'), namespace)
    plt.close('all')
    summaries={}
    for case in ('mm_hd', 'vro_so'):
        summaries[case]={}
        for triple, by_mass in snr_results[case].items():
            label=max(by_mass, key=by_mass.get)
            summaries[case][str(triple)]=dict(snr=by_mass[label], mass_file_label=label)
    flattened=[dict(case=case, log10_tq_yr=row['log10_tq_yr'], C=row['C'],
                    alpha=row['alpha'], mass_file_label=row['mass_file_label'],
                    mass_msun=row['mass_msun'], snr=value)
               for row in report['results'] for case,value in row['snr'].items()]
    (ROOT/'output/snr_forecast_results.json').write_text(json.dumps(flattened,indent=2)+'\n')
    out=ROOT/'output/snr_z5_update/peak_values.json'
    out.write_text(json.dumps(summaries, indent=2)+'\n')
    outputs=['SNR.pdf','SNR_MM_CMB_HD_vary_tq.pdf','SNR_VRO_CMB_SO_vary_tq.pdf',
             'SNR_MM_CMB_HD_allowed_histories.pdf','SNR_VRO_CMB_SO_allowed_histories.pdf']
    generation['generated_files'] = {f'figures/{name}':digest(ROOT/'figures'/name) for name in outputs}
    (ROOT/'output/snr_z5_update/figure_generation.json').write_text(json.dumps(generation,indent=2)+'\n')
    print(json.dumps(summaries,indent=2))


if __name__=='__main__':
    main()
