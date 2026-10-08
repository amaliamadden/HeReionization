"""Import independently computed, exactly matched SNR rows without rerunning them.

The external refresh uses the same physics, grids, source tables and factored
SNR integrals. Its survey weights were compared bitwise to this grid's weights;
row and source hashes are verified here before accepting each cached result.
"""
import json
from pathlib import Path
import numpy as np

from analysis.snr_grid import (ROOT, OUTPUT, CACHE, MASS_LABELS, TRIPLES, NBINS,
                               source_provenance, source_key, cache_path, data_file,
                               digest, save_json)

EXTERNAL = ROOT/'output/main_forecast_refresh'
VALIDATION = ROOT/'output/snr_z5_update/external_pipeline_validation.json'


def main():
    validation = json.loads(VALIDATION.read_text())
    for check in validation['weights']:
        for kind in ('ours', 'external'):
            if digest(ROOT/check[kind]) != check[kind+'_sha256']:
                raise ValueError('A validated survey weight file changed')
    provenance = source_provenance()
    signature = source_key(provenance)
    original = json.loads((EXTERNAL/'snr_grid.json').read_text())
    scientific_sources = original['source_sha256']
    if any(provenance[path] != sha for path,sha in scientific_sources.items()):
        raise ValueError('External scientific source hashes do not match')
    if scientific_sources != validation['external_source_sha256']:
        raise ValueError('External sources changed after the weight comparison')
    if (original['survey_support'] != [2.0,5.0] or original['nbins'] != NBINS
            or original['k_short_mpc'] != [.01,3.0]
            or original['short_samples_per_bin'] != 30 or original['long_samples'] != 50):
        raise ValueError('External integration settings differ')
    # The bitwise-weight comparison covers the CMB and survey inputs. Record
    # all external inputs currently bound by this runner's stronger cache key.
    external_records = {}
    def accept(row, record_path, fallback_sources):
        sources = row.get('source_sha256', fallback_sources)
        if sources != scientific_sources:
            raise ValueError(f'Stale scientific sources in {record_path}')
        task=(row['log_tq'],row['C'],row['alpha'],float(row['mass_file_label']))
        if task[:3] not in TRIPLES or task[3] not in MASS_LABELS:
            raise ValueError(f'Unexpected model {task}')
        if row['data_sha256'] != digest(data_file(task)):
            raise ValueError(f'Stale bubble table in {record_path}')
        verification=list(row.get('verification', []))
        verification += [check for check in original['verification']
                         if check.get('model') == [row['mass_file_label'],*task[:3]]]
        converted=dict(log10_tq_yr=task[0],C=task[1],alpha=task[2],mass_file_label=task[3],
                       mass_msun=row['Me_msun'],data_file=row['data_file'],
                       data_sha256=row['data_sha256'],verification=verification,
                       snr={case:row[case] for case in ('mm_hd','vro_so')},
                       snr2_bins={case:row[f'{case}_snr2_bins'] for case in ('mm_hd','vro_so')},
                       elapsed_seconds=row.get('elapsed_seconds'),
                       imported_from=dict(record=str(record_path.relative_to(ROOT)),
                                          record_sha256=digest(record_path),
                                          runner_sha256=row.get('runner_sha256'),
                                          queue_entrypoint_sha256=row.get('queue_entrypoint_sha256'),
                                          scientific_source_sha256=sources,
                                          analysis_source_sha256=original.get('analysis_sha256_at_gather',
                                                                     original.get('analysis_sha256_at_resume',{}))))
        external_records[task]=converted
    for row in original['results']:
        accept(row,EXTERNAL/'snr_grid.json',scientific_sources)
    for path in sorted((EXTERNAL/'model_rows').glob('*.json')):
        accept(json.loads(path.read_text()),path,None)
    imported=0
    overlaps=[]
    for task,row in external_records.items():
        path=cache_path(task,signature)
        if path.exists():
            existing=json.loads(path.read_text())
            for case in ('mm_hd','vro_so'):
                np.testing.assert_allclose(row['snr2_bins'][case],existing['snr2_bins'][case],rtol=1e-12,atol=0)
            overlaps.append(list(task))
        else:
            save_json(path,row)
            imported+=1
    tasks=[(*triple,label) for label in MASS_LABELS for triple in TRIPLES]
    rows=[json.loads(cache_path(task,signature).read_text()) for task in tasks
          if cache_path(task,signature).exists()]
    report=dict(complete=len(rows)==len(tasks),source_sha256=provenance,source_signature=signature,
                survey_support=[2.0,5.0],bias=original['bias_convention'],nbins=NBINS,
                samples_per_short_bin=30,long_samples=50,ordinary_gas='held fixed',
                photoz_and_rsd='omitted as in the existing forecast',
                mass_file_labels=MASS_LABELS,parameter_triples=TRIPLES,results=rows,
                external_import=dict(validation_file=str(VALIDATION.relative_to(ROOT)),
                                     validation_sha256=digest(VALIDATION),
                                     importer_sha256=digest(__file__),
                                     external_grid_sha256=digest(EXTERNAL/'snr_grid.json'),
                                     imported_rows=imported,matched_existing_rows=overlaps))
    save_json(OUTPUT,report)
    save_json(ROOT/'output/snr_z5_update/external_import.json',report['external_import'])
    print(f'Accepted {len(rows)}/70 models; imported {imported}; matched {len(overlaps)} existing rows.')


if __name__=='__main__':
    main()
