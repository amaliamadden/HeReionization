"""Record the Figure 10 refresh and preserve all other figure provenance."""
import json
import shutil
from analysis.allowed_tq6_snr import ROOT, OUT
from analysis.snr_grid import digest
from figures.generate_manifest import build_partial_manifest, validate_manifest


def main():
    # Preserve figure work completed elsewhere in this shared workspace
    # while the numerical forecasts ran.
    baseline=OUT/'before/latest_generation_manifest.json'
    if not baseline.exists():
        shutil.copy2(ROOT/'figures/generation_manifest.json',baseline)
    previous=json.loads(baseline.read_text())
    ledger=json.loads((ROOT/'output/fiducial_snr/figure_ledger.json').read_text())
    ledger['retired_outputs']={}
    for name in ('SNR_MM_CMB_HD_completion_z2p7.pdf','SNR_VRO_CMB_SO_completion_z2p7.pdf'):
        archive=OUT/'before/figures'/name
        assert digest(archive)==previous['generated_outputs'][name]['sha256']
        ledger['retired_outputs'][name]=str(archive.relative_to(ROOT))
        for folder in ('figures','paper/figures'):
            path=ROOT/folder/name
            if path.exists():
                dest=OUT/'retired'/folder/name;dest.parent.mkdir(parents=True,exist_ok=True)
                shutil.move(path,dest)
    manifest=build_partial_manifest(ledger,previous)
    assert validate_manifest(manifest)==[]
    for name in ledger['runs'][0]['outputs']:
        assert digest(ROOT/'figures'/name)==digest(ROOT/'paper/figures'/name)
    (OUT/'figure_ledger.json').write_text(json.dumps(ledger,indent=2)+'\n')
    (ROOT/'figures/generation_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Verified new SNR figures and preserved other manuscript figures')


if __name__=='__main__':main()
