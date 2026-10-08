"""Import independently computed rows only after exact provenance checks."""
import hashlib
import json
from pathlib import Path

import numpy as np

from analysis.refresh_snr_forecasts import (
    ROOT, OUT, source_hashes, digest, row_path, write_json, gather,
)
from analysis.snr_grid import cache_path, source_key


def main():
    report = json.loads((OUT / "snr_grid.json").read_text())
    sources = source_hashes()
    own_signature = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    own = {(r["mass_file_label"], r["log_tq"], r["C"], r["alpha"]): r for r in report["results"]}
    audit = dict(sources_match=True, checks=[], rows=[])
    for path in sorted((ROOT / "output").glob("snr_grid_current_part*.json")):
        external = json.loads(path.read_text())
        for filename, value in external["source_sha256"].items():
            if digest(ROOT / filename) != value:
                raise ValueError(f"External source changed: {filename}")
        for filename, value in sources.items():
            if external["source_sha256"][filename] != value:
                raise ValueError(f"Scientific source mismatch: {filename}")
        signature = source_key(external["source_sha256"])
        assert signature == external["source_signature"]
        assert external["survey_support"] == [2.0, 5.0]
        assert external["nbins"] == 56 and external["samples_per_short_bin"] == 30
        assert external["long_samples"] == 50 and external["ordinary_gas"] == "held fixed"
        assert external["bias"] == "Smith convention: external b_g on long modes; HOD on short modes"
        for case in ("mm_hd", "vro_so"):
            ours_path = OUT / f"weights_{case}_{own_signature[:20]}.npz"
            theirs_path = ROOT / "output/snr_grid_cache" / f"weights-{signature}-{case}.npz"
            with np.load(ours_path, allow_pickle=False) as ours, np.load(theirs_path, allow_pickle=False) as theirs:
                assert set(ours.files) == set(theirs.files)
                for field in ours.files:
                    np.testing.assert_array_equal(ours[field], theirs[field])
            audit["checks"].append(dict(report=str(path.relative_to(ROOT)), case=case,
                                        weights_bitwise_equal=True, their_weights_sha256=digest(theirs_path),
                                        our_weights_sha256=digest(ours_path)))
        for old in external["results"]:
            task = (f"{old['mass_file_label']:.1f}", old["log10_tq_yr"], old["C"], old["alpha"])
            native_task = (old["log10_tq_yr"], old["C"], old["alpha"], old["mass_file_label"])
            cache = cache_path(native_task, signature)
            assert json.loads(cache.read_text()) == old
            assert digest(ROOT / old["data_file"]) == old["data_sha256"]
            info = dict(task=list(task), external_report=str(path.relative_to(ROOT)),
                        external_cache=str(cache.relative_to(ROOT)), external_cache_sha256=digest(cache),
                        external_source_signature=signature, external_source_sha256=external["source_sha256"])
            if task in own:
                for case in ("mm_hd", "vro_so"):
                    np.testing.assert_array_equal(own[task][f"{case}_snr2_bins"], old["snr2_bins"][case])
                    np.testing.assert_array_equal(own[task][case], old["snr"][case])
                info["overlap_bitwise_equal"] = True
            else:
                row = dict(mass_file_label=task[0], log_tq=task[1], C=task[2], alpha=task[3],
                           Me_msun=old["mass_msun"], data_file=old["data_file"], data_sha256=old["data_sha256"],
                           elapsed_seconds=old["elapsed_seconds"], verification=old["verification"],
                           source_sha256=sources, imported_cache_provenance=info)
                for case in ("mm_hd", "vro_so"):
                    row[case] = old["snr"][case]
                    row[f"{case}_snr2_bins"] = old["snr2_bins"][case]
                write_json(row_path(task), row)
                info["imported"] = True
            audit["rows"].append(info)
    write_json(OUT / "external_cache_audit.json", audit)
    gather()


if __name__ == "__main__":
    main()
