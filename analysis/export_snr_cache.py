"""Publish the verified refreshed grid to the notebook runner's cache schema."""
import hashlib
import json
import shutil

import numpy as np

from analysis.refresh_snr_forecasts import ROOT, OUT, digest, write_json
from analysis import snr_grid


def main():
    path = OUT / "snr_grid.json"
    report = json.loads(path.read_text())
    if not report["complete"] or len(report["results"]) != 70:
        raise ValueError("The complete 70-model grid is required")
    provenance = snr_grid.source_provenance()
    for source, value in report["source_sha256"].items():
        if provenance[source] != value:
            raise ValueError(f"Scientific source changed: {source}")
    signature = snr_grid.source_key(provenance)
    own_signature = hashlib.sha256(json.dumps(report["source_sha256"], sort_keys=True).encode()).hexdigest()
    snr_grid.CACHE.mkdir(exist_ok=True)
    for case in ("mm_hd", "vro_so"):
        source = OUT / f"weights_{case}_{own_signature[:20]}.npz"
        target = snr_grid.CACHE / f"weights-{signature}-{case}.npz"
        if target.exists():
            with np.load(source, allow_pickle=False) as left, np.load(target, allow_pickle=False) as right:
                assert set(left.files) == set(right.files)
                for field in left.files:
                    np.testing.assert_array_equal(left[field], right[field])
        else:
            shutil.copy2(source, target)
    files = []
    for row in report["results"]:
        task = (row["log_tq"], row["C"], row["alpha"], float(row["mass_file_label"]))
        assert digest(ROOT / row["data_file"]) == row["data_sha256"]
        target = snr_grid.cache_path(task, signature)
        converted = dict(
            log10_tq_yr=row["log_tq"], C=row["C"], alpha=row["alpha"], mass_file_label=float(row["mass_file_label"]),
            mass_msun=row["Me_msun"], data_file=row["data_file"], data_sha256=row["data_sha256"],
            snr={case: row[case] for case in ("mm_hd", "vro_so")},
            snr2_bins={case: row[f"{case}_snr2_bins"] for case in ("mm_hd", "vro_so")},
            elapsed_seconds=row["elapsed_seconds"], verification=[],
            calculation_provenance=dict(
                verified_grid=str(path.relative_to(ROOT)), verified_grid_sha256=digest(path),
                actual_entrypoint="analysis/refresh_snr_forecasts.py",
                imported_cache_provenance=row.get("imported_cache_provenance"),
                scientific_source_sha256=report["source_sha256"],
                exact_accelerations="Cached unmodified PDF extraction and HOD galaxy kernels",
            ),
        )
        if task == (*snr_grid.HEADLINE, 12.0):
            converted["verification"] = report["verification"]
        if target.exists():
            previous = json.loads(target.read_text())
            for case in ("mm_hd", "vro_so"):
                np.testing.assert_array_equal(previous["snr2_bins"][case], converted["snr2_bins"][case])
                np.testing.assert_array_equal(previous["snr"][case], converted["snr"][case])
        else:
            write_json(target, converted)
        files.append(dict(path=str(target.relative_to(ROOT)), sha256=digest(target)))
    # Every row is now cached. This only assembles the notebook's normal report.
    compatible = snr_grid.run_grid(workers=1)
    assert compatible["complete"] and len(compatible["results"]) == 70
    write_json(OUT / "notebook_cache_export.json", dict(
        source_report_sha256=digest(path), target_report=str(snr_grid.OUTPUT.relative_to(ROOT)),
        target_report_sha256=digest(snr_grid.OUTPUT), target_source_signature=signature,
        exporter_sha256=digest(__file__), model_cache_files=files,
        note="Cache schema conversion; numerical arrays preserved bitwise. Actual calculation provenance is retained per row.",
    ))
    print("Exported and checked all 70 notebook cache rows", flush=True)


if __name__ == "__main__":
    main()
