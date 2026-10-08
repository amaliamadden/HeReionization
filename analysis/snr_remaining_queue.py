"""Finish remaining models with independent processes and atomic task claims.

This shares the already verified forecast function without any numerical
changes. Launch several identical processes; each completed row is persistent.
"""
import hashlib
import json
import os
from pathlib import Path

from analysis.refresh_snr_forecasts import (
    OUT, source_hashes, initialize_worker, forecast_model, prioritized_tasks,
    row_path, model_path, digest, write_json,
)


def main():
    sources = source_hashes()
    signature = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    report = json.loads((OUT / "snr_grid.json").read_text())
    assert report["source_sha256"] == sources
    completed = {(r["mass_file_label"], r["log_tq"], r["C"], r["alpha"])
                 for r in report["results"]}
    (OUT / "model_rows").mkdir(exist_ok=True)
    claims = OUT / "task_claims"
    claims.mkdir(exist_ok=True)
    initialize_worker(signature)
    # Finish near-complete mass groups and distribute long remaining groups
    # dynamically, rather than leaving CPUs idle behind fixed partitions.
    tasks = sorted(prioritized_tasks(), key=lambda x: (float(x[0]), x[1], x[2], x[3]))
    for task in tasks:
        path = row_path(task)
        if task in completed:
            continue
        if path.exists():
            saved = json.loads(path.read_text())
            assert saved["source_sha256"] == sources
            assert saved["data_sha256"] == digest(model_path(*task))
            continue
        claim = claims / path.stem
        try:
            claim.mkdir()
        except FileExistsError:
            continue
        (claim / "pid.txt").write_text(str(os.getpid()))
        try:
            # A concurrent worker might have finished between our file check
            # and acquisition of its now-released claim.
            if path.exists():
                continue
            print(f"Queue start {task}", flush=True)
            row = forecast_model(task)
            row["source_sha256"] = sources
            row["runner_sha256"] = digest(Path(__file__).with_name("refresh_snr_forecasts.py"))
            row["queue_entrypoint_sha256"] = digest(__file__)
            write_json(path, row)
            print(f"Queue done {task}: MM={row['mm_hd']:.8f}, Rubin={row['vro_so']:.8f}; {row['elapsed_seconds']:.1f}s", flush=True)
        finally:
            (claim / "pid.txt").unlink()
            claim.rmdir()


if __name__ == "__main__":
    main()
