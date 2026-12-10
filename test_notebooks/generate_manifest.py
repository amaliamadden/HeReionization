"""Record a full notebook run or explicitly documented standalone figure runs.

``--partial ledger.json`` preserves the prior provenance of unchanged figures.
The ledger contains ``runs`` with unique ``id``, ``drivers`` and ``evidence``
paths, captured ``sources`` (repository-relative path to SHA256), and captured
``outputs`` (figure PDF basename to SHA256). Optional execution notes and
notebook cell indices are retained; they do not claim a full notebook run.
"""

from __future__ import annotations

import ast
import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import tempfile
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FIGURE_DIR = ROOT / "test_notebooks/figures"
NOTEBOOK = ROOT / "test_notebooks/paper figures.ipynb"
MANIFEST = FIGURE_DIR / "generation_manifest.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_recorded_path(relative_path: str) -> Path:
    """Locate a moved figure while preserving its original generation record.

    An existing original path takes precedence so stale files cannot be hidden
    by a relocation. Callers still validate the recorded content hash.
    """
    original = ROOT / relative_path
    if original.exists():
        return original
    registry = FIGURE_DIR / "relocations.json"
    if not registry.is_file():
        return original
    aliases = json.loads(registry.read_text())["aliases"]
    matches = [entry for entry in aliases if entry["old_path"] == relative_path]
    if not matches:
        return original
    if len(matches) != 1:
        raise ValueError(f"Ambiguous figure relocation: {relative_path}")
    destination = Path(matches[0]["new_path"])
    if (destination.is_absolute() or ".." in destination.parts
            or not destination.parts or destination.parts[0] != "figures"):
        raise ValueError(f"Figure relocation must stay inside figures/: {relative_path}")
    return ROOT / destination


def _expected_pdf_names(notebook: dict) -> list[str]:
    names: set[str] = set()
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue
        tree = ast.parse("".join(cell.get("source", [])))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                name = Path(node.value).name
                if name.endswith(".pdf"):
                    names.add(name)
            # This helper owns its output filename outside the notebook source.
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id == "plot_ionization_history"):
                names.add("xe_hist.pdf")
    return sorted(names)


def _git_head() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
        capture_output=True, check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def build_manifest() -> dict:
    notebook = json.loads(NOTEBOOK.read_text())
    code_cells = [cell for cell in notebook["cells"] if cell.get("cell_type") == "code"]
    errors = [
        {
            "cell_index": index,
            "name": output.get("ename"),
            "message": output.get("evalue"),
        }
        for index, cell in enumerate(notebook["cells"])
        for output in cell.get("outputs", [])
        if output.get("output_type") == "error"
    ]
    if errors:
        raise RuntimeError(f"Notebook contains execution errors: {errors}")
    if any(cell.get("execution_count") is None for cell in code_cells):
        raise RuntimeError("Notebook has unexecuted code cells")

    expected_names = _expected_pdf_names(notebook)
    missing = [name for name in expected_names if not (FIGURE_DIR / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing notebook outputs: {missing}")

    source_paths = [
        NOTEBOOK,
        Path(__file__).resolve(),
        ROOT / "QLFmodel" / "data_files" / "generation_manifest.json",
        ROOT / "forecasts" / "figures" / "sorini_gas_figure.py",
        ROOT / "forecasts" / "figures" / "history_region.py",
        ROOT / "forecasts" / "figures" / "bandpower_plotting.py",
        ROOT / "forecasts" / "figures" / "plotstyle.py",
    ]
    for package in (ROOT / "core", ROOT / "QLFmodel"):
        source_paths.extend(
            path for path in package.rglob("*.py")
            if "__pycache__" not in path.parts and not any(part.startswith(".") for part in path.parts)
        )
    source_paths = sorted(set(source_paths))

    all_pdfs = sorted(path.name for path in FIGURE_DIR.glob("*.pdf"))
    unmanaged = sorted(set(all_pdfs) - set(expected_names))
    packages = ["numpy", "scipy", "matplotlib", "astropy", "camb", "hmf"]

    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "generator": str(Path(__file__).resolve().relative_to(ROOT)),
        "git_head": _git_head(),
        "notebook_execution": {
            "path": str(NOTEBOOK.relative_to(ROOT)),
            "code_cells": len(code_cells),
            "executed_code_cells": sum(cell.get("execution_count") is not None for cell in code_cells),
            "errors": errors,
        },
        "cmb_noise_policy": (
            "Use the established analytic channel-noise model. The supplied HD/S4/SO "
            "post-component-separation noise curves are intentionally not used."
        ),
        "environment": {
            "python": platform.python_version(),
            "packages": {
                package: importlib.metadata.version(package) for package in packages
            },
        },
        "sources": {
            str(path.relative_to(ROOT)): _sha256(path) for path in source_paths
        },
        "generated_outputs": {
            name: {
                "sha256": _sha256(FIGURE_DIR / name),
                "bytes": (FIGURE_DIR / name).stat().st_size,
            }
            for name in expected_names
        },
        "legacy_unmanaged_pdfs": unmanaged,
    }


def build_partial_manifest(ledger: dict, previous: dict | None = None) -> dict:
    """Verify a regeneration ledger without relabeling untouched PDFs as new.

    Sources and PDF hashes must be captured by the completed figure runs, not
    populated with whichever files happen to exist when the manifest is made.
    Run evidence remains linked separately from those recorded input hashes.
    """
    if previous is None:
        previous = json.loads(MANIFEST.read_text())
    previous = deepcopy(previous)
    runs = deepcopy(ledger.get("runs", []))
    if not runs:
        raise ValueError("A partial refresh requires at least one recorded figure run")

    outputs = deepcopy(previous["generated_outputs"])
    retired = ledger.get('retired_outputs', {})
    for name, archived in retired.items():
        if name not in outputs:
            raise ValueError(f'Retired output has no prior provenance: {name}')
        archive = resolve_recorded_path(archived)
        if not archive.is_file() or _sha256(archive) != outputs[name]['sha256']:
            raise ValueError(f'Retired output archive differs from prior generation: {name}')
        if (FIGURE_DIR / name).exists():
            raise ValueError(f'Retired output is still in the active figure directory: {name}')
        del outputs[name]
    updated: set[str] = set()
    identifiers: set[str] = set()
    sources: dict[str, str] = {}
    for run in runs:
        identifier = run.get("id")
        if not isinstance(identifier, str) or not identifier or identifier in identifiers:
            raise ValueError("Figure runs require unique, nonempty ids")
        identifiers.add(identifier)
        if not run.get("drivers") or not run.get("evidence") or not run.get("outputs"):
            raise ValueError(f"Run {identifier} needs drivers, evidence, and captured outputs")
        captured_sources = run.get("sources", {})
        for driver in run["drivers"]:
            if driver not in captured_sources:
                raise ValueError(f"Driver has no captured source hash: {driver}")
        for name, expected in captured_sources.items():
            path = resolve_recorded_path(name)
            if not path.is_file() or _sha256(path) != expected:
                raise ValueError(f"Recorded run source changed or missing: {name}")
            sources[name] = expected
        run["evidence_sha256"] = {}
        for name in run["evidence"]:
            path = resolve_recorded_path(name)
            if not path.is_file():
                raise FileNotFoundError(f"Missing run evidence: {name}")
            run["evidence_sha256"][name] = _sha256(path)
        for name, expected in run["outputs"].items():
            if Path(name).name != name or not name.endswith(".pdf"):
                raise ValueError(f"Figure outputs must be PDF basenames: {name}")
            if name in updated:
                raise ValueError(f"Figure appears in more than one regeneration run: {name}")
            path = FIGURE_DIR / name
            if not path.is_file() or _sha256(path) != expected:
                raise ValueError(f"Recorded regenerated output changed or missing: {name}")
            outputs[name] = {"sha256": expected, "bytes": path.stat().st_size}
            updated.add(name)

    preserved = sorted(set(previous["generated_outputs"]) - updated - set(retired))
    for name in preserved:
        path = FIGURE_DIR / name
        if not path.is_file() or _sha256(path) != outputs[name]["sha256"]:
            raise ValueError(f"Unlisted figure changed since its prior generation: {name}")
    notebook = json.loads(NOTEBOOK.read_text())
    missing = set(_expected_pdf_names(notebook)) - set(outputs)
    if missing:
        raise ValueError(f"Notebook outputs have no generation provenance: {sorted(missing)}")

    return {
        "schema_version": 2,
        "provenance_mode": "partial_regeneration",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "generator": str(Path(__file__).resolve().relative_to(ROOT)),
        "git_head": _git_head(),
        "notebook_execution": {
            "path": str(NOTEBOOK.relative_to(ROOT)),
            "mode": "not_reexecuted",
            "note": "Standalone drivers regenerated the listed outputs; notebook execution counts and outputs are historical.",
        },
        "cmb_noise_policy": previous["cmb_noise_policy"],
        "sources": sources,
        "regeneration_runs": runs,
        "preserved_outputs": preserved,
        "retired_outputs": retired,
        "historical_provenance": previous,
        "generated_outputs": outputs,
        "legacy_unmanaged_pdfs": sorted(
            path.name for path in FIGURE_DIR.glob("*.pdf") if path.name not in outputs
        ),
    }


def validate_manifest(manifest: dict) -> list[str]:
    """Check recorded provenance without blessing stale outputs with new hashes."""
    issues = []
    for name, expected in manifest["sources"].items():
        path = resolve_recorded_path(name)
        if not path.is_file() or _sha256(path) != expected:
            issues.append(f"source changed or missing: {name}")
    for name, metadata in manifest["generated_outputs"].items():
        path = FIGURE_DIR / name
        if not path.is_file() or _sha256(path) != metadata["sha256"]:
            issues.append(f"output changed or missing: {name}")
    notebook = json.loads(NOTEBOOK.read_text())
    expected_outputs = set(_expected_pdf_names(notebook))
    for name in sorted(expected_outputs - set(manifest["generated_outputs"])):
        issues.append(f"notebook output absent from manifest: {name}")
    if manifest.get("provenance_mode") == "partial_regeneration":
        prior_outputs = manifest["historical_provenance"]["generated_outputs"]
        covered = set(manifest["preserved_outputs"])
        for name in manifest["preserved_outputs"]:
            if manifest["generated_outputs"].get(name) != prior_outputs.get(name):
                issues.append(f"preserved output provenance changed: {name}")
        for run in manifest["regeneration_runs"]:
            for name, expected in run["evidence_sha256"].items():
                path = resolve_recorded_path(name)
                if not path.is_file() or _sha256(path) != expected:
                    issues.append(f"run evidence changed or missing: {name}")
            for name, expected in run["outputs"].items():
                if name in covered:
                    issues.append(f"output has conflicting generation records: {name}")
                covered.add(name)
                if manifest["generated_outputs"].get(name, {}).get("sha256") != expected:
                    issues.append(f"output differs from recorded run: {name}")
        for name in sorted(set(manifest["generated_outputs"]) - covered):
            issues.append(f"output has no generation record: {name}")
        return issues
    for index, cell in enumerate(notebook["cells"]):
        if cell.get("cell_type") == "code" and cell.get("execution_count") is None:
            issues.append(f"unexecuted notebook cell: {index}")
        if any(output.get("output_type") == "error" for output in cell.get("outputs", [])):
            issues.append(f"notebook execution error in cell: {index}")
    return issues


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="validate existing provenance without rewriting it")
    mode.add_argument("--full-notebook", action="store_true", help="record a completed full notebook execution")
    mode.add_argument("--partial", type=Path, metavar="LEDGER", help="record explicitly documented standalone figure runs")
    args = parser.parse_args()
    if args.check:
        issues = validate_manifest(json.loads(MANIFEST.read_text()))
        print("\n".join(issues) if issues else "Recorded figure provenance checks passed")
        raise SystemExit(1 if issues else 0)
    manifest = (build_partial_manifest(json.loads(args.partial.read_text()))
                if args.partial else build_manifest())
    with tempfile.NamedTemporaryFile(
        "w", dir=FIGURE_DIR, prefix="generation_manifest.", suffix=".tmp", delete=False
    ) as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True)
        stream.write("\n")
        temporary = Path(stream.name)
    temporary.replace(MANIFEST)
    print(f"Wrote {MANIFEST} with {len(manifest['generated_outputs'])} generated PDFs")


if __name__ == "__main__":
    main()
