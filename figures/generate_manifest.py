"""Create a provenance manifest for figures produced by paper figures.ipynb."""

from __future__ import annotations

import ast
import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FIGURE_DIR = ROOT / "figures"
NOTEBOOK = ROOT / "paper figures.ipynb"
MANIFEST = FIGURE_DIR / "generation_manifest.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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
        ROOT / "analysis" / "pge_bandpowers.py",
        ROOT / "analysis" / "gas_completion.py",
        ROOT / "analysis" / "gas_smoothing_figure.py",
        ROOT / "analysis" / "bandpower_plotting.py",
        ROOT / "analysis" / "plotstyle.py",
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


def validate_manifest(manifest: dict) -> list[str]:
    """Check recorded provenance without blessing stale outputs with new hashes."""
    issues = []
    for name, expected in manifest["sources"].items():
        path = ROOT / name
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
    for index, cell in enumerate(notebook["cells"]):
        if cell.get("cell_type") == "code" and cell.get("execution_count") is None:
            issues.append(f"unexecuted notebook cell: {index}")
        if any(output.get("output_type") == "error" for output in cell.get("outputs", [])):
            issues.append(f"notebook execution error in cell: {index}")
    return issues


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="validate existing provenance without rewriting it")
    args = parser.parse_args()
    if args.check:
        issues = validate_manifest(json.loads(MANIFEST.read_text()))
        print("\n".join(issues) if issues else "Figure provenance is current")
        raise SystemExit(1 if issues else 0)
    manifest = build_manifest()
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
