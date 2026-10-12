import hashlib
import json
from copy import deepcopy
from pathlib import Path

import pytest

import figures.generate_manifest as manifest_tools
from figures.generate_manifest import build_partial_manifest, validate_manifest


ROOT = Path(__file__).resolve().parents[1]


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_figure_manifest_matches_recorded_generation():
    manifest = json.loads((ROOT / "figures" / "generation_manifest.json").read_text())

    execution = manifest["notebook_execution"]
    if manifest.get("provenance_mode") == "partial_regeneration":
        assert execution["mode"] == "not_reexecuted"
        assert manifest["regeneration_runs"]
        assert manifest["historical_provenance"]
    else:
        assert execution["executed_code_cells"] == execution["code_cells"]
        assert execution["errors"] == []
    assert "intentionally not used" in manifest["cmb_noise_policy"]
    assert "SNR.pdf" in manifest["generated_outputs"]
    assert validate_manifest(manifest) == [], "Figures must be rerun before refreshing provenance"

    for name, metadata in manifest["generated_outputs"].items():
        path = ROOT / "figures" / name
        assert path.is_file()
        assert path.stat().st_size == metadata["bytes"]
        assert _sha256(path) == metadata["sha256"]


@pytest.fixture
def partial_run(tmp_path, monkeypatch):
    figure_dir = tmp_path / "figures"
    figure_dir.mkdir()
    notebook = tmp_path / "paper figures.ipynb"
    notebook.write_text(json.dumps({"cells": [{
        "cell_type": "code", "execution_count": None, "outputs": [],
        "source": ['savefig("unchanged.pdf")\nsavefig("forecast.pdf")\n'],
    }]}))
    driver = tmp_path / "driver.py"
    driver.write_text("new survey inputs\n")
    evidence = tmp_path / "run.json"
    evidence.write_text('{"run_completed": true}\n')
    for name in ("unchanged.pdf", "forecast.pdf"):
        (figure_dir / name).write_bytes(b"previous PDF")
    previous = {
        "schema_version": 1,
        "sources": {"driver.py": "historical-source-hash"},
        "notebook_execution": {"code_cells": 1, "executed_code_cells": 1, "errors": []},
        "cmb_noise_policy": "Other CMB noise curves are intentionally not used.",
        "generated_outputs": {
            name: {"sha256": _sha256(figure_dir / name), "bytes": (figure_dir / name).stat().st_size}
            for name in ("unchanged.pdf", "forecast.pdf")
        },
    }
    (figure_dir / "forecast.pdf").write_bytes(b"regenerated PDF")
    ledger = {"runs": [{
        "id": "forecast", "drivers": ["driver.py"], "evidence": ["run.json"],
        "sources": {"driver.py": _sha256(driver)},
        "outputs": {"forecast.pdf": _sha256(figure_dir / "forecast.pdf")},
        "execution": "standalone_driver", "notebook_cells": [0],
        "numerical_resolution": {"short_mode_bins": 56},
    }]}
    monkeypatch.setattr(manifest_tools, "ROOT", tmp_path)
    monkeypatch.setattr(manifest_tools, "FIGURE_DIR", figure_dir)
    monkeypatch.setattr(manifest_tools, "NOTEBOOK", notebook)
    monkeypatch.setattr(manifest_tools, "__file__", str(figure_dir / "generate_manifest.py"))
    monkeypatch.setattr(manifest_tools, "_git_head", lambda: "test-head")
    return tmp_path, previous, ledger


def test_partial_refresh_preserves_history_without_claiming_notebook_execution(partial_run):
    _, previous, ledger = partial_run
    original = deepcopy(previous)
    manifest = build_partial_manifest(ledger, previous)

    assert previous == original
    assert manifest["historical_provenance"] == original
    assert manifest["preserved_outputs"] == ["unchanged.pdf"]
    assert manifest["generated_outputs"]["unchanged.pdf"] == original["generated_outputs"]["unchanged.pdf"]
    assert manifest["notebook_execution"]["mode"] == "not_reexecuted"
    assert manifest["regeneration_runs"][0]["numerical_resolution"] == {"short_mode_bins": 56}
    assert validate_manifest(manifest) == []


def test_partial_refresh_rejects_unlisted_changed_outputs(partial_run):
    root, previous, ledger = partial_run
    (root / "figures/unchanged.pdf").write_bytes(b"unrecorded replacement")
    with pytest.raises(ValueError, match="Unlisted figure changed"):
        build_partial_manifest(ledger, previous)


@pytest.mark.parametrize("changed", ["driver.py", "figures/forecast.pdf"])
def test_partial_refresh_rejects_changes_after_run_capture(partial_run, changed):
    root, previous, ledger = partial_run
    (root / changed).write_bytes(b"changed after completed run")
    with pytest.raises(ValueError, match="Recorded .* changed or missing"):
        build_partial_manifest(ledger, previous)


def test_partial_validation_detects_changed_evidence_and_preserved_provenance(partial_run):
    root, previous, ledger = partial_run
    manifest = build_partial_manifest(ledger, previous)
    (root / "run.json").write_text("changed evidence")
    manifest["generated_outputs"]["unchanged.pdf"]["bytes"] += 1
    issues = validate_manifest(manifest)
    assert "run evidence changed or missing: run.json" in issues
    assert "preserved output provenance changed: unchanged.pdf" in issues


def test_partial_refresh_requires_driver_hash_and_unique_output_assignment(partial_run):
    _, previous, ledger = partial_run
    missing_driver = deepcopy(ledger)
    missing_driver["runs"][0]["sources"] = {}
    with pytest.raises(ValueError, match="Driver has no captured source hash"):
        build_partial_manifest(missing_driver, previous)
    duplicate = deepcopy(ledger["runs"][0])
    duplicate["id"] = "duplicate-output"
    ledger["runs"].append(duplicate)
    with pytest.raises(ValueError, match="more than one regeneration run"):
        build_partial_manifest(ledger, previous)


def test_executed_snapshot_must_match_the_captured_run_digest(tmp_path, monkeypatch):
    from analysis import survey_figure_ledger as ledger_tools
    monkeypatch.setattr(ledger_tools, "ROOT", tmp_path)
    snapshot = tmp_path / "executed.json"
    snapshot.write_text(json.dumps({"0": "first()", "2": "second()"}))
    expected = hashlib.sha256(b"first()\nsecond()").hexdigest()
    assert ledger_tools.definition_snapshot("executed.json", expected, [0, 2]) == {
        "executed.json": _sha256(snapshot)}
    snapshot.write_text(json.dumps({"0": "changed()", "2": "second()"}))
    with pytest.raises(ValueError, match="snapshot does not match"):
        ledger_tools.definition_snapshot("executed.json", expected, [0, 2])


def test_ledger_assembler_rejects_incomplete_runs(monkeypatch):
    from analysis import survey_figure_ledger as ledger_tools
    monkeypatch.setattr(ledger_tools, "read", lambda name: {"broad_figures_complete": True})
    with pytest.raises(ValueError, match="Redshift figures are incomplete"):
        ledger_tools.assemble_ledger()


@pytest.mark.parametrize("state", ["unchanged", "changed", "missing", "original_reappears"])
def test_retired_figure_relocation_preserves_recorded_hash_checks(partial_run, state):
    root, previous, ledger = partial_run
    original = root / "output/old-run/unchanged.pdf"
    relocated = root / "figures/archive/output/old-run/unchanged.pdf"
    relocated.parent.mkdir(parents=True)
    (root / "figures/unchanged.pdf").rename(relocated)
    original_name = str(original.relative_to(root))
    alias = {
        "old_path": original_name,
        "new_path": str(relocated.relative_to(root)),
        "sha256": _sha256(relocated),
        "bytes": relocated.stat().st_size,
    }
    (root / "figures/relocations.json").write_text(json.dumps({"aliases": [alias]}))
    ledger["retired_outputs"] = {"unchanged.pdf": original_name}
    (root / "paper figures.ipynb").write_text(json.dumps({"cells": [{
        "cell_type": "code", "execution_count": None, "outputs": [],
        "source": ['savefig("forecast.pdf")\n'],
    }]}))
    saved_previous = deepcopy(previous)
    if state == "changed":
        relocated.write_bytes(b"different figure")
    elif state == "missing":
        relocated.unlink()
    elif state == "original_reappears":
        original.parent.mkdir(parents=True)
        original.write_bytes(b"stale file at the original location")

    if state == "unchanged":
        manifest = build_partial_manifest(ledger, previous)
        assert manifest["retired_outputs"] == {"unchanged.pdf": original_name}
        assert manifest["historical_provenance"] == saved_previous
        assert validate_manifest(manifest) == []
    else:
        with pytest.raises(ValueError, match="Retired output archive differs"):
            build_partial_manifest(ledger, previous)
    assert previous == saved_previous


def test_relocated_figure_evidence_keeps_its_original_hash(tmp_path, monkeypatch):
    monkeypatch.setattr(manifest_tools, "ROOT", tmp_path)
    monkeypatch.setattr(manifest_tools, "FIGURE_DIR", tmp_path / "figures")
    notebook = tmp_path / "notebook.ipynb"
    notebook.write_text(json.dumps({"cells": []}))
    monkeypatch.setattr(manifest_tools, "NOTEBOOK", notebook)
    figure = tmp_path / "figures/archive/preview.png"
    figure.parent.mkdir(parents=True)
    figure.write_bytes(b"recorded preview")
    old_path = "output/run/preview.png"
    (tmp_path / "figures/relocations.json").write_text(json.dumps({"aliases": [{
        "old_path": old_path, "new_path": "figures/archive/preview.png",
        "sha256": _sha256(figure), "bytes": figure.stat().st_size,
    }]}))
    manifest = {"sources": {old_path: _sha256(figure)}, "generated_outputs": {}}
    assert validate_manifest(manifest) == []
    figure.write_bytes(b"modified preview")
    assert validate_manifest(manifest) == [f"source changed or missing: {old_path}"]
