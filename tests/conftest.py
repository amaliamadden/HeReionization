"""Shared inventory for checks of the maintained scientific source files."""

from pathlib import Path
from types import SimpleNamespace

import pytest


_RETAINED_NOTEBOOKS = frozenset({
    Path("QLFmodel/bubble distribution tests.ipynb"),
    Path("test_notebooks/bubble_profile_tests.ipynb"),
    Path("QLFmodel/qc/qlf kendrick.ipynb"),
    Path("test_notebooks/paper figures.ipynb"),
    Path("test_notebooks/sorini reproduction.ipynb"),
})
_EXCLUDED_NOTEBOOKS = frozenset({
    Path("halo model tests.ipynb"),
    Path("snr_candidate_execution.ipynb"),
})
_LOCAL_ONLY_SCRIPTS = frozenset({
    Path("forecasts/adopt_rubin_lbg.py"),
    Path("forecasts/adopt_rubin_uv_lf.py"),
    Path("forecasts/build_ionization_density_note.py"),
    Path("forecasts/completion_snr_figure.py"),
    Path("forecasts/record_allowed_tq6_figures.py"),
    Path("forecasts/record_rubin_uv_figures.py"),
    Path("forecasts/rubin_lbg_figure_ledger.py"),
    Path("forecasts/update_rubin_lbg_text.py"),
    Path("forecasts/update_rubin_uv_text.py"),
})
_EXCLUDED_DIRECTORIES = {
    "output", "tmp", "paper", ".git", "__pycache__", ".ipynb_checkpoints",
}


def _maintained_source_inventory(root):
    root = Path(root)

    def included(path):
        relative = path.relative_to(root)
        return (not _EXCLUDED_DIRECTORIES.intersection(relative.parts[:-1])
                and relative not in _LOCAL_ONLY_SCRIPTS)

    python_paths = {
        path
        for directory in ("core", "QLFmodel", "forecasts")
        for path in (root / directory).rglob("*.py")
        if included(path)
    }
    manifest_generator = root / "test_notebooks/generate_manifest.py"
    if manifest_generator.is_file():
        python_paths.add(manifest_generator)
    discovered_notebooks = {
        path.relative_to(root)
        for path in root.rglob("*.ipynb")
        if included(path)
        and path.relative_to(root) not in _EXCLUDED_NOTEBOOKS
    }
    return SimpleNamespace(
        python_paths=tuple(sorted(python_paths)),
        notebook_paths=tuple(root / path for path in sorted(_RETAINED_NOTEBOOKS)),
        discovered_notebooks=discovered_notebooks,
    )


@pytest.fixture(scope="session")
def maintained_source_inventory():
    """Build the same reviewed inventory for a working tree or a public tree."""
    return _maintained_source_inventory
