"""Check notebook output routing without importing or executing the science."""

import ast
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
FIGURE_NOTEBOOKS = (
    ("test_notebooks/paper figures.ipynb", 0, "output_folder", "test_notebooks/figures"),
    ("test_notebooks/bubble_profile_tests.ipynb", 1, "OUTPUT_DIR",
     "test_notebooks/figures/bubble_profiles"),
    ("test_notebooks/sorini reproduction.ipynb", 0, "get_output_dir",
     "test_notebooks/figures/sorini"),
)


def _path_setup_namespace(notebook, cell_index):
    """Execute only the notebook's stdlib root/output setup and path helpers."""
    cells = json.loads((ROOT / notebook).read_text())["cells"]
    tree = ast.parse("".join(cells[cell_index]["source"]))
    root_names = {"REPO_ROOT", "REDSHIFT_REPO_ROOT"}
    path_names = root_names | {"_start", "SORINI_DIR", "OUTPUT_DIR", "output_folder"}
    helper_names = {"find_repo_root", "resolve_output_dir", "get_output_dir"}
    statements = []
    for node in tree.body:
        if isinstance(node, ast.Import) and all(
            alias.name in {"os", "sys"} for alias in node.names
        ):
            statements.append(node)
        elif isinstance(node, ast.ImportFrom) and node.module == "pathlib":
            statements.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id in path_names
            for target in node.targets
        ):
            statements.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in helper_names:
            statements.append(node)
        elif isinstance(node, ast.If) and any(
            isinstance(child, ast.Name) and child.id in root_names
            for child in ast.walk(node.test)
        ):
            statements.append(node)
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            function = node.value.func
            if (isinstance(function, ast.Attribute)
                    and isinstance(function.value, ast.Name)
                    and function.value.id == "os"
                    and function.attr in {"chdir", "makedirs"}):
                statements.append(node)

    namespace = {}
    exec(compile(ast.Module(body=statements, type_ignores=[]),
                 f"{notebook}:path setup", "exec"), namespace)
    return namespace


@pytest.mark.parametrize("start", ("root", "notebook_directory", "nested"))
@pytest.mark.parametrize("notebook,cell_index,variable,relative_output", FIGURE_NOTEBOOKS)
def test_notebook_figures_resolve_under_repository_root(
    tmp_path, monkeypatch, start, notebook, cell_index, variable, relative_output,
):
    root = tmp_path / "checkout"
    (root / "core").mkdir(parents=True)
    (root / "QLFmodel").mkdir()
    launch_directory = {
        "root": root,
        "notebook_directory": root / Path(notebook).parent,
        "nested": root / "QLFmodel" / "nested" / "session",
    }[start]
    launch_directory.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(launch_directory)
    monkeypatch.setattr(sys, "path", sys.path.copy())

    namespace = _path_setup_namespace(notebook, cell_index)
    value = namespace[variable]
    output = Path(value() if callable(value) else value)
    assert output == root / relative_output
    assert output.is_absolute()
    assert output.is_dir()
    if notebook == "test_notebooks/paper figures.ipynb":
        # Its existing table and cache paths also rely on the root working directory.
        assert Path.cwd() == root


@pytest.mark.parametrize("notebook,cell_index,variable,relative_output", FIGURE_NOTEBOOKS)
def test_notebook_figure_setup_rejects_an_unrelated_working_directory(
    tmp_path, monkeypatch, notebook, cell_index, variable, relative_output,
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    with pytest.raises((RuntimeError, FileNotFoundError), match="repo(?:sitory)? root"):
        _path_setup_namespace(notebook, cell_index)
    assert not (tmp_path / "figures").exists()
