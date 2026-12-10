import ast
import copy
import csv
import json
from pathlib import Path
import re

import numpy as np

from core.redshift_ordering import (
    redshift_axis_signature,
    redshift_axis_signatures,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

ACTIVE_NOTEBOOKS = {
    Path("QLFmodel/bubble distribution tests.ipynb"),
    Path("test_notebooks/bubble_profile_tests.ipynb"),
    Path("QLFmodel/qc/qlf kendrick.ipynb"),
    Path("test_notebooks/paper figures.ipynb"),
    Path("test_notebooks/sorini reproduction.ipynb"),
}

# Every active code cell that owns or accepts a directed redshift vector.
# Cells that only receive a scalar z, or mixed parameter tuples such as
# ``(z, alpha)``, deliberately do not appear here.
SIGNED_VECTOR_CELLS = {
    Path("QLFmodel/bubble distribution tests.ipynb"): {7},
    Path("test_notebooks/bubble_profile_tests.ipynb"): {2, 3, 8},
    Path("test_notebooks/paper figures.ipynb"): {4, 5, 8, 9, 10, 18, 21, 22, 23, 25},
    Path("test_notebooks/sorini reproduction.ipynb"): {
        0,
        1,
        3,
        11,
        12,
        13,
    },
}


def _read_notebook(relative_path):
    return json.loads((PROJECT_ROOT / relative_path).read_text())


def test_notebook_inventory_is_complete_and_every_code_cell_parses(maintained_source_inventory):
    inventory = maintained_source_inventory(PROJECT_ROOT)
    discovered = inventory.discovered_notebooks
    assert discovered == ACTIVE_NOTEBOOKS
    assert {path.relative_to(PROJECT_ROOT) for path in inventory.notebook_paths} == ACTIVE_NOTEBOOKS

    for relative_path in discovered:
        notebook = _read_notebook(relative_path)
        assert notebook["nbformat"] == 4
        for cell_index, cell in enumerate(notebook["cells"]):
            if cell.get("cell_type") != "code":
                continue
            source = "".join(cell.get("source", []))
            try:
                ast.parse(source)
            except SyntaxError as error:
                raise AssertionError(
                    f"{relative_path}, code cell {cell_index} does not parse"
                ) from error


def test_maintained_source_inventory_excludes_only_reviewed_local_artifacts(
    tmp_path, maintained_source_inventory,
):
    python_files = {
        Path("core/model.py"), Path("QLFmodel/model.py"),
        Path("forecasts/model.py"), Path("test_notebooks/generate_manifest.py"),
        Path("forecasts/examples/adopt_rubin_lbg.py"),
    }
    local_scripts = {
        Path(f"forecasts/{name}.py")
        for name in (
            "adopt_rubin_lbg", "adopt_rubin_uv_lf", "build_ionization_density_note",
            "completion_snr_figure", "record_allowed_tq6_figures", "record_rubin_uv_figures",
            "rubin_lbg_figure_ledger", "update_rubin_lbg_text", "update_rubin_uv_text",
        )
    }
    private_files = local_scripts | {
        Path("halo model tests.ipynb"),
        Path("snr_candidate_execution.ipynb"), Path("figures/old_generator.py"),
        Path("tests/example.py"), Path("unmaintained.py"),
    }
    for directory in ("output", "tmp", "paper", ".git", "__pycache__", ".ipynb_checkpoints"):
        for prefix in (Path(directory), Path("forecasts") / directory):
            private_files.update({prefix / "old.py", prefix / "old.ipynb"})

    def populate(root, paths):
        for relative in paths:
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("")

    public_root, local_root = tmp_path / "public", tmp_path / "local"
    populate(public_root, python_files | ACTIVE_NOTEBOOKS)
    populate(local_root, python_files | ACTIVE_NOTEBOOKS | private_files)
    for root in (public_root, local_root):
        inventory = maintained_source_inventory(root)
        assert {path.relative_to(root) for path in inventory.python_paths} == python_files
        assert {path.relative_to(root) for path in inventory.notebook_paths} == ACTIVE_NOTEBOOKS
        assert inventory.discovered_notebooks == ACTIVE_NOTEBOOKS

    # An unexpected public notebook and a missing required one must be visible.
    added = Path("forecasts/new_example.ipynb")
    populate(local_root, {added})
    missing = Path("test_notebooks/paper figures.ipynb")
    (local_root / missing).unlink()
    assert maintained_source_inventory(local_root).discovered_notebooks == (
        ACTIVE_NOTEBOOKS - {missing}
    ) | {added}


def test_every_active_notebook_vector_boundary_is_signed():
    for relative_path, cell_indices in SIGNED_VECTOR_CELLS.items():
        notebook = _read_notebook(relative_path)
        for cell_index in cell_indices:
            source = "".join(notebook["cells"][cell_index].get("source", []))
            assert "redshift_axis_signature" in source, (
                f"{relative_path}, code cell {cell_index} owns a redshift vector "
                "but does not validate its axis"
            )

    scalar_notebook = _read_notebook(Path("QLFmodel/qc/qlf kendrick.ipynb"))
    scalar_source = "\n".join(
        "".join(cell.get("source", [])) for cell in scalar_notebook["cells"]
    )
    assert "qlf_z3.txt" in scalar_source
    assert "qlf_z6.txt" in scalar_source
    assert "z_values" not in scalar_source
    assert "zarray" not in scalar_source


def test_notebook_redshift_slice_rebuilds_all_dependent_state():
    notebook = _read_notebook(Path("test_notebooks/bubble_profile_tests.ipynb"))
    cell_tree = ast.parse("".join(notebook["cells"][8]["source"]))
    function = next(
        node
        for node in cell_tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "select_redshift_slice"
    )
    namespace = {
        "copy": copy,
        "np": np,
        "redshift_axis_signatures": redshift_axis_signatures,
    }
    exec(compile(ast.Module(body=[function], type_ignores=[]), "<notebook>", "exec"), namespace)

    class Model:
        pass

    model = Model()
    model.z = np.array([4.0, 3.0, 2.0])
    model.xe = np.array([0.1, 0.2, 0.3])
    model.F = np.array([0.9, 0.8, 0.7])
    model.xtot = np.array([0.9, 0.91, 0.92])
    model.n_m = np.array([1.0, 2.0, 3.0])
    model.X_poisson = np.array([0.2, 0.3, 0.4])
    model.xe_poisson = np.array([0.18, 0.26, 0.33])
    model._bubble_R_norm = np.array([4.0, 5.0, 6.0])
    for name in (
        "V_values",
        "R_values",
        "PV0",
        "PR0",
        "R_eff",
        "V_eff",
        "dR_eff",
        "PR",
        "dndm",
        "dndlogm",
        "b",
    ):
        setattr(model, name, np.arange(12.0).reshape(3, 4))
    for name in (
        "_window_cache",
        "_r_integral_cache",
        "_beta_he_cache",
        "_pge1h_cache",
        "_pge2h_cache",
        "_galaxy_kernel_cache",
    ):
        setattr(model, name, {"stale": np.ones((3, 2))})
    model.redshift_signatures = {
        "stale": redshift_axis_signature(model.xe, model.z)
    }

    sliced, index = namespace["select_redshift_slice"](model, 3.1)

    assert index == 1
    np.testing.assert_array_equal(sliced.z, [3.0])
    assert model.z.shape == (3,)
    assert sliced._bubble_R_norm.shape == (1,)
    assert sliced.PV0.shape == (1, 4)
    assert sliced.b.shape == (1, 4)
    assert all(
        not getattr(sliced, cache_name)
        for cache_name in (
            "_window_cache",
            "_r_integral_cache",
            "_beta_he_cache",
            "_pge1h_cache",
            "_pge2h_cache",
        )
    )
    assert "stale" not in sliced.redshift_signatures
    assert all(
        signature.redshifts == (3.0,)
        and signature.orientation == 0
        for signature in sliced.redshift_signatures.values()
    )


def test_paper_figure_bubble_lifetime_labels_match_the_csv_metadata():
    from forecasts.paper.lifetime_benchmark import LOG10_TQ_YR

    notebook = _read_notebook(Path("test_notebooks/paper figures.ipynb"))
    constants_tree = ast.parse("".join(notebook["cells"][14]["source"]))
    names = {"BUBBLE_FIDUCIAL_C", "BUBBLE_FIDUCIAL_TQ_LOG10_YR",
             "BUBBLE_FIDUCIAL_ALPHA", "BUBBLE_MASS_FILE_LABEL"}
    assignments = [node for node in constants_tree.body if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id in names
                           for target in node.targets)]
    namespace = {"LOG10_TQ_YR": LOG10_TQ_YR}
    exec(compile(ast.Module(body=assignments, type_ignores=[]),
                 "<bubble constants>", "exec"), namespace)
    assert namespace["BUBBLE_FIDUCIAL_TQ_LOG10_YR"] == LOG10_TQ_YR
    namespace["xgfs"] = [None] * 7
    exec(compile("".join(notebook["cells"][16]["source"]).split("figure5_curves")[0],
                 "<bubble radius cases>", "exec"), namespace)

    cases = namespace["BUBBLE_RADIUS_CASES"]
    assert cases
    for case in cases:
        with (PROJECT_ROOT / case["data_file"]).open(newline="") as stream:
            first_row = next(csv.DictReader(stream))

        assert int(round(np.log10(float(first_row["tq"])))) == case["log_tq"]
        assert int(first_row["C"]) == case["C"]
        label_match = re.match(r"\$t_q=10\^\{(\d+)\}\$ yr", case["label"])
        assert label_match is not None
        assert int(label_match.group(1)) == case["log_tq"]


def test_paper_figure_weighted_qlf_uses_per_ln_luminosity_normalization():
    notebook = _read_notebook(Path("test_notebooks/paper figures.ipynb"))
    cell_tree = ast.parse("".join(notebook["cells"][4]["source"]))
    function = next(
        node
        for node in cell_tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "plot_weighted_qlf"
    )
    weighted_assignment = next(
        node
        for node in ast.walk(function)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "weighted"
            for target in node.targets
        )
    )

    expression = ast.Expression(weighted_assignment.value)
    phi = np.array([2.0, 3.0])
    luminosity = np.array([5.0, 7.0])
    evaluated = eval(
        compile(expression, "<test_notebooks/paper figures.ipynb>", "eval"),
        {"np": np},
        {"phi": phi, "L": luminosity, "L_sun": 2.0},
    )

    np.testing.assert_allclose(evaluated, phi * luminosity / 2.0)
    assert "log" not in {node.attr for node in ast.walk(expression) if isinstance(node, ast.Attribute)}
