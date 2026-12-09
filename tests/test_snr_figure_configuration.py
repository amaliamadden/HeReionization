import json
import re
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "test_notebooks/paper figures.ipynb"


def _snr_source():
    notebook = json.loads(NOTEBOOK.read_text())
    heading_index = next(
        index
        for index, cell in enumerate(notebook["cells"])
        if cell.get("cell_type") == "markdown"
        and "".join(cell.get("source", [])).strip() == "## SNR"
    )
    return "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"][heading_index + 1 :]
    )


def test_paper_figure_copy_uses_selected_names_and_checks_inputs_first(tmp_path):
    from forecasts.figures.plotstyle import copy_to_paper

    source = tmp_path / 'generated'
    paper = tmp_path / 'paper'
    source.mkdir()
    paper.mkdir()
    (source / 'first.pdf').write_bytes(b'first figure')
    names = {'first.pdf': 'first_simple.pdf', 'second.pdf': 'second.pdf'}
    with pytest.raises(FileNotFoundError):
        copy_to_paper(source, names, paper)
    assert not list(paper.iterdir())
    (source / 'second.pdf').write_bytes(b'second figure')
    copy_to_paper(source, names, paper)
    assert (paper / 'first_simple.pdf').read_bytes() == b'first figure'
    assert (paper / 'second.pdf').read_bytes() == b'second figure'


def test_paper_bandpower_destinations_match_the_manuscript():
    from forecasts.paper.simple_noise_forecast import PAPER_FIGURES

    assert set(PAPER_FIGURES.values()) == {
        f'{name}.pdf' for name in (
            'pge_reion_vro_aso_goal_fg_simple', 'pge_vro_aso_goal_fg_combined_simple',
            'pge_z_vro_aso_goal_fg_simple', 'pge_reion_mm_aso_goal_fg_simple',
            'pge_mm_aso_goal_fg_combined_simple', 'pge_z_mm_aso_goal_fg_simple',
            'pge_reion_mm_hd_fg', 'pge_mm_hd_fg_combined', 'pge_z_mm_hd_fg',
        )
    }


def test_snr_candidates_use_requested_fiducials_and_ranges():
    from forecasts.paper.lifetime_benchmark import LOG10_TQ_YR

    source = _snr_source()

    assert "SNR_TQ_LOG10_VALUES = np.arange(4, 9" in source
    assert LOG10_TQ_YR == 5
    assert "SNR_HEADLINE = (LOG10_TQ_YR, 2, 2.3)" in source
    assert "SNR_ALLOWED_HISTORIES = [(2.0, 2), (2.0, 3), (2.0, 4), (2.0, 5), (2.3, 1), (2.3, 2)]" in source
    assert "SNR_PARAMETER_TRIPLES" in source
    assert "values.min(axis=0)" in source
    assert "values.max(axis=0)" in source


def test_snr_candidates_exclude_cmb_s4_and_have_four_outputs():
    source = _snr_source()

    assert "CMB_S4" not in source.replace(
        "assert all(case['cmb'] is not CMB_S4 for case in SNR_CASES.values())", ""
    )
    filenames = set(re.findall(r"SNR_(?:MM_CMB_HD|VRO_CMB_SO)_(?:vary_tq|allowed_histories_tq6)\.pdf", source))
    assert filenames == {
        "SNR_MM_CMB_HD_vary_tq.pdf",
        "SNR_VRO_CMB_SO_vary_tq.pdf",
        "SNR_MM_CMB_HD_allowed_histories_tq6.pdf",
        "SNR_VRO_CMB_SO_allowed_histories_tq6.pdf",
    }



def test_all_required_bubble_grids_exist():
    required = {(log_tq, 2, 2.3) for log_tq in range(4, 9)}
    required |= {(4, C, alpha) for alpha, C in [(2.0, 2), (2.0, 3), (2.0, 4), (2.0, 5), (2.3, 1), (2.3, 2)]}

    missing = []
    for log_tq, C, alpha in sorted(required):
        for mass in (10.0, 10.5, 11.0, 11.5, 12.0, 12.5, 13.0):
            path = (
                ROOT
                / "QLFmodel"
                / "data_files"
                / f"Nb_tq_{log_tq}_Me_{mass}_C_{C}_alpha_{alpha:.1f}.csv"
            )
            if not path.is_file():
                missing.append(str(path.relative_to(ROOT)))

    assert missing == []
