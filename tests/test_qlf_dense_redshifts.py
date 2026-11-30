from pathlib import Path
import hashlib
import json

import numpy as np
import pytest

import QLFmodel.qlf_interpolated as qlf


def test_all_supplied_qlf_redshift_slices_are_loaded():
    expected = np.round(np.arange(2.0, 6.0 + 0.1, 0.2), 1)
    np.testing.assert_array_equal(qlf.redshifts, expected)
    assert len(qlf.filenames) == 21
    assert all(Path(filename).is_file() for filename in qlf.filenames)


def test_interpolator_recovers_every_supplied_qlf_table_exactly():
    for redshift, expected_phi in zip(qlf.redshifts, qlf.all_dPhi):
        recovered = qlf.dPhi_interpolator(
            (
                np.full_like(qlf.all_LB[0], redshift),
                qlf.all_LB[0],
            )
        )
        np.testing.assert_allclose(recovered, expected_phi, rtol=2e-15, atol=0)


def test_qlf_rejects_redshift_extrapolation():
    luminosity = qlf.all_LB[0, len(qlf.all_LB[0]) // 2]
    for redshift in (1.99, 6.01):
        with pytest.raises(ValueError, match="out of bounds"):
            qlf.dndlogL([redshift], [luminosity])


def test_regenerated_bubble_cache_has_complete_provenance_manifest():
    root = Path(__file__).resolve().parents[1]
    manifest_path = root / "QLFmodel" / "data_files" / "generation_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    csv_paths = sorted((root / "QLFmodel" / "data_files").glob("Nb_*.csv"))

    assert manifest["schema"] == 1
    assert len(manifest["files"]) == len(csv_paths)
    assert len(csv_paths) >= 75
    assert "21 supplied slices" in manifest["qlf_redshift_sampling"]
    assert "intentionally not used" in manifest["cmb_noise_policy"]
    assert {entry["path"] for entry in manifest["files"]} == {
        str(path.relative_to(root)) for path in csv_paths
    }

    representative = root / "QLFmodel" / "data_files" / "Nb_tq_4_Me_11.5_C_5_alpha_1.7.csv"
    expected_hash = next(
        entry["sha256"]
        for entry in manifest["files"]
        if entry["path"] == str(representative.relative_to(root))
    )
    assert hashlib.sha256(representative.read_bytes()).hexdigest() == expected_hash
