"""Regenerate cached bubble-distribution CSVs from the current scientific code.

The command preserves each file's stored lifetime, halo mass, clumping factor,
and redshift samples.  The logarithmic volume grid is regenerated using
VOLUME_GRID_MIN_MPC3, VOLUME_GRID_MAX_MPC3, and VOLUME_GRID_BINS.  Files are
generated in a temporary directory and replace the existing cache only after
every requested file succeeds.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

import numpy as np

from core.cosmology import (
    H0_KM_S_MPC,
    HELIUM_MASS_FRACTION,
    OMEGA_B,
    OMEGA_M,
    SCALAR_SPECTRAL_INDEX,
    SIGMA8,
)
from core.my_units import Mpc, MSolar, Year
from QLFmodel.qlf_functions import DEFAULT_SED_ALPHA, write_N_M_V_file
from QLFmodel.qlf_interpolated import filenames as qlf_table_filenames


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(__file__).resolve().parent / "data_files"
MANIFEST_PATH = DATA_DIR / "generation_manifest.json"
VOLUME_GRID_MIN_MPC3 = 1.0e-3
VOLUME_GRID_MAX_MPC3 = 1.0e9
VOLUME_GRID_BINS = 1200


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sed_alpha(path):
    match = re.search(r"_alpha_([0-9]+(?:\.[0-9]+)?)\.csv$", path.name)
    return float(match.group(1)) if match else DEFAULT_SED_ALPHA


def _stored_parameters(path):
    redshifts = []
    first_block_radii = []
    with open(path, newline="") as stream:
        reader = csv.DictReader(stream)
        first = next(reader)
        first_z = float(first["zf"])
        redshifts.append(first_z)
        first_block_radii.append(float(first["bubble radius"]))
        previous_z = first_z
        for row in reader:
            z = float(row["zf"])
            if z != previous_z:
                redshifts.append(z)
                previous_z = z
            if z == first_z:
                first_block_radii.append(float(row["bubble radius"]))

    radii = np.asarray(first_block_radii)
    volumes = 4*np.pi*radii**3/3
    ratios = volumes[1:] / volumes[:-1]
    if len(volumes) < 2 or not np.allclose(ratios, ratios[0], rtol=2e-10):
        raise ValueError(f"{path} does not contain the expected logarithmic volume grid")

    # Every table uses the common episode-volume grid below.  Its upper edge
    # must exceed the single-episode volumes of the brightest quasars at the
    # longest lifetime (t_q = 1e8 yr), otherwise bubble volume is truncated.
    return {
        "zf_list": np.asarray(redshifts),
        "t_q": float(first["tq"])*Year,
        "Me": float(first["Me"])*MSolar,
        "C": float(first["C"]),
        "sed_alpha": _sed_alpha(path),
        "Vmin": VOLUME_GRID_MIN_MPC3*Mpc**3,
        "Vmax": VOLUME_GRID_MAX_MPC3*Mpc**3,
        "nbins": VOLUME_GRID_BINS,
        "zi": 6.0,
    }


def regenerate(paths):
    paths = [Path(path).resolve() for path in paths]
    if not paths:
        raise ValueError("no bubble-distribution CSVs selected")
    if any(path.parent != DATA_DIR.resolve() for path in paths):
        raise ValueError("refusing to regenerate a CSV outside QLFmodel/data_files")

    generated = []
    with tempfile.TemporaryDirectory(prefix="regenerate-", dir=DATA_DIR) as temp_name:
        temp_dir = Path(temp_name)
        for index, path in enumerate(paths, start=1):
            parameters = _stored_parameters(path)
            temporary_path = temp_dir / path.name
            print(f"[{index}/{len(paths)}] {path.name}", flush=True)
            write_N_M_V_file(temporary_path, **parameters)
            generated.append(
                {
                    "path": str(path.relative_to(ROOT)),
                    "sha256": _sha256(temporary_path),
                    "sed_alpha": parameters["sed_alpha"],
                    "redshift_count": len(parameters["zf_list"]),
                    "volume_bin_count": parameters["nbins"],
                }
            )

        # Replacement begins only after every requested output was generated.
        for path in paths:
            os.replace(temp_dir / path.name, path)

    previous_files = []
    if MANIFEST_PATH.is_file():
        with open(MANIFEST_PATH) as stream:
            previous_files = json.load(stream).get("files", [])
    generated_by_path = {entry["path"]: entry for entry in previous_files}
    generated_by_path.update({entry["path"]: entry for entry in generated})

    manifest = {
        "schema": 1,
        "generator": "QLFmodel.regenerate_bubble_data",
        "qlf_redshift_sampling": "21 supplied slices from z=2.0 to z=6.0 at Delta-z=0.2",
        "cosmology": {
            "H0_km_s_Mpc": H0_KM_S_MPC,
            "Omega_m": OMEGA_M,
            "Omega_b": OMEGA_B,
            "Y_p": HELIUM_MASS_FRACTION,
            "n_s": SCALAR_SPECTRAL_INDEX,
            "sigma8": SIGMA8,
        },
        "source_sha256": {
            str(path.relative_to(ROOT)): _sha256(path)
            for path in (
                ROOT / "core" / "cosmology.py",
                ROOT / "core" / "hmf_wrapper.py",
                ROOT / "QLFmodel" / "qlf_interpolated.py",
                ROOT / "QLFmodel" / "qlf_functions.py",
            )
        },
        "qlf_table_sha256": {
            str(Path(path).relative_to(ROOT)): _sha256(path)
            for path in qlf_table_filenames
        },
        "cmb_noise_policy": (
            "Use the established analytic channel noise; supplied HD/S4/SO "
            "post-component-separation curves are intentionally not used."
        ),
        # A targeted regeneration updates only the selected cache records while
        # preserving provenance for the remaining files.
        "files": [generated_by_path[key] for key in sorted(generated_by_path)],
    }
    with open(MANIFEST_PATH, "w") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True)
        stream.write("\n")
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="Specific CSVs to regenerate (default: every CSV in data_files)",
    )
    arguments = parser.parse_args()
    paths = arguments.paths or sorted(DATA_DIR.glob("Nb_*.csv"))
    regenerate(paths)


if __name__ == "__main__":
    main()
