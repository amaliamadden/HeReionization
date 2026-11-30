"""Load and verify the P_gm supplement with Python and NumPy only."""
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    folder = Path(__file__).resolve().parent
    metadata = json.loads((folder / "metadata.json").read_text())
    for name, expected in metadata["files_sha256"].items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"File checksum mismatch: {name}")
    with np.load(folder / "pgm_tables.npz", allow_pickle=False) as arrays:
        z, k = arrays["z"], arrays["k_Mpc_inv"]
        for tag, cases in metadata["cases"].items():
            table = np.loadtxt(folder / f"{tag}_pgm.txt")
            np.testing.assert_array_equal(table[:, 0], np.repeat(z, len(k)))
            np.testing.assert_array_equal(table[:, 1], np.tile(k, len(z)))
            for column, name in enumerate(("Pgm_Mpc3", "Pgm_1h_Mpc3", "Pgm_2h_Mpc3"), 2):
                np.testing.assert_array_equal(table[:, column].reshape(len(z), len(k)),
                                              arrays[tag + "_" + name])
            np.testing.assert_allclose(table[:, 2], table[:, 3] + table[:, 4],
                                       rtol=3e-15, atol=0)
            pgm = arrays[tag + "_Pgm_Mpc3"]
            assert pgm.shape == tuple(metadata["grid"]["shape"])
            assert np.all(np.isfinite(pgm)) and np.all(pgm > 0)
            print(f"{tag}: {pgm.shape} Pgm grid in Mpc^3; applies to {', '.join(cases)}")


if __name__ == "__main__":
    main()
