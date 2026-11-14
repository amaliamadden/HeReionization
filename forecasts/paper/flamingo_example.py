"""Load the handoff without the model repository and reproduce its SNRs.

Replace ``gas`` with a matching FLAMINGO P_ge template on these (z,k) nodes
to repeat the shared-background forecast. Requires only Python and NumPy.
"""
import json
from pathlib import Path

import numpy as np


def main():
    folder = Path(__file__).resolve().parent
    metadata = json.loads((folder / "metadata.json").read_text())
    for case, info in metadata["cases"].items():
        data = np.loadtxt(folder / f"{case}.txt")
        z, k, one, two = data[:, :4].T
        g_bin, z_weight, gas = data[:, 8:11].T
        precision = info["area_sr"] * z_weight * g_bin
        signal = one + two
        derivatives = np.column_stack((signal, gas))
        fisher = derivatives.T @ (precision[:, None] * derivatives)
        fixed = np.sqrt(fisher[0, 0])
        shared = 1 / np.sqrt(np.linalg.inv(fisher)[0, 0])
        np.testing.assert_allclose([fixed, shared],
                                   [info["paper_snr"]["fixed"], info["paper_snr"]["shared_total"]],
                                   rtol=1e-10, atol=0)
        print(f"{case:8s}  gas fixed: {fixed:.8f}  gas marginalized: {shared:.8f}")


if __name__ == "__main__":
    main()
