"""Plot the existing compensated gas model and its additive components."""

from pathlib import Path
import json

import numpy as np
import matplotlib.pyplot as plt

from analysis.gas_completion import cached_spectra, FIDUCIAL_RADIUS_MPC
from analysis.plotstyle import paper_subplots, save_paper_figure


def make_gas_smoothing_figure(output_path, data_folder="output/gas_smoothing_figure"):
    """Show a fixed-redshift gas spectrum for each galaxy selection.

    The dashed and dotted curves sum to the fiducial total. The halo curve
    includes the compensating subtraction, rather than adding an independent
    halo-only spectrum to a linear spectrum.
    """
    from core.my_units import Mpc
    from core.kszfunctions import beta_g
    from core.surveyclass import VRO, megamapper

    output_path = Path(output_path)
    data_folder = Path(data_folder)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data_folder.mkdir(parents=True, exist_ok=True)
    k_mpc = np.geomspace(1e-3, 10.0, 320)
    k = k_mpc / Mpc
    z = np.array([3.5])
    cases = [("vro", "VRO", VRO), ("mm", "MegaMapper", megamapper)]
    arrays = {}
    validation = {"redshift": float(z[0]), "surveys": {}}

    for key, label, survey in cases:
        result = cached_spectra(k, z, survey)
        fid = int(np.flatnonzero(result["radii_mpc"] == FIDUCIAL_RADIUS_MPC)[0])
        smooth = np.exp(-0.5 * (k_mpc * FIDUCIAL_RADIUS_MPC) ** 2)
        linear_galaxy = result["galaxy_kernel"][0] * result["linear"][0]
        background = smooth * linear_galaxy / Mpc**3
        # Compute this from the electron correction, not by subtracting nearly
        # equal total/background arrays at the lowest wavenumbers.
        halo = (result["one"][fid, 0] + linear_galaxy *
                (result["electron_kernel"][fid, 0] - smooth)) / Mpc**3
        total = result["total"][:, 0] / Mpc**3
        bg = float(beta_g(z, np.array([0.0]), survey)[0, 0])
        reference = bg * result["linear"][0] / Mpc**3
        np.testing.assert_allclose(background + halo, total[fid], rtol=2e-13)
        assert np.all(np.isfinite(total)) and np.all(total > 0)
        assert np.all(background > 0) and np.all(halo > 0)
        low_departure = float(np.max(abs(total[:, 0] / reference[0] - 1)))
        high_spread = float(np.ptp(total[:, -1]) / total[fid, -1])
        assert low_departure < 2e-5, low_departure
        assert high_spread < 1e-5, high_spread
        arrays[key] = dict(
            k_mpc=k_mpc, z=z, radii_mpc=result["radii_mpc"],
            total_mpc3=total, background_mpc3=background, halo_mpc3=halo,
            linear_reference_mpc3=reference,
            one_mpc3=result["one"][:, 0] / Mpc**3,
            two_mpc3=result["two"][:, 0] / Mpc**3,
            electron_kernel=result["electron_kernel"][:, 0],
        )
        np.savez_compressed(data_folder / f"{key}_curves.npz", **arrays[key])
        validation["surveys"][key] = dict(
            max_low_k_fractional_departure=low_departure,
            high_k_fractional_spread=high_spread,
            components_sum_to_total=True,
            total_range_mpc3=[float(total.min()), float(total.max())],
            halo_range_mpc3=[float(halo.min()), float(halo.max())],
        )

    np.testing.assert_allclose(arrays["vro"]["electron_kernel"],
                               arrays["mm"]["electron_kernel"], rtol=1e-13)
    # This figure extends to larger k than Fig. 7: verify the profile's radial
    # quadrature at the displayed wavenumbers before publishing the new range.
    refined = cached_spectra(k, z, VRO, radial_samples=1000)
    fractional_change = float(np.max(abs(
        arrays["vro"]["total_mpc3"] / (refined["total"][:, 0] / Mpc**3) - 1)))
    assert fractional_change < 0.003, fractional_change
    validation.update(
        max_radial_refinement_fractional_change=fractional_change,
        electron_kernel_independent_of_galaxy_selection=True,
        checks_passed=True,
    )

    fig, axes = paper_subplots(output_path.name, 1, 2, figsize=(11.2, 5.0),
                              sharex=True, sharey=True)
    color = "#4c4ec6"
    for column, (key, label, _) in enumerate(cases):
        ax = axes[column]
        data = arrays[key]
        total = data["total_mpc3"]
        fid = int(np.flatnonzero(data["radii_mpc"] == FIDUCIAL_RADIUS_MPC)[0])
        ax.fill_between(k_mpc, total.min(axis=0), total.max(axis=0),
                        color=color, alpha=0.20, linewidth=0,
                        label=r"$R_d=0.5$ to $2$ Mpc")
        ax.plot(k_mpc, total[fid], color=color, lw=2.5,
                label=r"Total gas ($R_d=1$ Mpc)")
        ax.plot(k_mpc, data["background_mpc3"], color="#008b8b", ls="--", lw=1.9,
                label="Smoothed linear background")
        ax.plot(k_mpc, data["halo_mpc3"], color="#d05b25", ls="-.", lw=1.9,
                label="Compensated Sorini halo contribution")
        ax.set(xscale="log", yscale="log", xlim=(k_mpc[0], k_mpc[-1]),
               ylim=(1e-2, 1e5), title=label + r", $z=3.5$",
               xlabel=r"$k$ [Mpc$^{-1}$]")
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.grid(which="major", color="0.85", lw=0.6)
    axes[0].set_ylabel(r"$P_{ge}^{\rm gas}$ [Mpc$^3$]")
    handles, labels = axes[0].get_legend_handles_labels()
    order = [1, 0, 2, 3]
    fig.legend([handles[i] for i in order], [labels[i] for i in order],
               loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.0))
    save_paper_figure(fig, output_path, rect=(0, 0.14, 1, 1))
    fig.savefig(data_folder / "preview.png", dpi=170, bbox_inches=None)
    (data_folder / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    print(json.dumps(validation, indent=2))
    return fig
