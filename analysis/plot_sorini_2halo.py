"""Plot the original Sorini galaxy--electron halo power spectra.

Run from the repository root:
    OMP_NUM_THREADS=2 MPLBACKEND=Agg python3.11 -m analysis.plot_sorini_2halo
Add --include-one-halo to show both halo terms.
"""
from pathlib import Path
import argparse
import json

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--redshift", type=float, default=3.5)
    parser.add_argument("--survey", choices=("VRO", "MegaMapper"), default="VRO")
    parser.add_argument("--include-one-halo", action="store_true")
    args = parser.parse_args()

    print("Loading the original Sorini gas model...", flush=True)
    from core.gasprofile import Pge1h, Pge2h
    from core.my_units import Mpc
    from core.surveyclass import VRO, megamapper
    import matplotlib.pyplot as plt

    survey = {"VRO": VRO, "MegaMapper": megamapper}[args.survey]
    z = np.array([args.redshift])
    survey.validate_redshifts(z)
    print(f"Calculating Sorini P_ge two-halo: {args.survey}, z={z[0]:g}", flush=True)
    k, power = Pge2h(1e-3 / Mpc, 10.0 / Mpc, survey, z, n=320)
    k_mpc, power_mpc3 = k * Mpc, power[0] / Mpc**3
    assert power.shape == (1, 320)
    assert np.all(np.isfinite(power_mpc3)) and np.all(power_mpc3 > 0)
    assert np.all(np.diff(k_mpc) > 0)
    arrays = dict(k_mpc=k_mpc, pge_2halo_mpc3=power_mpc3,
                  redshift=z, survey=args.survey)
    if args.include_one_halo:
        print("Calculating Sorini P_ge one-halo...", flush=True)
        k_one, power_one = Pge1h(1e-3 / Mpc, 10.0 / Mpc, survey, z, n=320)
        np.testing.assert_allclose(k_one, k, rtol=1e-12, atol=0)
        assert power_one.shape == power.shape
        arrays["pge_1halo_mpc3"] = power_one[0] / Mpc**3
        assert np.all(np.isfinite(arrays["pge_1halo_mpc3"]))
        assert np.all(arrays["pge_1halo_mpc3"] > 0)

    terms = "1halo_2halo" if args.include_one_halo else "2halo"
    name = f"pge_sorini_{terms}_{args.survey.lower()}_z{args.redshift:g}"
    figure_dir = ROOT / "figures/examples/sorini"
    data_dir = ROOT / "output" / ("sorini_halo_terms" if args.include_one_halo else "sorini_2halo")
    figure_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(data_dir / f"{name}.npz", **arrays)
    columns, headers = [k_mpc], ["k_Mpc^-1"]
    if args.include_one_halo:
        columns.append(arrays["pge_1halo_mpc3"])
        headers.append("Pge_1halo_Mpc^3")
    columns.append(power_mpc3)
    headers.append("Pge_2halo_Mpc^3")
    np.savetxt(data_dir / f"{name}.csv", np.column_stack(columns),
               delimiter=",", header=",".join(headers), comments="")

    with plt.rc_context({"font.size": 13, "axes.labelsize": 15,
                         "axes.titlesize": 15, "figure.facecolor": "white"}):
        fig, ax = plt.subplots(figsize=(7.2, 5.2), layout="constrained")
        if args.include_one_halo:
            ax.loglog(k_mpc, arrays["pge_1halo_mpc3"], color="#d05b25",
                      lw=2.4, ls="--", label="One-halo")
        ax.loglog(k_mpc, power_mpc3, color="#4c4ec6", lw=2.4, label="Two-halo")
        title = "Sorini gas" if args.include_one_halo else "Sorini gas: two-halo term"
        ylabel = (r"$P_{ge}(k)$ [Mpc$^3$]" if args.include_one_halo
                  else r"$P_{ge}^{\mathrm{2h}}(k)$ [Mpc$^3$]")
        ax.set(xlabel=r"$k$ [Mpc$^{-1}$]",
               ylabel=ylabel,
               title=fr"{title} | {args.survey}, $z={args.redshift:g}$",
               xlim=(k_mpc[0], k_mpc[-1]))
        if args.include_one_halo:
            ax.legend(frameon=False, loc="lower left")
        ax.grid(which="major", color="0.88", lw=0.7)
        ax.tick_params(which="both", direction="in", top=True, right=True)
        fig.savefig(figure_dir / f"{name}.png", dpi=200)
        plt.close(fig)

    report = dict(function="core.gasprofile.Pge2h", survey=args.survey,
                  redshift=args.redshift, k_range_mpc_inverse=[float(k_mpc[0]), float(k_mpc[-1])],
                  samples=len(k_mpc), finite_and_positive=True,
                  power_range_mpc3=[float(power_mpc3.min()), float(power_mpc3.max())],
                  figure=str((figure_dir / f"{name}.png").relative_to(ROOT)))
    if args.include_one_halo:
        report["functions"] = ["core.gasprofile.Pge1h", report.pop("function")]
        report["two_halo_power_range_mpc3"] = report.pop("power_range_mpc3")
        report["one_halo_power_range_mpc3"] = [float(arrays["pge_1halo_mpc3"].min()),
                                               float(arrays["pge_1halo_mpc3"].max())]
    (data_dir / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
