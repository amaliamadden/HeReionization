"""Conditional instrument-noise comparison, without changing production forecasts.

Run: OMP_NUM_THREADS=2 MPLBACKEND=Agg python -m forecasts.survey.advanced_so_comparison
(after forecasts.snr.total_snr; moved from output/forecasts/advanced_so_comparison/compare.py). Reuse the provenance-verified current
SO spectra, recalculate just the short-mode CMB-noise integrals, and replace
their contribution in the cached Fisher weights. Galaxy spectra, overlap,
helium/gas templates, cosmology, and all long-mode weights remain fixed.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/advanced-so-mpl")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np

OUT = ROOT / "output/forecasts/advanced_so_comparison"
START = time.monotonic()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(report):
    def convert(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, np.generic):
            return v.item()
        raise TypeError(type(v).__name__)
    report["elapsed_seconds"] = time.monotonic() - START
    (OUT / "results.json").write_text(json.dumps(report, indent=2, default=convert) + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    baseline_path = ROOT / "output/forecasts/total_snr/results.json"
    baseline = json.loads(baseline_path.read_text())
    assert baseline["complete"]
    for field in ("source_sha256", "analysis_sha256"):
        for path, expected in baseline[field].items():
            assert digest(ROOT / path) == expected, path
    data_path = ROOT / baseline["cases"]["vro_so"]["spectra_file"]
    assert digest(data_path) == baseline["cases"]["vro_so"]["spectra_sha256"]
    weight_rel = next(p for p in baseline["input_sha256"] if p.endswith("-vro_so.npz"))
    assert digest(ROOT / weight_rel) == baseline["input_sha256"][weight_rel]
    with np.load(data_path) as f:
        spectra = dict(f)
    with np.load(ROOT / weight_rel) as f:
        weights = dict(f)
    print("Current source and cache hashes verified", flush=True)

    from core.surveyclass import CMB_SO, CMB_experiment, VRO
    from core.my_units import Mpc, Kelvin, arcmin
    from core.preamble import chi
    from core import kszfunctions as ksz
    from core.survey_inputs import FORECAST_REDSHIFT_RANGE
    from forecasts.snr.total_snr import component_snr
    from forecasts.analysis.fisher_gas_forecast import (amplitude_forecast, nuisance_templates,
                                             quadrature_weights, SCENARIOS)

    labels = {
        "so_current": "Current repository SO",
        "aso_baseline": "SO Enhanced baseline (Table 1)",
        "aso_goal": "SO Enhanced goal (Table 1)",
        "aso_forecast_goal": "SO Enhanced goal used for cosmology (Appendix A)",
    }
    depths = {"aso_baseline": [61, 30, 5.3, 6.6, 15, 35],
              "aso_goal": [44, 23, 3.8, 4.1, 10, 25],
              "aso_forecast_goal": [39, 20, 3.5, 3.8, 9.1, 22]}
    beams = [7.4, 5.1, 2.2, 1.4, 1., .9]
    cmbs = {"so_current": CMB_SO}
    cmbs.update({name: CMB_experiment(np.array(noise)*1e-6*Kelvin*arcmin,
                                     np.array(beams)*arcmin)
                 for name, noise in depths.items()})
    z = spectra["z"]
    np.testing.assert_array_equal(z, weights["z"])
    k, bins, edges = ksz._build_short_mode_grid(.01/Mpc, 3/Mpc, 56, 30)
    np.testing.assert_allclose(np.mean(bins, axis=1)*Mpc, spectra["k_mpc"], rtol=1e-14)
    report = dict(
        complete=False, source="https://arxiv.org/abs/2503.00636v3",
        source_tables="Table 1 LAT temperature depths; Appendix A forecast settings",
        script_sha256=digest(__file__), baseline_report=str(baseline_path.relative_to(ROOT)),
        baseline_report_sha256=digest(baseline_path),
        source_sha256=baseline["source_sha256"],
        analysis_sha256={**baseline["analysis_sha256"],
                        "forecasts/analysis/fisher_gas_forecast.py": digest(ROOT/"forecasts/analysis/fisher_gas_forecast.py")},
        input_sha256={str(data_path.relative_to(ROOT)): digest(data_path), weight_rel: digest(ROOT/weight_rel)},
        assumptions=[
            "Conditional instrument-noise estimate using existing Gaussian-beam inverse-variance channel combination.",
            "Same digitized lensed CMB + late-time kSZ + reionization kSZ floor as production.",
            "No atmospheric-noise term or component-separation/foreground residuals.",
            f"Fixed galaxy population, overlap fsky={VRO.fsky:g}, astrophysical signals and long-mode covariance.",
            f"Full SNR integrates the same {len(spectra['z'])} redshift nodes and 56 narrow k bins as the current forecast.",
            "Broad error diagnostic assumes a constant Pge amplitude across included grid bins; it is not the plotted coadded-band measurement.",
        ],
        frequency_ghz=[27, 39, 93, 145, 225, 280], aso_beam_arcmin=beams,
        aso_depth_uk_arcmin=depths, current_so_beam_arcmin=CMB_SO.theta/arcmin,
        current_so_depth_uk_arcmin=CMB_SO.DeltaT/(1e-6*Kelvin*arcmin),
        fsky=float(VRO.fsky), model=baseline["model"], redshift=z,
        k_edges_mpc=edges*Mpc, k_centers_mpc=spectra["k_mpc"],
        per_mode={}, total={}, broad_error_diagnostic={}, gas_marginalization={},
        redshift_slice_template_snr={})

    for zz in (2.6, 3.6, 4.55):
        centers = np.sqrt(np.array([.15, .3, .6])*np.array([.3, .6, 1.2]))
        ell = float(chi(zz))/Mpc * centers
        current = CMB_SO.ClTT(ell)
        report["per_mode"][str(zz)] = dict(k_mpc=centers, ell=ell,
            comoving_distance_mpc=float(chi(zz))/Mpc,
            snr_gain={name: np.sqrt(current/cmb.ClTT(ell)) for name, cmb in cmbs.items()})
    save(report)
    print("Representative gains", report["per_mode"]["3.6"], flush=True)

    cache = OUT / "short_covariance.npz"
    expected_sources = json.dumps(baseline["source_sha256"], sort_keys=True)
    pgg = None
    if cache.exists():
        with np.load(cache) as f:
            # Recompute a covariance left over from older sources or grids.
            if (str(f["source_sha256"]) == expected_sources and np.array_equal(f["k"], k)
                    and np.array_equal(f["z"], z)):
                pgg = f["pgg"]
    if pgg is None:
        print("Computing short-mode galaxy covariance only", flush=True)
        kg, one = ksz.Pgg1h(k[0], k[-1], VRO, z, n=len(k))
        _, two = ksz.Pgg2h(k[0], k[-1], VRO, z, n=len(k), halo_model_bias=True)
        np.testing.assert_allclose(kg, k, rtol=1e-12)
        pgg = one + two
        np.savez_compressed(cache, pgg=pgg, k=k, z=z,
                            source_sha256=json.dumps(baseline["source_sha256"], sort_keys=True))
    print("Short-mode covariance ready", time.monotonic()-START, flush=True)
    short = {name: ksz._integrate_supported_short_modes(bins, z, pgg, cmb)[0]
             for name, cmb in cmbs.items()}
    positive = weights["short"] > 0
    diff = np.max(np.abs(short["so_current"][positive]/weights["short"][positive]-1))
    np.testing.assert_allclose(short["so_current"], weights["short"], rtol=1e-7, atol=0)
    report["verification"] = {"current_so_short_max_relative_difference": float(diff)}
    for name in cmbs:
        ratio = np.divide(short[name], short["so_current"], out=np.ones_like(weights["short"]),
                          where=short["so_current"] > 0)
        new_weight = spectra["weight"] * ratio
        values = component_snr(z, new_weight, spectra["gas"], spectra["helium"])
        report["total"][name] = dict(label=labels[name], **values,
            helium_snr_gain=values["snr"]["helium"]/baseline["cases"]["vro_so"]["snr"]["helium"])
        precision = quadrature_weights(z)[:, None] * new_weight
        report["gas_marginalization"][name] = {}
        for scenario in SCENARIOS:
            nuisance, parameters = nuisance_templates(z, spectra["gas_one"], spectra["gas_two"], scenario)
            answer = amplitude_forecast(spectra["helium"], nuisance, precision)
            report["gas_marginalization"][name][scenario] = {
                key: answer[key] for key in ("snr", "sigma_A_He", "retained_information", "nuisance_count")}
        np.testing.assert_allclose(report["gas_marginalization"][name]["fixed"]["snr"],
                                   values["snr"]["helium"], rtol=1e-12)
        report["redshift_slice_template_snr"][name] = []
        for lo, hi in ((FORECAST_REDSHIFT_RANGE[0], 3.1), (3.1, 4.1), (4.1, float(z.max()))):
            zz = np.unique(np.r_[lo, z[(z > lo) & (z < hi)], hi])
            density = np.sum(new_weight*spectra["helium"]**2, axis=1)
            interpolated = np.interp(zz, z[::-1], density[::-1])
            report["redshift_slice_template_snr"][name].append(dict(
                z_range=[lo, hi], snr=float(np.sqrt(np.trapz(interpolated, zz))),
                convention="Integrand linearly interpolated at slice boundaries; all original k bins."))
        report["broad_error_diagnostic"][name] = []
        for lo, hi in ((FORECAST_REDSHIFT_RANGE[0], 3.1), (3.1, 4.1), (4.1, 4.9)):
            # Insert requested redshift boundaries by linear interpolation of
            # cached node weights before trapezoidal integration.
            zz = np.unique(np.r_[lo, z[(z > lo) & (z < hi)], hi])
            ww = np.stack([np.interp(zz, z[::-1], new_weight[::-1, j])
                           for j in range(len(bins))], axis=1)
            info = np.trapz(ww, zz, axis=0)
            for kl, kh in ((.15, .3), (.3, .6), (.6, 1.2)):
                mask = (spectra["k_mpc"] >= kl) & (spectra["k_mpc"] < kh)
                included = np.flatnonzero(mask)
                report["broad_error_diagnostic"][name].append(dict(
                    requested_z=[lo, hi], requested_k_mpc=[kl, kh],
                    actual_k_edges_mpc=[edges[included[0]]*Mpc, edges[included[-1]+1]*Mpc],
                    narrow_bin_indices=included,
                    error_mpc3=float(np.sum(info[mask])**-.5 / Mpc**3)))
        np.savez_compressed(OUT/f"weights_{name}.npz", z=z, k_mpc=spectra["k_mpc"],
                            short=short[name], weight=new_weight, ratio=ratio)
        print(name, values["snr"], flush=True)
    np.testing.assert_allclose(report["total"]["so_current"]["snr"]["helium"],
                               baseline["cases"]["vro_so"]["snr"]["helium"], rtol=1e-12)
    for name, rows in report["broad_error_diagnostic"].items():
        for row, old in zip(rows, report["broad_error_diagnostic"]["so_current"]):
            row["error_reduction_factor"] = old["error_mpc3"]/row["error_mpc3"]
    report["complete"] = True
    save(report)
    plot(cmbs, chi, Mpc, labels, report)


def plot(cmbs, chi, Mpc, labels, report):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter
    fig, (ax, right) = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw={"width_ratios": [1.4, 1]})
    km = np.geomspace(.15, 1.2, 200)
    ell = float(chi(3.6))/Mpc*km
    current = cmbs["so_current"].ClTT(ell)
    colors = ["#4775ae", "#da7c30", "#2f947a"]
    names = list(cmbs)[1:]
    short_labels = ["ASO baseline", "ASO goal", "ASO cosmology goal"]
    for name, label, color in zip(names, short_labels, colors):
        ax.plot(km, np.sqrt(current/cmbs[name].ClTT(ell)), label=label, color=color, lw=2.1)
    ax.set(xscale="log", xlabel=r"$k$ [Mpc$^{-1}$] at $z=3.6$",
           ylabel="Per-mode SNR gain over current SO", ylim=(.98, 2.65))
    ax.set_xticks([.15, .3, .6, 1.2], ["0.15", "0.3", "0.6", "1.2"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(alpha=.18)
    ax.legend(frameon=False, fontsize=9)
    vals = [report["total"][n]["snr"]["helium"] for n in cmbs]
    right.barh(["Current SO", *short_labels], vals, color=["#777777", *colors])
    right.invert_yaxis()
    right.set(xlabel="Integrated helium template SNR", title="Full redshift range; gas fixed",
              xlim=(0, max(vals)*1.18))
    for i, v in enumerate(vals):
        right.text(v+.09, i, f"{v:.2f}", va="center")
    right.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Advanced SO: conditional instrument-noise improvement", fontsize=13)
    fig.text(.5, .01, "Same galaxy sample, sky overlap, CMB + kSZ floor; atmospheric noise and foreground residuals omitted.",
             ha="center", fontsize=8.5)
    fig.tight_layout(rect=[0, .045, 1, .96])
    fig.savefig(OUT / "comparison.png", dpi=180)
    fig.savefig(OUT / "comparison.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
