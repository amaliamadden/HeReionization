"""Reweight the paper forecasts with published ASO goal white-noise depths.

Run OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg python -m
forecasts.paper.simple_noise_forecast. All physical model and original forecast caches
remain untouched; see the report for their provenance and source mismatch.
"""
import argparse
from pathlib import Path
import numpy as np

from forecasts.snr.snr_grid import ROOT, digest, source_provenance
from forecasts.analysis.model_scan_fisher import read_npz
from forecasts.survey.redshift_covariance import integral
from forecasts.analysis.shared_background_forecast import CASES
from forecasts.paper.scan_forecast import HISTORICAL_SOURCES, scans
from forecasts.paper.band_forecast import bands
from forecasts.common.io_utils import read_json, save_json

OUT = ROOT / "output/forecasts/simple_noise_forecast"
BASE = ROOT / "output/forecasts/aso_foregrounds"
PAPER_FIGURES = {
    f"{name}.pdf": f"{name}{'_simple' if case != 'mm_hd' else ''}.pdf"
    for case, names in {
        'vro_aso': ('pge_reion_vro_aso_goal_fg', 'pge_vro_aso_goal_fg_combined', 'pge_z_vro_aso_goal_fg'),
        'mm_aso': ('pge_reion_mm_aso_goal_fg', 'pge_mm_aso_goal_fg_combined', 'pge_z_mm_aso_goal_fg'),
        'mm_hd': ('pge_reion_mm_hd_fg', 'pge_mm_hd_fg_combined', 'pge_z_mm_hd_fg'),
    }.items()
    for name in names
}


def forecast_instruments():
    """Use the five ASO channels and Hotinli's radio-source model."""
    from core.surveyclass import CMB_experiment
    from core.cmb_foregrounds import instruments
    from core.hotinli_radio import HotinliRadioCMB

    cmbs = instruments()
    for case in ("vro_aso", "mm_aso"):
        original = cmbs[case]
        reduced = CMB_experiment(original.instrument.DeltaT[1:], original.instrument.theta[1:])
        freqs = original.frequencies[1:]
        cmbs[case] = HotinliRadioCMB(reduced, freqs, "aso")
    original = cmbs["mm_hd"]
    cmbs["mm_hd"] = HotinliRadioCMB(original.instrument, original.frequencies, "hd")
    return cmbs


def weights():
    from core import kszfunctions as ksz
    from core.my_units import Mpc
    from core.cmb_foregrounds import LEGACY_FOREGROUND_RTOL, instruments

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)
    previous = read_json(BASE / "results.json")
    assert previous["complete"]
    _, bins, _ = ksz._build_short_mode_grid(0.01 / Mpc, 3 / Mpc, 56, 30)
    old_cmbs = instruments()
    cmbs = forecast_instruments()
    all_weights, gas = {}, {}
    for case in CASES:
        for suffix in ("spectra", "weights"):
            name = case + "_" + suffix + ".npz"
            assert digest(BASE / name) == previous["files"][name]
        original = read_npz(BASE / (case + "_weights.npz"))
        gas[case] = read_npz(BASE / (case + "_spectra.npz"))
        tag = "vro" if case.startswith("vro") else "mm"
        cname = tag + "_full_redshift_covariance.npz"
        assert digest(BASE / cname) == previous["covariance_sha256"][cname]
        cov = read_npz(BASE / cname)
        cov.pop("identity", None)
        long = original["long_hod" if tag == "vro" else "long_external"]
        for scenario in ("foreground", "no_foreground"):
            cmb = cmbs[case] if scenario == "foreground" else cmbs[case].instrument
            joint = integral(gas[case]["z"], bins, cov, cmb, scatter=0.03 if tag == "vro" else 0.0)
            assert np.all(joint[long == 0] == 0)
            short = np.divide(joint, long, out=np.zeros_like(joint), where=long > 0)
            old_cmb = old_cmbs[case] if scenario == "foreground" else old_cmbs[case].instrument
            old = integral(
                gas[case]["z"],
                bins,
                cov,
                old_cmb,
                scatter=0.03 if tag == "vro" else 0.0,
                smith=False,
            )
            prior = (
                original
                if scenario == "foreground"
                else read_npz(
                    ROOT / "output/forecasts/no_foreground_figures" / f"{case}_instrument_weights.npz"
                )
            )
            rtol = LEGACY_FOREGROUND_RTOL if scenario == "foreground" else 2e-9
            np.testing.assert_allclose(old, prior["short"] * long, rtol=rtol, atol=0)
            updated = {**original, "short": short}
            all_weights[scenario, case] = updated
            np.savez_compressed(OUT / (scenario + "_" + case + "_weights.npz"), **updated)
        print("Weights ready:", case, flush=True)
    return all_weights, gas, previous


def main(paper=False):
    all_weights, gas, previous = weights()
    result = scans(all_weights, gas, previous, OUT)
    cmbs = forecast_instruments()
    bands(
        previous,
        OUT,
        cmbs.__getitem__,
        verification=[
            "Historical bandpowers reproduced within 0.1% under the earlier radio and RSD model using project unit constants.",
            "Current radio source covariance is symmetric and positive semidefinite; fitted auto power was checked against source-count integrals.",
        ],
    )
    inputs = {
        str(p.relative_to(ROOT)): digest(p)
        for p in [
            ROOT / "core/my_units.py",
            ROOT / "core/cosmology.py",
            ROOT / "forecasts/survey/aso_goal_forecasts.py",
            ROOT / "core/cmb_foregrounds.py",
            ROOT / "core/hotinli_radio.py",
            ROOT / "core/cmb/hotinli_radio/auto_fit_vals.dat",
            ROOT / "core/cmb/hotinli_radio/Para_6degPol_XPS_Scut.dat",
            ROOT / "forecasts/survey/redshift_covariance.py",
            ROOT / "forecasts/survey/photoz_forecast.py",
            Path(__file__),
            ROOT / "forecasts/figures/snr_scan_plots.py",
            ROOT / "forecasts/figures/scan_curves.py",
            ROOT / "forecasts/paper/scan_forecast.py",
            ROOT / "forecasts/paper/band_forecast.py",
            ROOT / "forecasts/common/bandpower_utils.py",
            ROOT / "forecasts/common/io_utils.py",
            HISTORICAL_SOURCES,
            BASE / "results.json",
            BASE / "bands.json",
        ]
    }
    current = source_provenance()
    stale = {
        k: {"cached": v, "current": current.get(k)}
        for k, v in previous["sources"].items()
        if current.get(k) != v
    }
    report = dict(
        complete=True,
        results=result,
        inputs=inputs,
        model_source_sha256=previous["sources"],
        stale_sources=stale,
        setup="Published ASO goal channel depths at 39, 93, 145, 225 and 280 GHz with diagonal beam-deconvolved white noise and analytic foreground ILC or no foregrounds; 27 GHz omitted. Radio foreground follows the Lagache fit and masking thresholds of Hotinli et al. Appendix A, with cross-band intensity converted using both band factors. Common Fisher overlap fsky=0.5. CMB-HD retains paper noise. Foreground frequency conversion uses the project natural units and canonical CMB temperature. Long-mode RSD follows Smith et al. Eq. 82 for both clustered halo terms.",
        checks=[
            "Historical full-scan instrument-only weights reproduced at rtol=2e-9; foreground weights reproduce within 0.1% with project unit constants.",
            "Historical foreground bandpower components, errors and redshift sweeps reproduce within 0.1% with project unit constants.",
            "Historical scan source archive and component-cache hashes verified; baseline physical spectra retained.",
            "Shared history/lifetime results agree at alpha=2.3, C=2.",
        ],
        files={p.name: digest(p) for p in (OUT / "figures").glob("*.pdf")},
    )
    save_json(OUT / "results.json", report)
    if paper:
        from forecasts.figures.plotstyle import copy_to_paper
        copy_to_paper(OUT / 'figures', PAPER_FIGURES)
    print("Completed published-depth ASO forecast.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paper', action='store_true', help='copy the paper figures to paper/figures')
    main(paper=parser.parse_args().paper)
