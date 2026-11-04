"""Reweight cached paper bandpowers for a new instrument model."""
import json

import numpy as np

from forecasts.model_scan_fisher import read_npz
from forecasts.redshift_covariance import integral
from forecasts.snr_grid import ROOT, digest, resolve_saved_path

BASE = ROOT / "output/forecasts/aso_foregrounds"


def bands(previous, output_dir, cmb_for_case, verification=None):
    """Reweight cached paper bandpowers for the selected instruments."""
    from core import kszfunctions as ksz
    from core.my_units import Mpc
    from core.preamble import H
    from core.surveyclass import VRO, megamapper
    from scipy.interpolate import interp1d
    from core.cmb_foregrounds import LEGACY_FOREGROUND_RTOL, instruments
    from core.kszfunctions import coadd_bandpowers
    from core.gasprofile import cached_gas_spectra
    from forecasts.figures import aso_goal_figures

    base = ROOT / "output/forecasts/aso_goal_forecasts"
    old = json.loads((BASE / "bands.json").read_text())
    assert old["complete"] and old["sources"] == previous["sources"]
    grids = [np.array(g) for g in old["subbin_edges"]]
    intervals = [(lo, hi) for g in grids for lo, hi in zip(g[:-1], g[1:])]
    nodes = np.unique(np.concatenate([np.linspace(hi, lo, 3) for lo, hi in intervals]))[::-1]
    centers = np.array([(lo + hi) / 2 for lo, hi in intervals])
    indices = [
        np.array([np.argmin(abs(nodes - z)) for z in np.linspace(hi, lo, 3)])
        for lo, hi in intervals
    ]
    _, bins, _ = ksz._build_short_mode_grid(0.15 / Mpc, 1.2 / Mpc, 24, 30)
    kc = np.exp(np.mean(np.log(bins), axis=1))
    # Reuse the exact historical model coefficients instead of recalculating
    # the model with qlf_functions.py, which changed after these caches.
    histories = json.loads(
        (ROOT / "output/forecasts/halo_component_snr/history_scan_results.json").read_text()
    )
    coeff = {}
    for alpha in (2.0, 2.3):
        row = next(
            r
            for r in histories["results"]
            if r["alpha"] == alpha and r["C"] == 2 and r["mass_msun"] == 1e12
        )
        assert digest(ROOT / row["component_cache_file"]) == row["component_cache_sha256"]
        d = read_npz(ROOT / row["component_cache_file"])
        z = np.unique(np.loadtxt(resolve_saved_path(ROOT / row["data_file"]), delimiter=",", skiprows=1, usecols=(2,)))[
            ::-1
        ]
        assert len(z) == len(d["coefficient"])
        np.testing.assert_allclose(
            z[np.load(BASE / "vro_aso_weights.npz")["mask"]], d["z"], rtol=0, atol=0
        )
        coeff[alpha] = interp1d(z, d["coefficient"], bounds_error=True)(nodes)
    new = dict(old)
    new["cases"] = {}
    if verification is not None:
        new["checks"] = {"historical": old["checks"]}
        new["verification"] = verification
    new["rsd"] = dict(
        enabled=True,
        model="Smith et al. Eq. 82: linear Kaiser response on both clustered long-mode halo terms; nearly transverse short mode unchanged",
        one_halo="Kaiser enhanced after subtracting Poisson shot noise",
        shot_noise="Undamped",
        angular_order=128,
    )
    for name, survey in [("vro_aso", VRO), ("mm_aso", megamapper), ("mm_hd", megamapper)]:
        tag = "vro" if name.startswith("vro") else "mm"
        scatter = 0.03 if tag == "vro" else 0.0
        parent = "vro_aso" if tag == "vro" else "mm_aso"
        covname = tag + "_band_redshift_covariance.npz"
        assert digest(BASE / covname) == old["covariance_sha256"][covname]
        cov = read_npz(BASE / covname)
        cov.pop("identity", None)
        signals = {}
        for alpha, profile in [(2.3, "tanh"), (2.3, "top_hat"), (2.0, "tanh")]:
            signals[alpha, profile] = read_npz(base / f"{parent}_signal_{alpha}_{profile}.npz")
        gas = cached_gas_spectra(kc, centers[10:20][::-1], survey)

        def calculate(cmb, smith=True):
            joint = integral(nodes, bins, cov, cmb, scatter=scatter, smith=smith)
            observed = joint / H(nodes)[:, None]
            errors = {}
            for alpha, profile in signals:
                info = np.array(
                    [
                        -survey.fsky
                        / (3 * np.pi**2)
                        * np.trapz(observed[ix] * coeff[alpha][ix, None] ** 2, nodes[ix], axis=0)
                        for ix in indices
                    ]
                )
                errors[alpha, profile] = np.divide(
                    1, np.sqrt(info), out=np.full_like(info, np.inf), where=info > 0
                )
            tanh = signals[2.3, "tanh"]
            top = signals[2.3, "top_hat"]
            err = errors[2.3, "tanh"][10:20]
            shape = (10, 3, 8)

            def band(v):
                return coadd_bandpowers(v.reshape(shape), err.reshape(shape), axis=(0, 2))[0]

            def curve(v):
                return coadd_bandpowers(v, err, axis=0)[0]

            result = read_npz(base / f"bands_{parent}.npz")
            for field in ("one", "two"):
                result[field] = band(tanh[field][10:20])
                result["fine_" + field] = curve(tanh[field][10:20])
                result["gas_" + field] = band(gas[field][::-1])
                result["fine_gas_" + field] = curve(gas[field][::-1])
            result["fine_top"] = curve(top["one"][10:20] + top["two"][10:20])
            result["delta"] = coadd_bandpowers(
                tanh["one"][10:20].reshape(shape), err.reshape(shape), axis=(0, 2)
            )[1]
            sweep = {}
            for alpha in (2.0, 2.3):
                signal = signals[alpha, "tanh"]
                p = signal["one"] + signal["two"]
                rows = []
                offset = 0
                for grid in grids:
                    count = len(grid) - 1
                    shape = (count, 3, 8)
                    mean, error = coadd_bandpowers(
                        p[offset : offset + count].reshape(shape),
                        errors[alpha, "tanh"][offset : offset + count].reshape(shape),
                        axis=(0, 2),
                    )
                    rows.append(dict(power_mpc3=mean / Mpc**3, error_mpc3=error / Mpc**3))
                    offset += count
                sweep[str(alpha)] = rows
            return result, sweep

        # Verify the reconstruction against the exact existing forecast before
        # changing the RSD prescription; no model changes are silently mixed in.
        check, check_sweep = calculate(instruments()[name], smith=False)
        existing = read_npz(BASE / f"bands_{name}.npz")
        for field in (
            "one",
            "two",
            "gas_one",
            "gas_two",
            "delta",
            "fine_one",
            "fine_two",
            "fine_gas_one",
            "fine_gas_two",
            "fine_top",
        ):
            np.testing.assert_allclose(
                check[field], existing[field], rtol=LEGACY_FOREGROUND_RTOL, atol=0, err_msg=name + " " + field
            )
        for alpha in ("2.0", "2.3"):
            for a, b in zip(check_sweep[alpha], old["cases"][name][alpha]):
                for field in ("power_mpc3", "error_mpc3"):
                    np.testing.assert_allclose(a[field], b[field], rtol=LEGACY_FOREGROUND_RTOL, atol=0)
        result, sweep = calculate(cmb_for_case(name))
        np.savez_compressed(output_dir / f"bands_{name}.npz", **result)
        new["cases"][name] = sweep
        print("Reweighted and verified bandpowers:", name, flush=True)
    from forecasts.aso_goal_forecasts import save

    save(output_dir / "bands.json", new)
    aso_goal_figures.OUT = output_dir
    aso_goal_figures.FIG = output_dir / "figures"
    aso_goal_figures.FOREGROUNDS = True
    aso_goal_figures.pge()
