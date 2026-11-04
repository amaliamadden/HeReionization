"""Reweight the saved lifetime and history scans with new noise weights."""
import hashlib
import tarfile

import numpy as np

from forecasts.analysis.fisher_gas_forecast import amplitude_forecast, quadrature_weights
from forecasts.analysis.halo_component_snr import split_forecast
from forecasts.common.io_utils import read_json
from forecasts.analysis.model_scan_fisher import inverse_variance_density, read_npz, verify_hashes
from forecasts.analysis.shared_background_forecast import CASES
from forecasts.snr.snr_grid import ROOT, digest, resolve_saved_path
from forecasts.figures import snr_scan_plots


HISTORICAL_SOURCES = ROOT / "output/forecasts/analysis_source_provenance.tar.gz"


def verify_recorded_sources(hashes):
    """Verify scan sources, using the archive for the pre-reorganization scans."""
    historical = {}
    for name, expected in hashes.items():
        current = resolve_saved_path(ROOT / name)
        if not current.is_file() or digest(current) != expected:
            historical[name] = expected
    if not historical:
        return
    with tarfile.open(HISTORICAL_SOURCES, "r:gz") as archive:
        for name, expected in historical.items():
            try:
                member = archive.extractfile(name)
            except KeyError as error:
                raise ValueError(f"Historical source missing: {name}") from error
            if member is None or hashlib.sha256(member.read()).hexdigest() != expected:
                raise ValueError(f"Historical source changed: {name}")


def scans(all_weights, gas, previous, output_dir):
    from core.preamble import H
    from core.surveyclass import VRO, megamapper

    snr_scan_plots.OUT = output_dir / "figures"
    reports = {}
    for kind, name, expected in [
        ("lifetime", "scan_results.json", 36),
        ("history", "history_scan_results.json", 42),
    ]:
        r = read_json(ROOT / "output/forecasts/halo_component_snr" / name)
        assert (
            r["complete"]
            and len(r["results"]) == expected
            and r["source_sha256"] == previous["sources"]
        )
        verify_recorded_sources(r["analysis_sha256"])
        for field in ("input_sha256", "component_cache_sha256"):
            verify_hashes(r[field])
        reports[kind] = r
    results = {s: {"combined": {}, "components": {}} for s in ("foreground", "no_foreground")}
    for kind, report in reports.items():
        for scenario in results:
            results[scenario]["combined"][kind] = []
            results[scenario]["components"][kind] = []
        for row in report["results"]:
            path = ROOT / row["component_cache_file"]
            assert digest(path) == row["component_cache_sha256"]
            data = read_npz(path)
            ident = {k: row[k] for k in ("log10_tq_yr", "mass_msun", "alpha", "C")}
            outputs = {s: ({**ident, "forecasts": {}}, {**ident, "forecasts": {}}) for s in results}
            for case in CASES:
                g = gas[case]
                parent = "vro_aso" if case.startswith("vro") else "mm_aso"
                one, two = data[parent + "_one"], data[parent + "_two"]
                bg = g["gas_one"] + g["gas_two"]
                for scenario in results:
                    w = all_weights[scenario, case]
                    np.testing.assert_array_equal(data["z"], w["z"])
                    np.testing.assert_array_equal(data["k_mpc"], g["k_mpc"])
                    density = inverse_variance_density(
                        data["coefficient"][w["mask"]],
                        H(w["z"]),
                        (VRO if case.startswith("vro") else megamapper).fsky,
                        w["short"],
                        w["long_hod" if case.startswith("vro") else "long_external"],
                    )
                    precision = quadrature_weights(w["z"])[:, None] * density
                    empty = np.empty((*one.shape, 0))
                    fixed = amplitude_forecast(one + two, empty, precision)
                    shared = amplitude_forecast(one + two, bg[..., None], precision)
                    baseline = split_forecast(one, two, empty, precision)
                    free = split_forecast(one, two, bg[..., None], precision)
                    co, comp = outputs[scenario]
                    co["forecasts"][case] = dict(fixed=fixed["snr"], shared_total=shared["snr"])
                    comp["forecasts"][case] = dict(
                        conditional=baseline["conditional_snr"],
                        joint_fixed=baseline["joint_snr"],
                        joint_free=free["joint_snr"],
                    )
            for scenario, (co, comp) in outputs.items():
                results[scenario]["combined"][kind].append(co)
                results[scenario]["components"][kind].append(comp)
        for scenario in results:
            snr_scan_plots.render_combined(
                results[scenario]["combined"][kind], kind, foregrounds=scenario == "foreground"
            )
            snr_scan_plots.render_components(
                results[scenario]["components"][kind], kind, foregrounds=scenario == "foreground"
            )
        print("Recomputed model scans:", kind, flush=True)
    for scenario in results:
        for row in results[scenario]["combined"]["history"]:
            if (row["alpha"], row["C"]) == (2.3, 2):
                match = next(
                    r
                    for r in results[scenario]["combined"]["lifetime"]
                    if r["log10_tq_yr"] == 4 and r["mass_msun"] == row["mass_msun"]
                )
                for case in CASES:
                    np.testing.assert_allclose(
                        row["forecasts"][case]["shared_total"],
                        match["forecasts"][case]["shared_total"],
                        rtol=1e-12,
                    )
    return results
