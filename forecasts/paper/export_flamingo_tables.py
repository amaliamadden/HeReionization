"""Export the paper's maximum-SNR model and survey kernels for FLAMINGO.

Run with ``OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg python -m
forecasts.paper.export_flamingo_tables``. Inputs are read-only. The output uses
physical comoving Mpc, not the repository's natural units or little-h units.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import zipfile

import numpy as np
from scipy.integrate import simpson

from forecasts.snr.snr_grid import ROOT, digest, source_provenance

FIELDS = ("log10_tq_yr", "mass_msun", "alpha", "C")
CASES = ("mm_hd", "mm_aso", "vro_aso", "vro_so")
OUT = ROOT / "output/forecasts/flamingo_handoff"


def long_mode_integral(k, covariance_k, covariance, sigma_chi, *,
                       cutoff=None, rsd=True, angular_order=128):
    """3 int dmu mu^2 int dkL kL^2 Pgv^2 W^4 R^2/(PggLobs PggSobs).

    All inputs use numerical Mpc units. ``covariance`` contains one redshift
    row. ``cutoff`` defaults to k/3; pass a bin's lower edge/3 to reproduce
    the conservative squeezed-mode cut used by the existing paper forecast.
    The result still needs k/C_ell and K_T^2/(12 pi^3 H).
    """
    k = np.atleast_1d(np.asarray(k, dtype=float))
    kl = covariance["kl"]
    shot = float(covariance["shot"])
    ps = np.interp(k, covariance_k, covariance["pgg_short"])
    pl, pv = covariance["pgg_long"], covariance["pgv"]
    beta = covariance["rsd_beta"] if rsd else np.zeros_like(kl)
    mu, weights = np.polynomial.legendre.leggauss(angular_order)
    mu, weights = (mu + 1) / 2, weights / 2
    q = np.exp(-(sigma_chi * kl[:, None] * mu[None, :])**2)
    r2 = (1 + beta[:, None] * mu[None, :]**2)**2
    if shot == 0:
        # Known deterministic windows and Kaiser factors cancel without shot
        # noise, including where q underflows numerically.
        angular = 1 / (pl[:, None] * ps[None, :])
    else:
        long_obs = q * r2 * (pl[:, None] - shot) + shot
        short_obs = q[:, :, None] * (ps[None, None, :] - shot) + shot
        response = ((q * r2 / long_obs)[:, :, None]
                    * q[:, :, None] / short_obs)
        angular = np.sum((3 * mu**2 * weights)[None, :, None] * response, axis=1)
    upper = k / 3 if cutoff is None else np.broadcast_to(cutoff, k.shape)
    return simpson(kl[:, None]**2 * pv[:, None]**2 * angular
                   * (kl[:, None] < upper[None, :]), x=kl, axis=0)


def cmb_inverse(cmb, k, distance, temperature_unit):
    """Return numerical 1/microK^2; zero outside common CMB support."""
    ell = k * distance
    # Clip roundoff at the exact boundaries inserted for bin integrations.
    ell = np.where(np.isclose(ell, cmb.ell_min, rtol=2e-15), cmb.ell_min, ell)
    ell = np.where(np.isclose(ell, cmb.ell_max, rtol=2e-15), cmb.ell_max, ell)
    valid = (ell >= cmb.ell_min) & (ell <= cmb.ell_max)
    result = np.zeros_like(k)
    result[valid] = cmb.inverse_ClTT(ell[valid]) * temperature_unit**2
    return result


def forecast_numbers(one, two, gas, precision):
    """Small, independent physical-unit Fisher check of the exported arrays."""
    signal = one + two
    fixed = np.sum(precision * signal**2)
    cross = np.sum(precision * signal * gas)
    background = np.sum(precision * gas**2)
    shared = fixed - cross**2 / background
    return {"fixed": float(np.sqrt(fixed)), "shared_total": float(np.sqrt(shared))}


def export(output=OUT):
    from core import cosmology, kszfunctions as ksz
    from core.my_units import Mpc, microKelvin
    from core.preamble import H, chi
    from core.surveyclass import (VRO, megamapper, CMB_HD, CMB_SO,
                                  CMB_experiment, aso_goal_instrument)
    from forecasts.analysis.fisher_gas_forecast import quadrature_weights
    from forecasts.analysis.model_scan_fisher import inverse_variance_density
    from forecasts.common.io_utils import read_npz
    from forecasts.paper.scan_forecast import verify_recorded_sources

    provenance = {}

    def checked(path, expected=None):
        path = ROOT / path
        actual = digest(path)
        if expected is not None and actual != expected:
            raise ValueError(f"Input hash mismatch: {path}")
        provenance[str(path.relative_to(ROOT))] = actual
        return path

    def report(name):
        data = json.loads(checked("output/forecasts/" + name).read_text())
        if not data["complete"]:
            raise ValueError(f"Incomplete report: {name}")
        return data

    source = report("so_compact_forecast/results.json")
    simple = report("simple_noise_forecast/results.json")
    baseline = report("aso_foregrounds/results.json")
    scan = report("halo_component_snr/scan_results.json")
    sources = source_provenance()
    for saved in (source["model_source_sha256"], baseline["sources"], scan["source_sha256"]):
        if saved != sources:
            raise ValueError("Scientific sources differ from the saved paper forecasts")
    for saved in (source, simple):
        for name, expected in saved["inputs"].items():
            checked(name, expected)
    verify_recorded_sources(scan["analysis_sha256"])

    rows = sum((source["results"]["no_foreground"]["combined"][kind]
                for kind in ("lifetime", "history")), [])
    best, best_case = max(((r, c) for r in rows for c in CASES),
                          key=lambda pair: pair[0]["forecasts"][pair[1]]["shared_total"])
    model_key = tuple(best[f] for f in FIELDS)
    chosen = next(r for r in scan["results"] if tuple(r[f] for f in FIELDS) == model_key)
    checked(chosen["data_file"], chosen["data_sha256"])
    components = read_npz(checked(chosen["component_cache_file"], chosen["component_cache_sha256"]))
    identity = json.loads(str(components["identity"]))
    if identity["sources"] != sources or identity["data"] != chosen["data_sha256"]:
        raise ValueError("Component cache has incompatible provenance")

    covariance_k, bins, edges = ksz._build_short_mode_grid(.01 / Mpc, 3 / Mpc, 56, 30)
    covariance_k, bins, edges = covariance_k * Mpc, bins * Mpc, edges * Mpc
    k = components["k_mpc"]
    z_desc = components["z"]
    z = z_desc[::-1].copy()
    wz = quadrature_weights(z_desc)[::-1]
    hubble, distances = H(z_desc), chi(z_desc) / Mpc
    aso = aso_goal_instrument()
    five_channel_aso = CMB_experiment(aso.DeltaT[1:], aso.theta[1:])
    cmbs = dict(mm_hd=CMB_HD, mm_aso=five_channel_aso,
                vro_aso=five_channel_aso, vro_so=CMB_SO)
    arrays = dict(z=z, k_Mpc_inv=k, k_edges_Mpc_inv=edges, z_weight=wz)
    summaries = {}
    for case in CASES:
        is_vro = case.startswith("vro")
        tag, parent = ("vro", "vro_aso") if is_vro else ("mm", "mm_aso")
        survey, cmb = (VRO if is_vro else megamapper), cmbs[case]
        area = 4 * np.pi * survey.fsky
        weight_folder = "so_compact_forecast" if case == "vro_so" else "simple_noise_forecast"
        w = read_npz(checked(f"output/forecasts/{weight_folder}/no_foreground_{case}_weights.npz"))
        gas_name = f"{parent}_spectra.npz"
        gas = read_npz(checked("output/forecasts/aso_foregrounds/" + gas_name,
                               baseline["files"][gas_name]))
        cov_name = f"{tag}_full_redshift_covariance.npz"
        cov = read_npz(checked("output/forecasts/aso_foregrounds/" + cov_name,
                               baseline["covariance_sha256"][cov_name]))
        if json.loads(str(cov.pop("identity")))["sources"] != sources:
            raise ValueError("Covariance cache has incompatible provenance")
        np.testing.assert_array_equal(w["z"], z_desc)
        np.testing.assert_array_equal(gas["z"], z_desc)
        np.testing.assert_array_equal(gas["k_mpc"], k)
        np.testing.assert_allclose(w["kmean"] * Mpc, k, rtol=1e-14, atol=0)
        np.testing.assert_array_equal(w["mask"], identity["mask"])
        coefficient = components["coefficient"][w["mask"]]
        prefactor = (coefficient * Mpc / microKelvin)**2 / (12 * np.pi**3 * hubble * Mpc)
        # Original density includes A=4*pi*fsky and the k integral. Convert
        # inverse-P^2 from natural units to numerical Mpc^-6, then remove A.
        density = inverse_variance_density(coefficient, hubble, survey.fsky,
                                           w["short"], w["long_hod" if is_vro else "long_external"])
        integrated = density * Mpc**6 / area
        physical_cov = {name: value / Mpc**3 if name in ("pgg_short", "pgg_long", "pgv", "shot")
                        else value for name, value in cov.items()}
        physical_cov["kl"] = cov["kl"] * Mpc
        point, ideal, recovered = (np.zeros((len(z), len(k))) for _ in range(3))
        angular_error = 0.
        for iz in range(len(z_desc)):
            row = {name: value if name == "kl" else value[iz] for name, value in physical_cov.items()}
            scatter = (.03 if is_vro else 0.) * (1 + z_desc[iz]) / (hubble[iz] * Mpc)
            inverse = cmb_inverse(cmb, k, distances[iz], microKelvin)
            point[iz] = prefactor[iz] * k * inverse * long_mode_integral(k, covariance_k, row, scatter)
            ideal[iz] = prefactor[iz] * k * inverse * long_mode_integral(k, covariance_k, row, 0., rsd=False)
            # Compare angular quadrature orders at every exported point.
            coarse = prefactor[iz] * k * inverse * long_mode_integral(
                k, covariance_k, row, scatter, angular_order=64)
            np.testing.assert_allclose(coarse, point[iz], rtol=1e-7, atol=0)
            active = point[iz] > 0
            if np.any(active):
                angular_error = max(angular_error, float(np.max(np.abs(coarse[active] / point[iz, active] - 1))))
            # Independently integrate the direct G expression with the paper's
            # fixed-per-bin squeezed cut. This checks units, area, and angular
            # normalization against the previously saved survey weights.
            for j, samples in enumerate(bins):
                lower = max(samples[0], cmb.ell_min / distances[iz])
                upper = min(samples[-1], cmb.ell_max / distances[iz])
                if lower >= upper:
                    continue
                ks = np.r_[lower, samples[(samples > lower) & (samples < upper)], upper]
                inv = cmb_inverse(cmb, ks, distances[iz], microKelvin)
                kernel = long_mode_integral(ks, covariance_k, row, scatter, cutoff=samples[0] / 3)
                recovered[iz, j] = prefactor[iz] * simpson(ks * inv * kernel, x=ks)
        np.testing.assert_allclose(recovered, integrated, rtol=2e-10, atol=0)
        active = integrated > 0
        recovery_error = float(np.max(np.abs(recovered[active] / integrated[active] - 1)))
        one = components[parent + "_one"][::-1] / Mpc**3
        two = components[parent + "_two"][::-1] / Mpc**3
        background = (gas["gas_one"] + gas["gas_two"])[::-1] / Mpc**3
        integrated, point, ideal = integrated[::-1], point[::-1], ideal[::-1]
        check = forecast_numbers(one, two, background, area * wz[:, None] * integrated)
        for name in ("fixed", "shared_total"):
            np.testing.assert_allclose(check[name], best["forecasts"][case][name], rtol=2e-12, atol=0)
        for name, value in dict(Pge_1h_Mpc3=one, Pge_2h_Mpc3=two,
                                Pge_gas_Mpc3=background, G_Mpc_minus5=point,
                                G_no_rsd_photoz_Mpc_minus5=ideal,
                                G_bin_integral_Mpc_minus6=integrated,
                                area_sr=np.asarray(area)).items():
            if not np.all(np.isfinite(value)):
                raise ValueError(f"Nonfinite export: {case}/{name}")
            arrays[case + "_" + name] = value
        summaries[case] = dict(fsky=survey.fsky, area_sr=area,
                               sigma_z_over_1_plus_z=.03 if is_vro else 0.,
                               snr=check, paper_snr=best["forecasts"][case],
                               G_bin_recovery_max_relative_error=recovery_error,
                               angular_64_vs_128_max_relative_error=angular_error,
                               cmb_ell_range=[cmb.ell_min, cmb.ell_max])
        print(f"Validated {case}: SNR={check['shared_total']:.9f}; kernel/bin agreement {recovery_error:.2g}", flush=True)

    arrays["x_HeIII"] = components["x_HeIII"][w["mask"]][::-1]
    arrays["x_total"] = components["xtot"][w["mask"]][::-1]
    arrays["K_T_microK_per_Mpc"] = coefficient[::-1] * Mpc / microKelvin
    arrays["chi_Mpc"] = distances[::-1]
    arrays["H_over_c_Mpc_inv"] = hubble[::-1] * Mpc
    np.testing.assert_array_equal(arrays["mm_hd_Pge_1h_Mpc3"], arrays["mm_aso_Pge_1h_Mpc3"])
    np.testing.assert_array_equal(arrays["vro_so_Pge_2h_Mpc3"], arrays["vro_aso_Pge_2h_Mpc3"])

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    exported = []
    for case in CASES:
        cols = [np.repeat(z, len(k)), np.tile(k, len(z)),
                arrays[case + "_Pge_1h_Mpc3"].ravel(), arrays[case + "_Pge_2h_Mpc3"].ravel(),
                arrays[case + "_G_Mpc_minus5"].ravel(),
                arrays[case + "_G_no_rsd_photoz_Mpc_minus5"].ravel(),
                np.tile(edges[:-1], len(z)), np.tile(edges[1:], len(z)),
                arrays[case + "_G_bin_integral_Mpc_minus6"].ravel(),
                np.repeat(wz, len(k)), arrays[case + "_Pge_gas_Mpc3"].ravel()]
        table = np.column_stack(cols)
        name = f"{case}.txt"
        header = (f"{case}; same maximum-SNR physical model in all files; area_sr={summaries[case]['area_sr']:.17e}\n"
                  "z k_Mpc_inv Pge_1h_Mpc3 Pge_2h_Mpc3 G_Mpc_minus5 G_no_rsd_photoz_Mpc_minus5 "
                  "k_lo_Mpc_inv k_hi_Mpc_inv G_bin_integral_Mpc_minus6 z_weight Pge_gas_Mpc3")
        np.savetxt(output / name, table, fmt="%.17e", header=header)
        np.testing.assert_array_equal(np.loadtxt(output / name), table)
        exported.append(name)
    np.savez_compressed(output / "forecast_tables.npz", **arrays)
    with np.load(output / "forecast_tables.npz", allow_pickle=False) as saved:
        for name, value in arrays.items():
            np.testing.assert_array_equal(saved[name], value)
    exported.append("forecast_tables.npz")
    history = np.column_stack([arrays[name] for name in (
        "z", "x_HeIII", "x_total", "K_T_microK_per_Mpc", "chi_Mpc", "H_over_c_Mpc_inv", "z_weight")])
    np.savetxt(output / "history.txt", history, fmt="%.17e",
               header="z x_HeIII x_total K_T_microK_per_Mpc chi_Mpc H_over_c_Mpc_inv z_weight")
    exported.append("history.txt")
    manifest = dict(
        model={**{f: best[f] for f in FIELDS}, "tq_yr": 10**best["log10_tq_yr"], "bubble_profile": "tanh"},
        selection="Largest combined helium amplitude SNR after marginalizing one gas amplitude, across the saved no-foreground lifetime/history scans and four surveys. One common physical model for all four survey cases, not separate per-survey maxima.",
        maximum_snr_case=best_case,
        grid=dict(shape=[len(z), len(k)], z_range=[float(z[0]), float(z[-1])],
                  k_center_range_Mpc_inv=[float(k[0]), float(k[-1])],
                  k_edge_range_Mpc_inv=[float(edges[0]), float(edges[-1])], order="increasing z; increasing k within each z"),
        cosmology={name: getattr(cosmology, name) for name in (
            "H0_KM_S_MPC", "LITTLE_H", "OMEGA_M", "OMEGA_B", "OMEGA_LAMBDA",
            "HELIUM_MASS_FRACTION", "SCALAR_SPECTRAL_INDEX", "SIGMA8", "SUM_NEUTRINO_MASS_EV")},
        G_definition="Draft eq:G_photoz with RSD and survey photo-z. G_no_rsd_photoz is eq:G_spectro. Neither contains area or redshift quadrature. K_T includes T_CMB.",
        discretization="Point G: Simpson on the saved 50 long-mode nodes with k_L<k/3, Gauss-Legendre 128 on mu in [0,1], linear interpolation of the saved fine Pgg_short grid. Bin integral: exact saved paper weight divided by area; conservative k_L<k_bin_lower/3, actual short-mode integration and exact CMB-support boundaries.",
        electron_normalization="Pge is for fractional fluctuations of total free-electron density. Helium abundance, mean ionization normalization, overlap and finite-front factors are already included.",
        noise="Lensed CMB + late/reionization kSZ + instrumental noise; no foreground residuals. ASO uses 39,93,145,225,280 GHz.",
        cases=summaries, input_sha256=provenance,
        exporter_sha256=digest(Path(__file__)), source_sha256=sources,
        paper_git_commit=subprocess.check_output(["git", "-C", str(ROOT / "paper"), "rev-parse", "HEAD"], text=True).strip(),
        paper_tex_sha256=digest(ROOT / "paper/draft new.tex"),
        checks={"source_and_input_hashes_verified": True, "paper_SNRs_reproduced": True,
                "point_G_reintegrated_with_paper_bin_cut_reproduces_saved_weights": True,
                "ASCII_and_NPZ_roundtrips_exact": True},
        files_sha256={name: digest(output / name) for name in exported},
    )
    (output / "metadata.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    write_readme(output, manifest)
    shutil.copyfile(Path(__file__).with_name("flamingo_example.py"), output / "example.py")
    # Deliver only the declared files, never incidental files from the output directory.
    exported += ["metadata.json", "README.txt", "example.py"]
    archive = output.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for name in exported:
            bundle.write(output / name, arcname=f"flamingo_handoff/{name}")
    print(f"Wrote {archive}", flush=True)
    return manifest


def write_readme(output, metadata):
    model, grid = metadata["model"], metadata["grid"]
    table = "\n".join(f"  {case:8s}  {v['area_sr']:.8f}  {v['snr']['fixed']:.8f}  {v['snr']['shared_total']:.8f}"
                      for case, v in metadata["cases"].items())
    text = f"""HELIUM REIONIZATION TABLES FOR FLAMINGO FORECASTS

Start with mm_hd.txt (MegaMapper / CMB-HD). This model has the largest
combined helium SNR in the saved paper scans. The other files use the SAME
physical model with the other survey/CMB combinations, so they are not
separately optimized models for VRO.

Model: t_q = {model['tq_yr']:g} yr; M_e = {model['mass_msun']:g} Msun;
alpha = {model['alpha']}; mean clumping C = {model['C']}; tanh bubble fronts.
The maximum refers to the sampled models, not a continuous parameter search.

FILES
mm_hd.txt   MegaMapper / CMB-HD
mm_aso.txt  MegaMapper / Advanced SO goal
vro_aso.txt VRO / Advanced SO goal
vro_so.txt  VRO / SO
forecast_tables.npz contains the same arrays in [z,k] order plus history.
history.txt contains the ionization and background quantities.
example.py loads the tables and reproduces the saved paper SNRs. Run with
Python and NumPy; no project installation is needed.
metadata.json records assumptions, source checksums, and validation results.

The text tables are whitespace-delimited with '#' comment headers, readable
with numpy.loadtxt. There are {grid['shape'][0]} redshift nodes and {grid['shape'][1]} k nodes, hence
{grid['shape'][0]*grid['shape'][1]} rows per survey file. Rows increase in z, then in k.

COLUMNS (zero-based index in parentheses)
z (0)                              redshift
k_Mpc_inv (1)                      comoving k, Mpc^-1
Pge_1h_Mpc3 (2)                    helium reionization 1-halo P_ge, Mpc^3
Pge_2h_Mpc3 (3)                    helium reionization 2-halo P_ge, Mpc^3
G_Mpc_minus5 (4)                   point G(k,z), Mpc^-5, RSD/photo-z included
G_no_rsd_photoz_Mpc_minus5 (5)     point G with BOTH RSD and photo-z disabled
k_lo_Mpc_inv, k_hi_Mpc_inv (6,7)   integration bin edges, Mpc^-1
G_bin_integral_Mpc_minus6 (8)      paper integral of G over that k bin
z_weight (9)                       positive trapezoidal redshift node weight
Pge_gas_Mpc3 (10)                  paper ordinary-gas template, for comparison

All lengths and powers use comoving Mpc with NO residual powers of little h.
h = {metadata['cosmology']['LITTLE_H']}. If needed, k in h/Mpc = k_Mpc_inv/h,
P in (Mpc/h)^3 = P_Mpc3*h^3, and G in the corresponding coordinates = G/h^5.
Changing units does not change the model cosmology.

G CONVENTION AND HOW TO USE IT
G_Mpc_minus5 follows the draft's eq:G_photoz. It includes the long-mode
Kaiser response and sigma_z = 0.03(1+z) for VRO (zero for MegaMapper).
G_no_rsd_photoz_Mpc_minus5 follows eq:G_spectro, without either correction.
Both include K_T = T_CMB*K, lensed CMB, late/reionization kSZ and instrument
noise. Foreground residuals are zero. Neither G column includes survey area,
redshift weights, or helium/gas spectra. They are unmarginalized information
weights; nuisance marginalization is a separate Fisher-matrix operation.

With A in steradians, and P in Mpc^3:
  SNR^2 = A * integral dz dk G(k,z) P(k,z)^2
  F_ab  = A * integral dz dk G(k,z) dP/dtheta_a dP/dtheta_b
For a combined helium amplitude, P = Pge_1h + Pge_2h.
For independent halo amplitudes, use Pge_1h and Pge_2h as derivatives.

For exact reproduction of the paper's discrete calculation, use column 8:
  F_ab = A * sum_rows z_weight * G_bin_integral * derivative_a * derivative_b
Do NOT multiply column 8 by another dk. It already includes the bin integral.
The extra gas column lets you reproduce the paper's two-parameter
(A_He,A_gas) calculation before substituting a FLAMINGO template. A single
gas amplitude multiplies the full gas spectrum at all k and z.

  case      area_sr     SNR gas fixed   SNR gas marginalized
{table}

P_ge here is galaxy x fractional TOTAL free-electron overdensity. The
helium abundance fraction and ionization normalization are already included
in both helium components. Do not apply them again. Neither component
includes the ordinary-gas template or an observational photo-z/RSD window.
Use a FLAMINGO gas template with this same density normalization and galaxy
selection. Replacing the galaxy selection, P_gg, P_gv, or ionization history
requires recalculating G; these are fixed-covariance forecasts.

NUMERICAL SUPPORT
The actual saved redshift nodes run from {grid['z_range'][0]:.12f} to
{grid['z_range'][1]:.12f}. The nominal paper selection is 2.6 <= z <= 5, but
no nodes have been invented at the endpoints. The k-bin edges cover
0.01 to 3 Mpc^-1; spectra and point G are sampled at the 56 bin centers
({grid['k_center_range_Mpc_inv'][0]:.12g} to {grid['k_center_range_Mpc_inv'][1]:.12g} Mpc^-1).
The values are unaveraged in z; the spectra are evaluated at k centers.
Interpolate within the supplied z/k domain only. Preserve signs and zeros.

G is zero outside the shared digitized CMB support
{metadata['cases']['mm_hd']['cmb_ell_range'][0]:.9f} <= ell=k*chi(z) <= {metadata['cases']['mm_hd']['cmb_ell_range'][1]:.9f}.
These zeros mean no available forecast weight, not a zero physical spectrum.
The point G calculation uses the saved 50 long-mode nodes, beginning at
0.001 Mpc^-1, with k_L < k/3. The paper's bin-integrated weight uses the
more conservative k_L < k_bin_lower/3 throughout each bin and clips the
short-mode integral at exact CMB-support boundaries. Thus G(center)*dk
need not equal G_bin_integral, especially in bins touching CMB boundaries.
The provided bin integral is preferred for reproducing or modifying the
paper forecast. Point G is supplied for calculations using the draft's
continuous-integral notation, with the stated long-mode quadrature.

VERIFICATION
The source and input hashes match the saved current forecasts. Direct G
integration with the paper's bin cuts reproduces all four saved weights.
The exported physical-unit tables reproduce both gas-fixed and gas-
marginalized paper SNRs. ASCII and NPZ files round-trip without value changes.
"""
    (output / "README.txt").write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    export(parser.parse_args().output)
