"""Export a galaxy--matter supplement on the exact FLAMINGO handoff grid.

Run with OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg python -m
forecasts.paper.export_flamingo_pgm. The original handoff is read-only.
This is an NFW halo-model prediction, not a measurement from FLAMINGO.
"""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np
from scipy.integrate import simpson

from forecasts.snr.snr_grid import ROOT, digest

HANDOFF = ROOT / "output/forecasts/flamingo_handoff"
OUT = ROOT / "output/forecasts/flamingo_pgm"
CASES = {"mm": ["mm_hd", "mm_aso"], "vro": ["vro_aso", "vro_so"]}
MATTER_REFERENCE = "https://www.aanda.org/articles/aa/full_html/2020/09/aa38308-20/aa38308-20.html"


def matter_kernel(mass, dndm, bias, profile, rho_m):
    """Normalize matter profiles and complete their two-halo bias integral.

    ``profile[:, 0]`` is the k=0 NFW monopole. Missing low-mass halos have
    the profile of the lowest resolved mass (Mead et al. 2020, Eq. A.8).
    This additive correction preserves the resolved halo abundance.
    """
    u = profile / profile[:, :1]
    resolved = simpson((dndm * bias * mass / rho_m)[:, None] * u,
                       x=mass, axis=0)
    missing = 1 - resolved[0]
    return u, resolved + missing * u[0], resolved, missing


def galaxy_matter_spectra(k, z, surveys):
    """Return spectra in project units, with decreasing z and increasing k.

    Both fields are fractional overdensities. The galaxy normalization is
    the integrated HOD density, exactly as in core.kszfunctions.beta_g.
    The HOD thresholds and satellite profiles are those of the handoff.
    """
    k, z = np.asarray(k, dtype=float), np.asarray(z, dtype=float)
    if (k.ndim != 1 or len(k) < 2 or not np.all(np.isfinite(k))
            or np.any(k <= 0) or np.any(np.diff(k) <= 0)
            or not np.allclose(k, np.geomspace(k[0], k[-1], len(k)),
                               rtol=1e-12, atol=0)):
        raise ValueError("k must be a positive increasing logarithmic grid")
    if (z.ndim != 1 or not len(z) or not np.all(np.isfinite(z))
            or np.any(np.diff(z) >= 0)):
        raise ValueError("z must be finite and strictly decreasing")

    from core import kszfunctions as ksz
    from core.hmf_wrapper import _mass_array as mass, mass_function_interp
    from core.my_units import OmegaM, RhoCrit

    for survey in surveys.values():
        survey.validate_redshifts(z)
    rho_m = OmegaM * RhoCrit  # Present-day mean: comoving density.
    dndm = mass_function_interp(z)
    bias = ksz.halo_bias(z, mass)
    kc, linear = ksz.ps.lin_spec(z, k[0], k[-1], n=len(k))
    np.testing.assert_allclose(kc, k, rtol=1e-12, atol=0)
    # CAMB's logarithmic grid differs only by floating-point roundoff.
    linear = np.array([np.interp(k, kc, row) for row in linear])
    shape = (len(z), len(k))
    result = dict(linear=linear, beta_m=np.empty(shape),
                  beta_m_resolved=np.empty(shape),
                  resolved_mass_fraction=simpson(dndm * mass / rho_m,
                                                x=mass, axis=1),
                  missing_matter_bias=np.empty(len(z)))
    thresholds = {}
    for tag, survey in surveys.items():
        thresholds[tag] = survey.log10_mstellar_thr(z)
        result[tag + "_ng"] = survey.ng(z)
        result[tag + "_ng_hod"] = np.empty(len(z))
        result[tag + "_log10_mstellar_thr"] = thresholds[tag]
        for field in ("one", "two", "beta_g"):
            result[tag + "_" + field] = np.empty(shape)

    for i, zi in enumerate(z):
        # Share the expensive transform across both galaxy samples. Matter
        # uses the full halo mass range, not the Sorini gas-fit mass window.
        raw = ksz.NFW_FT(np.r_[0., k], mass, zi)[0]
        u, beta_m, resolved, missing = matter_kernel(
            mass, dndm[i], bias[i], raw, rho_m)
        np.testing.assert_allclose(beta_m[0], 1., rtol=0, atol=2e-15)
        result["beta_m"][i] = beta_m[1:]
        result["beta_m_resolved"][i] = resolved[1:]
        result["missing_matter_bias"][i] = missing
        for tag in surveys:
            threshold = thresholds[tag][i]
            start = ksz._occupied_mass_start(mass, zi, threshold)
            m, dn = mass[start:], dndm[i, start:]
            ng = simpson(dn * ksz.galaxy_occupation(m, zi, threshold), x=m)
            # Preserve the existing galaxy kernel's satellite quadrature;
            # only the new matter profile is monopole-normalized.
            occupation = ksz.galaxy_occupation(m, zi, threshold, raw[start:, 1:])
            galaxy_weight = dn[:, None] * occupation / ng
            bg = simpson(galaxy_weight * bias[i, start:, None], x=m, axis=0)
            result[tag + "_ng_hod"][i] = ng
            result[tag + "_beta_g"][i] = bg
            result[tag + "_one"][i] = simpson(
                galaxy_weight * (m / rho_m)[:, None] * u[start:, 1:],
                x=m, axis=0)
            result[tag + "_two"][i] = linear[i] * bg * beta_m[1:]
        if (i + 1) % 5 == 0 or i + 1 == len(z):
            print(f"Computed Pgm redshift {i + 1}/{len(z)}", flush=True)

    for tag in surveys:
        result[tag + "_total"] = result[tag + "_one"] + result[tag + "_two"]
    for name, value in result.items():
        if not np.all(np.isfinite(value)):
            raise ValueError(f"Nonfinite Pgm output: {name}")
    return result


def checked_handoff(folder):
    """Reject changed inputs or scientific sources before computing anything."""
    folder = Path(folder)
    metadata = json.loads((folder / "metadata.json").read_text())
    for name, expected in metadata["source_sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Scientific source differs from handoff: {name}")
    for name, expected in metadata["files_sha256"].items():
        if digest(folder / name) != expected:
            raise ValueError(f"Handoff input hash mismatch: {name}")
    with np.load(folder / "forecast_tables.npz", allow_pickle=False) as saved:
        z, k = saved["z"].copy(), saved["k_Mpc_inv"].copy()
    if (z.shape != (30,) or k.shape != (56,)
            or np.any(np.diff(z) <= 0) or np.any(np.diff(k) <= 0)
            or not np.all(np.isfinite(z)) or not np.all(np.isfinite(k))):
        raise ValueError("Expected the increasing 30 x 56 handoff grid")
    coordinates = np.column_stack((np.repeat(z, len(k)), np.tile(k, len(z))))
    for cases in CASES.values():
        for case in cases:
            np.testing.assert_array_equal(np.loadtxt(folder / f"{case}.txt")[:, :2],
                                          coordinates)
    return metadata, z, k


def export(handoff=HANDOFF, output=OUT):
    handoff, output = Path(handoff), Path(output)
    if handoff.resolve() == output.resolve():
        raise ValueError("Use a separate output directory for the Pgm supplement")
    original, z, k = checked_handoff(handoff)
    from core import kszfunctions as ksz
    from core.hmf_wrapper import _mass_array
    from core.my_units import Mpc, MSolar
    from core.surveyclass import megamapper, VRO

    surveys = dict(mm=megamapper, vro=VRO)
    result = galaxy_matter_spectra(k / Mpc, z[::-1], surveys)
    checks = dict(original_source_and_file_hashes_verified=True,
                  grid_exactly_matches_all_four_handoff_tables=True,
                  matter_bias_at_zero_equals_one=True)
    arrays = dict(z=z, k_Mpc_inv=k, Pmm_linear_Mpc3=result["linear"][::-1] / Mpc**3)
    for name in ("beta_m", "beta_m_resolved", "resolved_mass_fraction", "missing_matter_bias"):
        arrays[name] = result[name][::-1]
    for tag, survey in surveys.items():
        # Independent call through the existing forecast code verifies the
        # galaxy selection, redshift order and galaxy-side normalization.
        expected = ksz.beta_g(z[::-1], k / Mpc, survey)
        bg = result[tag + "_beta_g"]
        np.testing.assert_allclose(bg, expected, rtol=2e-13, atol=0)
        checks[tag + "_beta_g_max_relative_error"] = float(np.max(np.abs(bg / expected - 1)))
        density_error = np.max(np.abs(result[tag + "_ng_hod"] / result[tag + "_ng"] - 1))
        if density_error > 1e-3:
            raise ValueError(f"HOD density mismatch for {tag}: {density_error}")
        checks[tag + "_hod_density_max_relative_error"] = float(density_error)
        for source, target in (("one", "Pgm_1h_Mpc3"), ("two", "Pgm_2h_Mpc3"),
                               ("total", "Pgm_Mpc3")):
            arrays[tag + "_" + target] = result[tag + "_" + source][::-1] / Mpc**3
        arrays[tag + "_beta_g"] = bg[::-1]
        arrays[tag + "_ng_Mpc_minus3"] = result[tag + "_ng"][::-1] * Mpc**3
        arrays[tag + "_ng_hod_Mpc_minus3"] = result[tag + "_ng_hod"][::-1] * Mpc**3
        arrays[tag + "_log10_mstellar_thr"] = result[tag + "_log10_mstellar_thr"][::-1]

    output.mkdir(parents=True, exist_ok=True)
    exported = []
    for tag in surveys:
        table = np.column_stack((np.repeat(z, len(k)), np.tile(k, len(z)),
                                 *(arrays[tag + "_" + name].ravel() for name in
                                   ("Pgm_Mpc3", "Pgm_1h_Mpc3", "Pgm_2h_Mpc3"))))
        name = f"{tag}_pgm.txt"
        np.savetxt(output / name, table, fmt="%.17e", header=(
            f"{tag}; NFW galaxy x total-matter overdensity; real-space halo model\n"
            "z k_Mpc_inv Pgm_Mpc3 Pgm_1h_Mpc3 Pgm_2h_Mpc3"))
        np.testing.assert_array_equal(np.loadtxt(output / name), table)
        exported.append(name)
    np.savez_compressed(output / "pgm_tables.npz", **arrays)
    with np.load(output / "pgm_tables.npz", allow_pickle=False) as saved:
        for name, value in arrays.items():
            np.testing.assert_array_equal(saved[name], value)
    exported.append("pgm_tables.npz")
    shutil.copyfile(Path(__file__).with_name("flamingo_pgm_example.py"), output / "example.py")
    exported.append("example.py")
    checks["ASCII_and_NPZ_roundtrips_exact"] = True
    metadata = dict(
        description="NFW halo-model galaxy--total-matter cross power on the FLAMINGO handoff grid",
        grid=original["grid"], cosmology=original["cosmology"], cases=CASES,
        galaxy_inputs={tag: survey.source for tag, survey in surveys.items()},
        galaxy_normalization="Integrated HOD number density, matching core.kszfunctions.beta_g; target survey density also provided",
        galaxy_bias="HOD beta_g(k) for both samples, matching the small-scale halo-model convention; MegaMapper's external long-mode covariance bias is not substituted",
        matter_profile="Virial NFW, Duffy concentration from core.kszfunctions.NFW_FT; divide each matter profile by its k=0 monopole",
        mass_range_Msun=(_mass_array[[0, -1]] / MSolar).tolist(),
        matter_normalization="Present-day OmegaM * RhoCrit; total matter treated as one NFW field, with no separate baryon or neutrino profiles",
        low_mass_correction="beta_m(k) = integral[dM dn/dM b M/rho_m u_m(k)] + (1-integral[dM dn/dM b M/rho_m]) u_m(k,M_min); two-halo term only",
        low_mass_reference=MATTER_REFERENCE,
        limitations="Standard uncompensated 1h+2h halo model; no halo exclusion, baryonic feedback, separate neutrino clustering, RSD, photo-z, electron factors or added Poisson 1/ng term. Not a FLAMINGO simulation measurement.",
        checks=checks, source_sha256=original["source_sha256"],
        input_sha256={name: digest(handoff / name) for name in
                      ("metadata.json", "forecast_tables.npz", "mm_hd.txt", "mm_aso.txt", "vro_aso.txt", "vro_so.txt")},
        exporter_sha256=digest(Path(__file__)),
        software={name: version(name) for name in ("numpy", "scipy", "camb", "hmf", "astropy")},
    )
    write_readme(output, metadata)
    exported.append("README.txt")
    metadata["files_sha256"] = {name: digest(output / name) for name in exported}
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    exported.append("metadata.json")
    archive = output.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for name in exported:
            bundle.write(output / name, arcname=f"flamingo_pgm/{name}")
    print(f"Wrote {archive}", flush=True)
    return metadata


def write_readme(output, metadata):
    text = f"""GALAXY--MATTER POWER: FLAMINGO HANDOFF SUPPLEMENT

mm_pgm.txt applies to mm_hd and mm_aso (MegaMapper).
vro_pgm.txt applies to vro_aso and vro_so (Rubin/VRO).
The CMB experiment does not change P_gm. These are analytic NFW halo-model
predictions using the handoff cosmology and density-matched galaxy HODs,
not power spectra measured from the FLAMINGO simulations.

Each whitespace-delimited table has 1680 rows on the EXACT original 30 x 56
(z,k) grid, increasing z first and increasing k within each redshift.
Columns (zero-based):
  0 z
  1 k_Mpc_inv
  2 Pgm_Mpc3       total = 1h + 2h
  3 Pgm_1h_Mpc3
  4 Pgm_2h_Mpc3
P_gm cross-correlates galaxy and TOTAL MATTER fractional overdensities.
Units are comoving Mpc: k in Mpc^-1, P in Mpc^3, no little-h factors.
To convert: k_[h/Mpc] = k_Mpc_inv/h; P_[(Mpc/h)^3] = P_Mpc3*h^3,
with h = {metadata['cosmology']['LITTLE_H']}.
All k nodes have physical spectra, including nodes where the handoff G=0.

pgm_tables.npz contains z, k_Mpc_inv, mm_Pgm_Mpc3, vro_Pgm_Mpc3,
and the corresponding _Pgm_1h_Mpc3 and _Pgm_2h_Mpc3 arrays in [z,k] order.
It also supplies Pmm_linear_Mpc3, beta_m, beta_m_resolved, each sample's
beta_g, survey and HOD number densities, stellar-mass thresholds, the
resolved mass fraction and missing_matter_bias. The last two have shape [z].
example.py checks the files and loads both spectra using only NumPy.
metadata.json records the original handoff/source hashes and conventions.

MODEL
Let n(M)=dn/dM, rho_m=OmegaM*rho_crit,0, and
  N_g(k,M) = <N_c> + <N_s> u_sat(k,M),
  n_g = integral dM n(M) [<N_c> + <N_s>].
Then
  Pgm_1h = integral dM n(M) N_g(k,M) [M/rho_m] u_m(k,M) / n_g,
  beta_g = integral dM n(M) b(M) N_g(k,M) / n_g,
  Pgm_2h = P_linear(k,z) beta_g(k,z) beta_m(k,z).
The stellar-mass HOD, virial halo masses, SMT mass function, Sheth--Tormen
bias and satellite profiles come from the unchanged forecast sources.
The matter NFW profile is divided by its numerical k=0 monopole so u_m(0)=1.
The HOD density normalizes both terms, matching the existing beta_g routine;
the target survey density is also included to expose interpolation error.
Both samples use the HOD beta_g, as for the small-scale halo-model spectra.
MegaMapper's empirical bias used in the long-mode covariance is a separate
prescription; it is not substituted into this galaxy--matter model.

The full existing mass grid spans {metadata['mass_range_Msun'][0]:.6g} to
{metadata['mass_range_Msun'][1]:.6g} Msun. The Sorini gas-fit mass cut and the
quasar-host threshold are not matter cuts and are not used here.
Define B = integral dM n(M) b(M) M/rho_m on this finite mass grid. We use
  beta_m(k) = integral dM n(M) b(M) M/rho_m u_m(k,M)
              + (1-B) u_m(k,M_min).
This accounts for unresolved low-mass matter in the TWO-HALO term and
enforces beta_m(0)=1. beta_m_resolved stores the integral before correction;
missing_matter_bias stores 1-B. See Mead et al. (2020), Appendix A, Eq. A.8:
{MATTER_REFERENCE}

This is the standard uncompensated halo model: the one-halo term retains
its low-k constant. No halo-exclusion or compensation model is added.
Total matter is approximated by one NFW field; baryonic feedback and
separate neutrino profiles are not modeled. No RSD, photo-z window,
helium/ionization factors, gas template, or Poisson 1/n_g term is added.
These tables do not alter the original P_ge, G, or saved paper SNRs.

REPRODUCE
From the project root:
  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg python -m forecasts.paper.export_flamingo_pgm
The exporter verifies the original handoff and scientific source hashes,
checks beta_g against the existing code, checks beta_m(0)=1, and verifies
exact coordinate agreement and lossless ASCII/NPZ round trips.
"""
    (output / "README.txt").write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handoff", type=Path, default=HANDOFF)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    export(args.handoff, args.output)
