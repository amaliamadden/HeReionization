"""Batch the Rubin redshift-band covariance without changing its quadrature.

The same three redshift nodes per narrow slice are evaluated together. This
avoids repeated CAMB solves; representative slice errors are checked against
unmodified Delta_Pge. The figure uses the current notebook rendering helper.
"""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import shutil
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/he-pge-refresh-mpl")


def main():
    from scipy.integrate import simpson
    from scipy.interpolate import interp1d, RegularGridInterpolator
    from analysis.pge_bandpowers import coadd_bandpowers
    from analysis.bubble_pdf_cache import cached_bubble_extraction
    from core.my_units import Mpc
    from core.preamble import H
    from core.surveyclass import VRO, CMB_S4, CMB_SO
    from core import kszfunctions as ksz
    from QLFmodel.qlf_functions import QLF_model
    start = time.monotonic()
    out = ROOT/"output/main_pge_refresh"
    out.mkdir(parents=True, exist_ok=True)
    grids = [np.linspace(lo, hi, count+1) for lo, hi, count in
             ((2.1, 3.1, 10), (3.1, 4.1, 10), (4.1, 5.0, 8))]
    intervals = [(float(lo), float(hi)) for edges in grids for lo, hi in zip(edges[:-1], edges[1:])]
    nodes = np.unique(np.concatenate([np.linspace(hi, lo, 3) for lo, hi in intervals]))[::-1]
    centers = np.array([(lo+hi)/2 for lo, hi in intervals])
    row_indices = [np.array([np.argmin(abs(nodes-z)) for z in np.linspace(hi, lo, 3)])
                   for lo, hi in intervals]
    kmin, kmax = .15/Mpc, 1.2/Mpc
    k, k_matrix, edges = ksz._build_short_mode_grid(kmin, kmax, 24, 30)
    kc = np.exp(np.mean(np.log(k_matrix), axis=1))
    scientific_sources = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in [*sorted((ROOT/"core").glob("*.py")),
                                    *sorted((ROOT/"QLFmodel").glob("*.py"))]}
    identity = hashlib.sha256(json.dumps(dict(schema=2, sources=scientific_sources,
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        cmb_inputs={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in sorted((ROOT/"core/cmb").glob("*.csv"))},
        nodes=nodes.tolist(), k_short=k.tolist(), k_edges=edges.tolist(),
        survey_ng=VRO.ngarray.tolist(), survey_bg=VRO.bgarray.tolist()), sort_keys=True).encode()).hexdigest()
    cache = out/f"rubin_redshift_weights_{identity[:24]}.npz"
    cmbs = dict(vro_s4=CMB_S4, vro_so=CMB_SO)
    if cache.exists():
        with np.load(cache) as data: weights = {key: data[key] for key in cmbs}
        print("Rubin weights cache hit", flush=True)
    else:
        print("Computing Rubin spectra at", len(nodes), "unique redshift nodes", flush=True)
        kg, one = ksz.Pgg1h(kmin, kmax, VRO, nodes, n=len(k))
        _, two = ksz.Pgg2h(kmin, kmax, VRO, nodes, n=len(k), halo_model_bias=True)
        np.testing.assert_allclose(kg, k, rtol=1e-12)
        short = {key: ksz._integrate_supported_short_modes(k_matrix, nodes, one+two, cmb)[0]
                 for key, cmb in cmbs.items()}
        cutoff = edges[:-1]/3
        kl, one = ksz.Pgg1h(1e-3/Mpc, max(cutoff), VRO, nodes, n=50)
        _, two = ksz.Pgg2h(kl[0], kl[-1], VRO, nodes, n=50, halo_model_bias=False)
        _, velocity = ksz.Pgv2h(kl[0], kl[-1], VRO, nodes, n=50, halo_model_bias=False)
        integrand = kl[None, :]**2*velocity**2/(one+two)
        long = simpson(integrand[:, None, :]*(kl[None, :]<cutoff[:, None])[None, :, :], x=kl, axis=2)
        weights = {key: value*long/H(nodes)[:, None] for key, value in short.items()}
        np.savez_compressed(cache, **weights, z=nodes, k=kc)
        print("Rubin weights saved", flush=True)
    report = dict(generator=str(Path(__file__).relative_to(ROOT)),
        generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scientific_sources=scientific_sources, weights_cache=str(cache.relative_to(ROOT)),
        redshift_nodes=nodes.tolist(), subbin_edges=[e.tolist() for e in grids],
        settings=dict(k_range_mpc=[.15, 1.2], narrow_k_bins=24, samples_per_k_bin=30,
                      long_k_samples=50, z_samples_per_slice=3, long_mode_bias="external b_g"),
        verification=[], results={}, figures=[])
    with cached_bubble_extraction():
        for alpha in (2.0, 2.3):
            print("Computing Rubin signals alpha", alpha, flush=True)
            model_file=ROOT/f"QLFmodel/data_files/Nb_tq_4_Me_12.0_C_2_alpha_{alpha:.1f}.csv"
            model = QLF_model(str(model_file), bubble_profile="tanh", profile_alpha=alpha)
            supported = VRO.valid_redshift_mask(model.z)
            signal = model.Pge1h(kc, VRO)+model.Pge2h(kc, VRO)
            interpolate = RegularGridInterpolator((model.z[supported], kc), signal[supported], bounds_error=True)
            zz, kk = np.meshgrid(centers, kc, indexing="ij")
            signal = interpolate(np.column_stack((zz.ravel(), kk.ravel()))).reshape(zz.shape)
            coeff = interp1d(model.z, ksz.KSZ_coeff(model), bounds_error=True)(nodes)
            for key, cmb in cmbs.items():
                info = np.array([-VRO.fsky/(3*np.pi**2)*np.trapz(
                    weights[key][ix]*coeff[ix, None]**2, nodes[ix], axis=0) for ix in row_indices])
                assert np.all(info >= 0) and np.all(np.isfinite(info))
                error = np.full_like(info, np.inf)
                np.divide(1, np.sqrt(info), out=error, where=info>0)
                if alpha == 2.3:
                    for ibin in (0, 10, 27):
                        lo, hi = intervals[ibin]
                        print("Checking direct Delta_Pge", key, lo, hi, flush=True)
                        direct = ksz.Delta_Pge(VRO, cmb, model, lo, hi, nzbins=3,
                            kSmin=kmin, kSmax=kmax, nkbins=24)
                        finite = np.isfinite(error[ibin])
                        np.testing.assert_array_equal(finite, np.isfinite(direct[3]))
                        relative = float(np.max(abs(error[ibin, finite]/direct[3][finite]-1)))
                        # CAMB transfer interpolation can differ slightly when
                        # solving all output redshifts together. This tolerance
                        # is far below precision quoted in the manuscript.
                        np.testing.assert_allclose(error[ibin], direct[3], rtol=1e-5)
                        np.testing.assert_allclose(signal[ibin], direct[1]+direct[2], rtol=1e-12)
                        report["verification"].append(dict(case=key, z_range=[lo,hi],
                            max_relative_error=relative, signal_matches_direct=True))
                result, delta = [], []
                offset=0
                for grid in grids:
                    count=len(grid)-1
                    shape=(count, 3, 8)
                    mean, uncertainty=coadd_bandpowers(signal[offset:offset+count].reshape(shape),
                        error[offset:offset+count].reshape(shape), axis=(0,2))
                    result.append(mean);delta.append(uncertainty);offset+=count
                report["results"].setdefault(key,{})[str(alpha)] = dict(z=[2.6,3.6,4.55],
                    power_mpc3=(np.array(result)/Mpc**3).tolist(), error_mpc3=(np.array(delta)/Mpc**3).tolist(),
                    model_file_sha256=hashlib.sha256(model_file.read_bytes()).hexdigest())
            report["elapsed_seconds"]=time.monotonic()-start
            (out/"rubin_redshift_results.json").write_text(json.dumps(report,indent=2)+"\n")

    notebook=json.loads((ROOT/"paper figures.ipynb").read_text())
    namespace={"PGE_Z_ALPHA_VALUES":[2.0,2.3]}
    for index in (0,2,22):exec("".join(notebook["cells"][index]["source"]),namespace)
    for key, filename in (("vro_s4","pge_z_VRO_CMB_S4.pdf"),("vro_so","pge_z_VRO_CMB_SO.pdf")):
        series=[]
        for alpha in (2.0,2.3):
            row=report["results"][key][str(alpha)]
            series.append(dict(z=np.array(row["z"]), y=np.array(row["power_mpc3"])[:,1]*Mpc**3,
                yerr=np.array(row["error_mpc3"])[:,1]*Mpc**3, xerr=np.array([.5,.5,.45]),
                label=fr'$\alpha={alpha}$',color=namespace["xgfs"][2 if alpha==2.0 else 0],
                linestyle="--" if alpha==2.0 else "-",xoffset=.04 if alpha==2.0 else 0))
        namespace["plot_Pge_vs_z"](series,"figures",filename,xlim=(2.,5.1),ylim=None,
                                     legend_title=r'$0.3<k<0.6\ \mathrm{Mpc}^{-1}$')
        shutil.copy2(ROOT/"figures"/filename,ROOT/"paper/figures"/filename)
        report["figures"].append(dict(filename=filename,
            sha256=hashlib.sha256((ROOT/"figures"/filename).read_bytes()).hexdigest()))
    report["plotting_notebook_source_sha256"]=namespace["_notebook_source_digest"]()
    report["complete"]=True
    report["elapsed_seconds"]=time.monotonic()-start
    (out/"rubin_redshift_results.json").write_text(json.dumps(report,indent=2)+"\n")
    print("Finished batched Rubin redshift figures",flush=True)


if __name__ == "__main__":main()
