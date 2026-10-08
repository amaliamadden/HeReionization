"""Seed current notebook cache keys from verified, selectively refreshed arrays.

Migration metadata preserves numerical execution provenance. This is not a
record of full notebook execution. Labels and the SNR driver do not alter the
broad bands; the revised final redshift slice is explicitly checked below.
"""
import ast
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.chdir(ROOT)
os.environ.setdefault("MPLBACKEND","Agg")
os.environ.setdefault("MPLCONFIGDIR","/tmp/he-pge-refresh-mpl")


def main():
    from core.my_units import Mpc
    out=ROOT/"output/main_pge_refresh"
    broad=json.loads((out/"results.json").read_text())
    mm=json.loads((out/"redshift_results.json").read_text())
    rubin=json.loads((out/"rubin_redshift_results.json").read_text())
    assert rubin["complete"]
    assert max(check["max_relative_error"] for check in rubin["verification"])<2e-8
    notebook=json.loads((ROOT/"paper figures.ipynb").read_text())
    old=json.loads((out/"pre_refresh_backup/paper figures.ipynb").read_text())
    def definition(nb,name):
        tree=ast.parse("".join(nb["cells"][25]["source"]))
        return ast.dump(next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name==name))
    assert definition(notebook,"run_pge_case")==definition(old,"run_pge_case")
    assert definition(notebook,"run_pge_large_scale_reference")==definition(old,"run_pge_large_scale_reference")
    ns={"PGE_FIDUCIAL_ALPHA":2.3,"PGE_Z_ALPHA_VALUES":[2.0,2.3]}
    for index in (0,25):exec("".join(notebook["cells"][index]["source"]),ns)
    current=ns["_forecast_source_signature"].copy()
    assert current["python"]==broad["scientific_sources"]["python"]
    ns["pge_alpha_data_file"]=lambda a:str(Path("QLFmodel/data_files")/f"Nb_tq_4_Me_12.0_C_2_alpha_{a:.1f}.csv")
    z=np.unique(np.loadtxt(ns["pge_alpha_data_file"](2.3),delimiter=",",skiprows=1,usecols=2))[::-1]
    model=SimpleNamespace(z=z)
    requested=[]
    original_forecast=ns["forecast_bandpowers"]
    ns["forecast_bandpowers"]=lambda *args,**kwargs:requested.append(kwargs["z_subbins"])
    for lo,hi in ((2.1,3.1),(3.1,4.1),(4.1,5.0)):
        ns["pge_bands"](ns["megamapper"],ns["CMB_HD"],model,lo,hi)
    ns["forecast_bandpowers"]=original_forecast
    assert requested==[10,10,8]
    original_load=ns["load_forecast_cache"]
    records=[]
    def migrate(kind,parameters,fields,data_files=()):
        key=parameters["case"]["key"]
        if kind=="pge_bands":
            source=out/f"bands_{key}.npz"
            with np.load(source) as data:arrays={field:data[field] for field in fields}
            provenance="output/main_pge_refresh/results.json"
        elif kind=="pge_large_scale_reference":
            ns["_forecast_source_signature"]=broad["scientific_sources"]
            source=ns["_forecast_cache_path"](kind,parameters,data_files).resolve()
            values=original_load(kind,parameters,fields,data_files)
            ns["_forecast_source_signature"]=current
            assert values is not None,source
            arrays=dict(zip(fields,values))
            provenance="output/main_pge_refresh/results.json"
        elif kind=="pge_z_bands":
            source_report=mm if key=="mm_hd" else rubin
            row=source_report["results"][key][str(float(parameters["alpha"]))]
            canonical_z=np.array([(lo+min(round(lo+1,10),5.))/2 for lo in np.arange(2.1,5.,1.)])
            np.testing.assert_allclose(canonical_z,row["z"],rtol=0,atol=1e-14)
            arrays=dict(z_centers=canonical_z,pge_sweep=np.array(row["power_mpc3"])*Mpc**3,
                        delta_sweep=np.array(row["error_mpc3"])*Mpc**3)
            source=out/("redshift_results.json" if key=="mm_hd" else "rubin_redshift_results.json")
            provenance=str(source.relative_to(ROOT))
            if parameters["alpha"]==2.3:
                with np.load(out/f"bands_{key}.npz") as saved:
                    np.testing.assert_allclose(arrays["pge_sweep"][1],saved["one"]+saved["two"],rtol=2e-8)
                    np.testing.assert_allclose(arrays["delta_sweep"][1],saved["delta"],rtol=2e-8)
        else:raise ValueError(kind)
        path=ns["save_forecast_cache"](kind,parameters,data_files,**arrays).resolve()
        record=dict(kind=kind,case=key,cache_path=str(path.relative_to(ROOT)),
            cache_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            source_array_path=str(source.relative_to(ROOT)),source_array_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            numerical_provenance_report=provenance,current_notebook_cache_signature=current,
            redshift_subbin_counts=requested if kind=="pge_z_bands" else [10],
            migration="Verified selective outputs; not a full notebook execution")
        path.with_suffix(".migration.json").write_text(json.dumps(record,indent=2)+"\n")
        records.append(record)
        return tuple(arrays[field] for field in fields)
    ns["load_forecast_cache"]=migrate
    for case in ns["PGE_CASES"]:
        ns["run_pge_case"](case)
        ns["run_pge_large_scale_reference"](case)
        for alpha in (2.0,2.3):ns["run_pge_z_sweep"](case,alpha)
    report=dict(generator=str(Path(__file__).relative_to(ROOT)),
        generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        definition_checks=dict(broad_and_reference_functions_identical=True,
            numerical_source_tree_identical=True,subbin_counts=requested,
            headline_middle_sweep_matches_broad=True),caches=records)
    (out/"cache_migration.json").write_text(json.dumps(report,indent=2)+"\n")
    print("Seeded",len(records),"current notebook caches with explicit migration provenance")


if __name__=="__main__":main()
