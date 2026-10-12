"""Map published quasar bias into the project's step-function quasar HOD.

Run with ``OMP_NUM_THREADS=2 python -m analysis.quasar_host_mass --plot``.
Only diagnostic files under output/ are written; no forecast inputs change.
Published biases are compared at each sample's mean redshift. The optional
sigma8 rescaling is an amplitude sensitivity check, not a cosmological refit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.integrate import simpson
from scipy.optimize import brentq, minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output/quasar_host_mass_diagnostics.json"
REFERENCES = {
    "Eftekharzadeh2015": "https://academic.oup.com/mnras/article/453/3/2779/1078291",
    "White2012": "https://arxiv.org/abs/1203.5306",
    "Charles2026": "https://arxiv.org/html/2606.27115v1",
    "Timlin2018": "https://arxiv.org/abs/1712.03128",
    "Tinker2010": "https://arxiv.org/abs/1001.3162",
}
# Source tables: Eftekharzadeh Table5, White Table3, Charles Table4.
MEASUREMENTS = [
    ("Eftekharzadeh2015_full", 2.434, 3.54, .10),
    ("Eftekharzadeh2015_z1", 2.297, 3.69, .11),
    ("Eftekharzadeh2015_z2", 2.497, 3.55, .15),
    ("Eftekharzadeh2015_z3", 2.971, 3.57, .09),
    ("White2012_full", 2.39, 3.8, .3),
    ("Charles2026_z1", 2.143, 3.16, .02),
    ("Charles2026_z2", 2.479, 3.66, .02),
    ("Charles2026_z3", 2.878, 4.29, .05),
    ("Charles2026_z4", 3.264, 5.20, .08),
    ("Charles2026_full", 2.477, 3.61, .01),
    ("Timlin2018", 3.38, 6.78, 1.79),
]


def tinker_bias(nu, delta=200):
    """Tinker2010 Eq6/Table2; nu is delta_c/sigma, not its square."""
    y = np.log10(delta)
    cutoff = np.exp(-(4 / y)**4)
    a_cap, a = 1 + .24 * y * cutoff, .44 * y - .88
    c_cap = .019 + .107 * y + .19 * cutoff
    return 1 - a_cap * nu**a / (nu**a + 1.686**a) + .183 * nu**1.5 + c_cap * nu**2.4


def calculate():
    from core.hmf_wrapper import _mass_array, mass_function_interp, Mass_Function
    from core.kszfunctions import halo_bias, DELTA_COLLAPSE, SHETH_TORMEN_A, SHETH_TORMEN_P
    from core.mass_integrals import integrate_above_mass
    from core.my_units import MSolar, Mpc
    from core.cosmology import LITTLE_H, SIGMA8

    zs = np.array(sorted(set([r[1] for r in MEASUREMENTS] + list(np.linspace(2, 5, 31))), reverse=True))
    mass = _mass_array
    density = mass_function_interp(zs)  # dn/dM in natural units, NOT dn/dlogM
    bias = halo_bias(zs, mass)

    def index(z):
        return int(np.flatnonzero(zs == z)[0])

    def integral(i, values, logm):
        return float(integrate_above_mass(mass, values, 10**logm * MSolar))

    def bq(i, logm):
        return integral(i, density[i] * bias[i], logm) / integral(i, density[i], logm)

    def solve(i, target):
        return float(10**brentq(lambda l: bq(i, l) - target, 9, 14))

    rows = []
    for name, z, measured, error in MEASUREMENTS:
        i = index(z)
        inferred = solve(i, measured)
        assert abs(bq(i, np.log10(inferred)) / measured - 1) < 1e-10
        rows.append(dict(measurement=name, z=z, bias=measured, bias_error=error,
                         minimum_mass_msun=inferred, mass_lower=solve(i, measured-error),
                         mass_upper=solve(i, measured+error),
                         mass_in_msun_over_h=inferred * LITTLE_H))

    fixed = []
    for z in [2., 2.143, 2.434, 2.479, 2.878, 3., 3.264, 3.38, 3.5, 4., 4.5, 5.]:
        i = index(z)
        for threshold in [1e12, 1.5e12, 2e12, 3e12, 3.5e12, 5e12, 1e13]:
            logm = np.log10(threshold)
            nh = integral(i, density[i], logm)
            median = 10**brentq(lambda l: integral(i, density[i], l) / nh - .5, logm, 15.99)
            fixed.append(dict(z=z, minimum_mass_msun=threshold, bias=bq(i, logm),
                              mean_host_mass_msun=integral(i, density[i]*mass/MSolar, logm)/nh,
                              median_host_mass_msun=median, number_density_mpc3=nh*Mpc**3))

    # AppendixB's region and fit-range uncertainty prescription, from
    # Charles Tables5/6; these do not include halo-model theory errors.
    ngc = np.array([3.13, 3.67, 4.26, 5.11])
    sgc = np.array([3.22, 3.61, 4.32, 5.26])
    wider_minimum = np.array([3.17, 3.67, 4.49, 5.18])
    desi = [r for r in MEASUREMENTS if r[0].startswith("Charles2026_z")]
    obs = np.array([r[2] for r in desi])
    statistical = np.array([r[3] for r in desi])
    systematic = np.sqrt(((ngc-obs)**2+(sgc-obs)**2)/2+(wider_minimum-obs)**2)
    fits = {}
    for label, factor, errors in [
        ("raw_statistical_only", 1., statistical),
        ("raw_with_observational_systematics", 1., np.hypot(statistical, systematic)),
        ("sigma8_rescaled_statistical_only", .81/SIGMA8, statistical),
        ("sigma8_rescaled_with_observational_systematics", .81/SIGMA8, np.hypot(statistical, systematic)),
    ]:
        def chi2(logm):
            predicted = np.array([bq(index(r[1]), logm) for r in desi])
            return float(np.sum(((predicted-obs*factor)/(errors*factor))**2))
        fit = minimize_scalar(chi2, bounds=(11, 13), method="bounded")
        fits[label] = dict(mass_msun=float(10**fit.x), chi2=float(fit.fun),
                           degrees_of_freedom=3, sigma8_rescaling=factor,
                           observed_bias_error=(errors*factor).tolist())

    checks = {}
    i, logm = index(2.434), np.log10(3.5e12)
    # Independently integrate in physical solar masses and in ln(M/Msun).
    physical_mass = mass / MSolar
    physical_dndm = density[i] * MSolar * Mpc**3
    physical_bias = (integrate_above_mass(physical_mass, physical_dndm*bias[i], 3.5e12)
                     / integrate_above_mass(physical_mass, physical_dndm, 3.5e12))
    start = np.searchsorted(physical_mass, 3.5e12)
    x = np.r_[np.log(3.5e12), np.log(physical_mass[start:])]
    dndln = density[i] * mass
    den = np.interp(x, np.log(physical_mass), dndln)
    num = np.interp(x, np.log(physical_mass), dndln * bias[i])
    log_bias = simpson(num, x=x) / simpson(den, x=x)
    checks["natural_vs_physical_mass_bias_fractional_error"] = float(abs(physical_bias/bq(i, logm)-1))
    checks["dM_vs_dlnM_bias_fractional_error"] = float(abs(log_bias/bq(i, logm)-1))
    assert checks["natural_vs_physical_mass_bias_fractional_error"] < 1e-12
    assert checks["dM_vs_dlnM_bias_fractional_error"] < 1e-4

    native = Mass_Function(z=2.434)
    nu2 = native.mf.nu
    a, p = SHETH_TORMEN_A, SHETH_TORMEN_P
    native_st = 1+(a*nu2-1)/DELTA_COLLAPSE+2*p/(DELTA_COLLAPSE*(1+(a*nu2)**p))
    valid = (physical_mass >= 1e11) & (physical_mass <= 1e14)
    checks["maximum_ST_bias_difference_using_native_hmf_variance"] = float(np.max(abs(bias[i, valid]/native_st[valid]-1)))
    checks["native_hmf_dndm_vs_dndlnm_fractional_error"] = float(np.max(abs(native.dndm[valid]*mass[valid]/native.mf.dndlnm[valid]/native.hmf_h**3*Mpc**3-1)))
    assert checks["native_hmf_dndm_vs_dndlnm_fractional_error"] < 1e-12

    # Illustrate prescription dependence in the same cosmology. This is not
    # an exact reproduction of the different-cosmology source-paper tables.
    def native_threshold(values, target):
        def predicted(l):
            return (integrate_above_mass(native.m, native.dndm*values, 10**l*MSolar)
                    / integrate_above_mass(native.m, native.dndm, 10**l*MSolar))
        return float(10**brentq(lambda l: predicted(l)-target, 9, 14))
    comparison = {"z": 2.434, "target_bias": 3.54,
                  "project_SMT_ST_virial_msun": solve(i, 3.54),
                  "SMT_ST_using_native_hmf_variance_msun": native_threshold(native_st, 3.54)}
    native.mf.update(hmf_model="Tinker08", mdef_model="SOMean", mdef_params={"overdensity": 200})
    native._sync_physical_outputs()
    comparison["Tinker08_Tinker10_200m_same_project_cosmology_msun"] = native_threshold(tinker_bias(np.sqrt(native.mf.nu)), 3.54)
    comparison["note"] = "Mass functions, bias calibrations and mass definitions differ; published tables additionally use different cosmologies. No core prescription was changed."

    files = ["analysis/quasar_host_mass.py", "core/hmf_wrapper.py", "core/kszfunctions.py",
             "core/mass_integrals.py", "core/cosmology.py", "core/camb_wrapper.py", "core/my_units.py"]
    return dict(method="Abundance-weighted mean halo bias above an exact threshold, using project SMT HMF and ST bias; virial masses in physical Msun.",
                h=LITTLE_H, mapped_measurements=rows, fixed_thresholds=fixed,
                desi_four_bin_constant_threshold_fits=fits,
                representative_threshold=dict(mass_msun=3.5e12, predictions=[r for r in fixed if r["minimum_mass_msun"] == 3.5e12]),
                bias_prescription_comparison=comparison, numerical_checks=checks,
                limitations=["Mean-redshift mapping; no selection-weighted clustering refit.",
                             "Sigma8-only rescaling is a sensitivity check, not a full cosmological correction.",
                             "Fits omit halo-model theoretical uncertainty and any bin covariance.",
                             "Using the same threshold at z>3.5 extrapolates the DESI calibration.",
                             "A luminosity-independent HOD cannot reproduce the measured weak luminosity dependence."],
                plot_predictions={"z":zs.tolist(), "bias":{str(v):[bq(j,np.log10(v)) for j in range(len(zs))] for v in [1e12,3.5e12,5e12]}},
                references=REFERENCES,
                source_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in files})


def plot(result):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.2, 4.1))
    curves = result["plot_predictions"]
    for key, values in curves["bias"].items():
        ax.plot(curves["z"], values, label=rf"$M_e={float(key)/1e12:g}\times10^{{12}}\,M_\odot$")
    for prefix, marker, label in [("Charles2026_z","o","DESI DR2 (2026)"),
                                  ("Eftekharzadeh2015_full","s","BOSS (2015)"),
                                  ("Timlin2018","^","Stripe 82 (2018)")]:
        rows = [r for r in result["mapped_measurements"] if r["measurement"].startswith(prefix)]
        ax.errorbar([r["z"] for r in rows], [r["bias"] for r in rows],
                    yerr=[r["bias_error"] for r in rows], fmt=marker, capsize=3, label=label)
    ax.axvspan(3.5,5,color="0.94",zorder=-2)
    ax.set(xlabel="Redshift",ylabel="Quasar bias",xlim=(2,5),ylim=(2,10))
    ax.text(4.2,2.35,"Beyond DESI range",ha="center",fontsize=9,color="0.35")
    ax.legend(fontsize=8,loc="upper left",frameon=False)
    fig.tight_layout()
    path=ROOT/"figures/diagnostics/quasar_host_mass/quasar_host_mass_bias_comparison.pdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot",action="store_true")
    args=parser.parse_args()
    result=calculate()
    if args.plot:
        path=plot(result)
        result["diagnostic_plot"]={"path":str(path.relative_to(ROOT)),"sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    OUTPUT.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:result[k] for k in ["desi_four_bin_constant_threshold_fits","bias_prescription_comparison","numerical_checks"]},indent=2))


if __name__ == "__main__":
    main()
