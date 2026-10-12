"""Leading mixed clustering--Poisson correction to the galaxy--ionization term.

Fixed bubble marks and linear halo intensity. This is distinct from the
ionization-density product correction, and is not a revised SNR forecast.
All integration variables and reported spectra use Mpc and solar masses.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ.setdefault('MPLCONFIGDIR', '/tmp/he-mixed-mpl')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np
from scipy.integrate import simpson
from scipy.interpolate import CubicSpline


def uniform_weights(x):
    assert len(x) % 2 == 1
    w = np.ones(len(x))
    w[1:-1:2] = 4
    w[2:-1:2] = 2
    return w * (x[1]-x[0])/3


def transform(r, h, k):
    """Spherical Fourier transform, including 4 pi, with blocked memory."""
    radial = 4*np.pi*r*r*h*uniform_weights(r)
    out = np.empty(len(k))
    for start in range(0, len(k), 256):
        kk = k[start:start+256]
        out[start:start+len(kk)] = radial @ np.sinc(r[:, None]*kk[None, :]/np.pi)
    return out


def mean_profile(model, iz, qmax, refine, log_volume=0.):
    from core.my_units import Mpc
    from QLFmodel.bubble_profiles import lambda_half_mpc, rt_from_reff_mpc, xb_tanh
    probability = model.PR[iz]*model.dR_eff[iz]
    reff = model.R_eff[iz]/Mpc*np.exp(log_volume/3)
    keep = (reff > 0) & (probability > 0)
    reff, probability = reff[keep], probability[keep]
    volumes = model.V_eff[iz, keep]/Mpc**3*np.exp(log_volume)
    width = float(lambda_half_mpc(model.z[iz], model.profile_alpha))
    nodes = np.geomspace(reff.min(), reff.max(), 128*refine)
    offsets = [rt_from_reff_mpc(v, width)-v for v in nodes]
    rt = reff+CubicSpline(np.log(nodes), offsets)(np.log(reff))
    rmax = max(float(rt.max()), 0)+25*width
    dr = min(width/(24*refine), 2*np.pi/(qmax*24*refine))
    nr = int(np.ceil(rmax/dr))//2*2+3
    r = np.linspace(0, rmax, nr)
    rw = 4*np.pi*r*r*uniform_weights(r)
    h = np.zeros(nr)
    for start in range(0, len(rt), 128):
        sl = slice(start, start+128)
        profiles = xb_tanh(r[None, :], rt[sl, None], width)
        actual_volumes = profiles @ rw
        h += (probability[sl]*volumes[sl]/actual_volumes) @ profiles
    np.testing.assert_allclose(h @ rw, probability @ volumes, rtol=2e-12)
    return r, h


def snapshot(model, iz, k, pk, qmax=10., refine=1):
    from core.my_units import Mpc, MSolar
    from core.mass_integrals import integrate_above_mass
    from core.kszfunctions import galaxy_occupation, NFW_FT
    from core.surveyclass import VRO, megamapper
    z = float(model.z[iz])
    r, h = mean_profile(model, iz, qmax, refine)
    # Resolve oscillations out to the complete radial support, even rare tails.
    nq = int(np.ceil(qmax*r[-1]*8*refine/np.pi))//2*2+3
    p = np.linspace(0, qmax, nq)
    hp = transform(r, h, p)
    hk = transform(r, h, k)
    mass = model.m/MSolar
    dn = model.dndm[iz]*MSolar*Mpc**3
    bias = model.b[iz]
    threshold = model.Me/MSolar
    nh = integrate_above_mass(mass, dn, threshold)
    nbh = integrate_above_mass(mass, dn*bias, threshold)
    B = nbh*hp
    P = np.zeros_like(p)
    P[1:] = np.exp(pk(np.log(p[1:])))
    tau = nh*hp[0]
    neutral = np.exp(-tau)
    eps = float(model.eps)
    xtot = 1-eps*neutral
    prefactor = eps*neutral/xtot
    # Retune the paper's uniform volume rescaling perturbatively to keep its
    # mean history fixed: delta ln V = sigma_A^2/(2 tau). Shape derivatives
    # matter; merely replacing the exterior mean prefactor is insufficient.
    step = .004/refine
    hk_shifted = []
    for shift in [-step, step]:
        rr, hh = mean_profile(model, iz, float(k.max()), refine, shift)
        hk_shifted.append(transform(rr, hh, np.r_[0., k]))
    dh_dlnV = (hk_shifted[1]-hk_shifted[0])/(2*step)
    np.testing.assert_allclose(dh_dlnV[0], hp[0]*np.sinh(step)/step, rtol=2e-10)
    dh_dlnV = dh_dlnV[1:]
    # Independent comparison against the native production window transform.
    native_hk = model._bubble_window_for_z(k/Mpc, iz) @ (
        model.PR[iz]*model.dR_eff[iz]*model.V_eff[iz]/Mpc**3)
    transform_error = np.max(np.abs(hk-native_hk))/np.max(np.abs(native_hk))
    np.testing.assert_allclose(hk, native_hk, rtol=3e-4, atol=np.max(abs(hk))*3e-6)
    cuts = [.05, .1, .2, .3, .5, 1., 2., 5., qmax]
    cuts = sorted(set(v for v in cuts if v <= qmax))
    kernels, sigmas, actual_cuts = [], [], []
    for cut in cuts:
        end = min(int(np.searchsorted(p, cut, side='right')), len(p))
        end -= (end+1) % 2
        w = np.zeros_like(p)
        w[:end] = uniform_weights(p[:end])
        kernels.append(w*p*p*P*B/(2*np.pi**2))
        sigmas.append(float(np.sum(w*p*p*P*B*B/(2*np.pi**2))))
        actual_cuts.append(float(p[end-1]))
    kernels = np.array(kernels).T
    xi = np.empty((len(r), len(cuts)))
    for start in range(0, len(r), 128):
        rr = r[start:start+128]
        xi[start:start+len(rr)] = np.sinc(rr[:, None]*p[None, :]/np.pi) @ kernels
    np.testing.assert_allclose(xi[0], kernels.sum(axis=0), rtol=1e-12, atol=1e-12)
    product_ft = np.array([transform(r, h*xx, k) for xx in xi.T])
    Pk = np.exp(pk(np.log(k)))
    ug = NFW_FT(k/Mpc, model.m, z)[0]
    surveys = {}
    for name, survey in [('vro', VRO), ('mm', megamapper)]:
        thr = float(survey.log10_mstellar_thr(z))
        occupation = galaxy_occupation(model.m, z, thr)
        ng = simpson(dn*occupation, x=mass)
        gk = galaxy_occupation(model.m, z, thr, ug)/ng
        hg = integrate_above_mass(mass, dn[:, None]*gk, threshold)
        hgb = integrate_above_mass(mass, dn[:, None]*bias[:, None]*gk, threshold)
        bg = simpson(dn[:, None]*bias[:, None]*gk, x=mass, axis=0)
        one = prefactor*hg*hk
        two = prefactor*bg*nbh*hk*Pk
        mixed = -prefactor*hgb[None, :]*product_ft
        mean_shift = .5*np.array(sigmas)[:, None]*one[None, :]
        retune_shift = prefactor*hg[None, :]*dh_dlnV[None, :]*(
            np.array(sigmas)[:, None]/(2*tau))
        surveys[name] = dict(one_halo=one.tolist(), two_halo=two.tolist(),
                             retained=(one+two).tolist(),
                             mixed_by_cut=mixed.tolist(),
                             mean_prefactor_by_cut=mean_shift.tolist(),
                             fixed_bubbles_total_by_cut=(mixed+mean_shift).tolist(),
                             volume_retune_by_cut=retune_shift.tolist(),
                             fixed_mean_total_by_cut=(mixed+retune_shift).tolist())
    return dict(z=z, k_mpc=k.tolist(), target_x=float(model.x_HeIII[iz]),
                poisson_x=1-neutral, covering_depth=float(tau), host_bias=float(nbh/nh),
                radial_samples=len(r), q_samples=len(p), q_cuts=actual_cuts,
                sigma_A_squared=sigmas, xi_delta_A_zero=xi[0].tolist(),
                fixed_mean_log_volume_shift=(np.array(sigmas)/(2*tau)).tolist(),
                native_transform_peak_relative_error=float(transform_error), surveys=surveys)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tq', type=int, default=4)
    parser.add_argument('--z', type=float, nargs='+', default=[3., 3.5, 4.])
    parser.add_argument('--qmax', type=float, default=10.)
    parser.add_argument('--fine', action='store_true')
    parser.add_argument('--output', default='output/mixed_clustering_poisson/results.json')
    args = parser.parse_args()
    from QLFmodel.qlf_functions import QLF_model
    from core.my_units import Mpc
    source = f'QLFmodel/data_files/Nb_tq_{args.tq}_Me_12.0_C_2_alpha_2.3.csv'
    model = QLF_model(source, bubble_profile='tanh', profile_alpha=2.3)
    indices = sorted(set(int(np.argmin(abs(model.z-z))) for z in args.z))
    redshifts = model.z[indices]
    p, pk = model.ps.lin_spec(redshifts, 1e-5/Mpc, args.qmax/Mpc, n=2048)
    p, pk = p*Mpc, pk/Mpc**3
    # Include both display bins and the exact diagnostic points from prior note.
    edges = np.geomspace(.15, 1.2, 25)
    k = np.unique(np.r_[np.sqrt(edges[:-1]*edges[1:]), .15, .3, np.sqrt(.18), .6, np.sqrt(.72), 1.2])
    result = dict(scope=__doc__, source=source, source_sha256=hashlib.sha256(Path(source).read_bytes()).hexdigest(),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  tq_yr=10**args.tq, qmax=args.qmax, refine=2 if args.fine else 1,
                  normalization='Fixed baseline xtot for source comparison; fixed-bubble and fixed-mean (uniform-volume retuning) first-order variants reported separately.',
                  snapshots=[])
    for row, iz in enumerate(indices):
        print('Computing',float(model.z[iz]),flush=True)
        entry = snapshot(model, iz, k, CubicSpline(np.log(p), np.log(pk[row])), args.qmax, result['refine'])
        result['snapshots'].append(entry)
        print('z',entry['z'],'sigmaA2',entry['sigma_A_squared'][-1],flush=True)
        for name, values in entry['surveys'].items():
            for kval in [.3, np.sqrt(.18), .6, np.sqrt(.72)]:
                j=np.argmin(abs(k-kval))
                print(name,k[j],values['retained'][j],values['mixed_by_cut'][-1][j],
                      values['fixed_bubbles_total_by_cut'][-1][j],flush=True)
        Path(args.output).write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()
