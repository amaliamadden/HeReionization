"""Snapshot estimate of combined photo-z and gas-fit losses for Figure 9.

Run with the project's scientific Python environment from any directory.
Uses the existing 24-bin, 3.1<z<4.1 coadded Figure 9 spectra and covariance.
Photo-z Fisher-weight ratios are evaluated at representative redshifts, using
short-bin centres and the production 50-point long-mode quadrature. The
coadded signal/gas shapes are held fixed: this is not a redshift-integrated
forecast and does not include bin migration, outliers, RSD, or gas-shape priors.
"""
from pathlib import Path
import hashlib
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('MPLCONFIGDIR', '/tmp/he-photoz-gas-mpl')

import numpy as np
from scipy.integrate import simpson


def projected_snr(signal, templates, error):
    """Whitened projection, equivalent to a joint linear Fisher fit.

    This retains the effect of the correlated, singular residual covariance;
    it does not treat refitted residual bins as independent measurements.
    """
    y = signal / error
    design = templates / error[:, None]
    design /= np.linalg.norm(design, axis=0)
    u, singular, _ = np.linalg.svd(design, full_matrices=False)
    assert singular[-1] > 1e-12 * singular[0]
    residual = y - u @ (u.T @ y)
    np.testing.assert_allclose(u.T @ residual, 0, atol=1e-11)
    fisher = np.column_stack((y, design)).T @ np.column_stack((y, design))
    schur = fisher[0, 0] - fisher[0, 1:] @ np.linalg.solve(fisher[1:, 1:], fisher[1:, 0])
    np.testing.assert_allclose(residual @ residual, schur, rtol=1e-10, atol=1e-11)
    assert np.linalg.norm(residual) <= np.linalg.norm(y) * (1 + 1e-12)
    return float(np.linalg.norm(residual))


def main():
    from core.my_units import Mpc
    from core.preamble import H
    from core.surveyclass import VRO
    from core.kszfunctions import Pgg1h, Pgg2h, Pgv2h

    source = ROOT / 'output/pge_separation_simple.json'
    report = json.loads(source.read_text())
    case = report['examples']['12.0']['cases']['vro_so']
    k = np.array(case['k_mpc']) / Mpc
    edges = np.geomspace(*report['k_range_mpc'], len(k) + 1) / Mpc
    signal = np.array(case['reion'])
    error = np.array(case['error_used_for_weights'])
    gas = np.array(case['gas'])
    # Recover the exact coadded matter template saved implicitly in Figure 9's
    # fitted gas model, avoiding a replacement by a single-redshift shape.
    fit = case['fits']['matter_plus_constant']
    a, b = fit['gas_amplitudes']
    matter = (gas - np.array(fit['gas_residual']) - b) / a
    designs = {'gas_amplitude': gas[:, None],
               'matter_plus_constant': np.column_stack((matter, np.ones_like(matter)))}
    for name, design in designs.items():
        old_name = 'fixed_gas_shape' if name == 'gas_amplitude' else name
        saved = np.array(case['fits'][old_name]['surviving_reionization'])
        np.testing.assert_allclose(projected_snr(signal, design, error),
                                   np.linalg.norm(saved / error), rtol=1e-10)

    z = np.array([4., 3.5, 3.])
    _, short1 = Pgg1h(k[0], k[-1], VRO, z, n=len(k))
    grid, short2 = Pgg2h(k[0], k[-1], VRO, z, n=len(k), halo_model_bias=True)
    np.testing.assert_allclose(grid, k, rtol=1e-12)
    kl, long1 = Pgg1h(.001/Mpc, max(edges[:-1]/3), VRO, z, n=50)
    _, long2 = Pgg2h(kl[0], kl[-1], VRO, z, n=50, halo_model_bias=True)
    _, velocity = Pgv2h(kl[0], kl[-1], VRO, z, n=50, halo_model_bias=True)
    short, long = short1 + short2, long1 + long2
    noise = 1 / VRO.ng(z)
    mask = kl[None, :] < edges[:-1, None] / 3
    base = kl[None, :]**2 * velocity**2 / long
    denominator = simpson(base[:, None, :] * mask[None, :, :], x=kl, axis=-1)
    rows = []
    for s in (0., .02, .03, .05):
        previous = None
        for order in (64, 128):
            mu, weights = np.polynomial.legendre.leggauss(order)
            mu, weights = (mu + 1)/2, weights/2
            sigma_chi = s*(1+z)/H(z)
            q = np.exp(-(sigma_chi[:, None, None]*kl[None, :, None]*mu[None, None, :])**2)
            # q=W^2. Two galaxy legs supply W^4 in the squared signal.
            # Damping applies to clustering but never to Poisson noise.
            lr = q*long[:, :, None] / (q*(long-noise[:, None])[:, :, None] + noise[:, None, None])
            sr = q[:, None, :, :]*short[:, :, None, None] / (
                q[:, None, :, :]*(short-noise[:, None])[:, :, None, None] + noise[:, None, None, None])
            damping = np.sum(3*mu**2*weights*lr[:, None, :, :]*sr, axis=-1)
            ratio = simpson(base[:, None, :]*mask[None, :, :]*damping, x=kl, axis=-1) / denominator
            if previous is not None:
                np.testing.assert_allclose(ratio, previous, rtol=2e-5)
            previous = ratio
        if s == 0:
            np.testing.assert_allclose(ratio, 1, rtol=1e-12)
        assert np.all((ratio > 0) & (ratio <= 1 + 1e-12))
        for iz, redshift in enumerate(z):
            updated_error = error / np.sqrt(ratio[iz])
            row = dict(sigma_z_over_1pz=s, snapshot_z=redshift,
                       fixed_gas_snr=float(np.linalg.norm(signal/updated_error)),
                       **{name+'_snr': projected_snr(signal, design, updated_error)
                          for name, design in designs.items()},
                       gas_amplitude_radius_variants_snr=[
                           projected_snr(signal, np.array(g)[:, None], updated_error)
                           for g in case['gas_completion']['gas_variants']],
                       fisher_weight_ratio=ratio[iz].tolist())
            rows.append(row)
            print({key: value for key, value in row.items() if key != 'fisher_weight_ratio'}, flush=True)
    out = dict(method=__doc__, source=str(source.relative_to(ROOT)),
               source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
               script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               model=report['model_options'], host_mass_msun=1e12,
               survey='VRO / CMB-SO', z_range=report['z_range'],
               k_range_mpc=report['k_range_mpc'], nbins=len(k),
               smoothing_radii_mpc=case['gas_completion']['radii_mpc'], results=rows,
               checks=['Zero-scatter reproduces saved Figure 9 fits.',
                       '64/128-node angular quadrature agrees within 2e-5.',
                       'Projection equals joint Fisher Schur complement.',
                       'Residual is orthogonal to gas nuisance directions.'])
    (ROOT/'output/photoz_gas_estimate.json').write_text(json.dumps(out, indent=2)+'\n')


if __name__ == '__main__':
    main()
