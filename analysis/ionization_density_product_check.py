"""Audit the omitted ionization-density product; no production model changes.

Exact Poisson (unclustered halo) sector, with the existing bubble marks and
resolved compensated gas profiles, plus a leading conditional-mean response
estimate for the two-halo term. This is NOT the full clustered correction or
a revised SNR. See output/ionization_density_product_check.txt for derivation.
All numerical integrals below use Mpc and solar masses.
"""
from pathlib import Path
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ.setdefault('MPLCONFIGDIR', '/tmp/he-product-mpl')

import numpy as np
from scipy.integrate import simpson
from scipy.interpolate import CubicSpline
from scipy.special import erf
from scipy.stats import poisson


def check_poisson_identity():
    """Independent direct summation checks the exact mean and cross moment.

    One-cell analogue: g=e=N/lambda, x=1-(1-b)^N. This has the same Poisson
    generating functional as the spatial model, including overlapping bubbles.
    """
    worst = 0.0
    for lam in [.05, .5, 3., 20.]:
        n = np.arange(200)
        prob = poisson.pmf(n, lam)
        g = n / lam
        for b in [0., .2, .8, 1.]:
            for eps in [0., .07, 1.]:
                x = 1 - (1-b)**n
                eion = g * (1-eps+eps*x)
                neutral = np.exp(-lam*b)
                q = 1-eps*neutral
                mean = q+eps*neutral*b
                cov = q/lam+eps*neutral*(b/lam+(1-b)*b)
                measured_mean = prob @ eion
                measured_cov = prob @ ((g-1)*eion)
                np.testing.assert_allclose([measured_mean, measured_cov],
                                           [mean, cov], rtol=1e-11, atol=1e-12)
                worst = max(worst, abs(measured_mean-mean), abs(measured_cov-cov))
    # Two independent cells also check the distinct-halo subtraction -J B,
    # signed compensated profiles, and a nontrivial separation from galaxies.
    n0, n1 = np.meshgrid(np.arange(100), np.arange(100), indexing='ij')
    for rates, gas_weights, bubbles in [
        ((.2, .8), (2., -.5), (.7, .2)),
        ((1., 3.), (.4, .2), (.3, .9)),
        ((.5, .5), (0., 1.), (.8, .4)),
    ]:
        l0, l1 = rates
        e0, e1 = gas_weights
        b0, b1 = bubbles
        prob = poisson.pmf(n0, l0)*poisson.pmf(n1, l1)
        g = n0/l0
        e = 1+e0*(n0-l0)+e1*(n1-l1)
        Q = (1-b0)**n0*(1-b1)**n1
        u = np.exp(-l0*b0-l1*b1)
        J = l0*e0*b0+l1*e1*b1
        eps = .07
        q = 1-eps*u
        mean = q+eps*u*J
        cov = q*e0+eps*u*(e0*b0+(1-J)*b0)
        actual = [np.sum(prob*e*(1-eps*Q)),
                  np.sum(prob*(g-1)*e*(1-eps*Q))]
        np.testing.assert_allclose(actual, [mean, cov], rtol=1e-11, atol=1e-12)
        worst = max(worst, float(np.max(np.abs(np.array(actual)-[mean, cov]))))
    return worst


def smooth_patch(r, radius, sigma):
    """Normalized top hat convolved with a 3D Gaussian, in Mpc^-3."""
    r = np.asarray(r)
    a = (radius+r)/(np.sqrt(2)*sigma)
    b = (radius-r)/(np.sqrt(2)*sigma)
    safe = np.maximum(r, 1e-10)
    f = .5*(erf(a)+erf(b))+sigma/(np.sqrt(2*np.pi)*safe)*(np.exp(-a*a)-np.exp(-b*b))
    f = np.where(r == 0, erf(radius/(np.sqrt(2)*sigma))
                 - np.sqrt(2/np.pi)*radius/sigma*np.exp(-radius**2/(2*sigma**2)), f)
    return f/(4*np.pi*radius**3/3)


def snapshot(model, target_z, radial_samples=513, profile_nodes=128, *,
             survey=None, k_mpc=None, linear_power=None, smoothing_radii=None):
    from core.my_units import Mpc, MSolar, OmegaM, RhoCrit
    from core.surveyclass import VRO
    from core.kszfunctions import galaxy_occupation, NFW_FT, beta_g
    from core.mass_integrals import integrate_above_mass
    from core.gasprofile import m200c_from_mvir, mass_mask_pge, r200c, eta_simba50
    from QLFmodel.bubble_profiles import lambda_half_mpc, rt_from_reff_mpc, xb_tanh

    survey = VRO if survey is None else survey

    iz = int(np.argmin(abs(model.z-target_z)))
    z = float(model.z[iz])
    eps = model.eps
    # The exact unclustered overlap rule uses the actual covering depth.
    # It differs slightly from the prescribed global history because of table
    # discretization. Record both and use Poisson mean consistently here.
    neutral = np.exp(-model.X_poisson[iz])
    q = 1-eps*neutral
    k = np.geomspace(.15, 1.2, 25) if k_mpc is None else np.asarray(k_mpc)
    mass = model.m/MSolar
    dn = model.dndm[iz]*MSolar*Mpc**3
    rho = OmegaM*RhoCrit/(MSolar/Mpc**3)
    thr = float(survey.log10_mstellar_thr(z))
    occupation = galaxy_occupation(model.m, z, thr)
    ng = simpson(dn*occupation, x=mass)
    ug = NFW_FT(k/Mpc, model.m, z)[0]
    gk = galaxy_occupation(model.m, z, thr, ug)/ng
    host_threshold = model.Me/MSolar
    host_g = integrate_above_mass(mass, dn[:, None]*gk, host_threshold)
    host_n = integrate_above_mass(mass, dn, host_threshold)
    host_bias = integrate_above_mass(mass, dn*model.b[iz], host_threshold)/host_n

    probability = model.PR[iz]*model.dR_eff[iz]
    reff = model.R_eff[iz]/Mpc
    keep = (reff > 0) & (probability > 0)
    reff, probability = reff[keep], probability[keep]
    width = float(lambda_half_mpc(z, model.profile_alpha))
    nodes = np.geomspace(reff.min(), reff.max(), profile_nodes)
    offsets = np.array([rt_from_reff_mpc(r, width)-r for r in nodes])
    rt = reff+CubicSpline(np.log(nodes), offsets)(np.log(reff))

    m200 = m200c_from_mvir(model.m, z)
    resolved = mass_mask_pge(m200)
    m, number = mass[resolved], dn[resolved]
    r200 = r200c(m200[resolved], z)/Mpc
    eta = eta_simba50(m200[resolved], z)
    rl = (3*m/(4*np.pi*rho))**(1/3)
    radii = [.5, 1., 2.] if smoothing_radii is None else list(smoothing_radii)
    rgrid = np.linspace(0, max(rl)+10*max(radii), 8*radial_samples+1)
    bgrid = np.empty_like(rgrid)
    for start in range(0, len(rgrid), 256):
        rr = rgrid[start:start+256]
        bgrid[start:start+256] = probability @ xb_tanh(rr[None, :], rt[:, None], width)
    def bubble(r):
        return np.interp(r, rgrid, bgrid)

    # Positive gas profile, using the same finite radial interval and slope.
    rgas = r200[:, None]*np.linspace(.05, 1., radial_samples)
    radial_gas = rgas**2*(rgas/r200[:, None])**(-eta[:, None])
    radial_gas /= simpson(radial_gas, x=rgas, axis=1)[:, None]
    gas_b = radial_gas*bubble(rgas)
    sinc_gas = np.sinc(rgas[:, :, None]*k[None, None, :]/np.pi)
    ub = simpson(gas_b[:, :, None]*sinc_gas, x=rgas[:, :, None], axis=1)
    ub0 = simpson(gas_b, x=rgas, axis=1)
    uk = simpson(radial_gas[:, :, None]*sinc_gas, x=rgas[:, :, None], axis=1)

    window = model._bubble_window_for_z(k/Mpc, iz)
    mean_bubble_ft = window @ (model.PR[iz]*model.dR_eff[iz]*model.V_eff[iz]/Mpc**3)
    B = host_g*mean_bubble_ft
    one = eps*neutral/q*B
    if linear_power is None:
        grid, linear = model.ps.lin_spec(np.array([z]), k[0]/Mpc, k[-1]/Mpc, n=len(k))
        np.testing.assert_allclose(grid*Mpc, k, rtol=1e-10)
        linear = linear[0]/Mpc**3
    else:
        linear = np.asarray(linear_power(k))
    bg = beta_g(np.array([z]), k/Mpc, survey)[0]
    two = eps*neutral/q*host_n*host_bias*mean_bubble_ft*bg*linear
    results = []
    for sigma in radii:
        rr = (rl[:, None]+10*sigma)*np.linspace(0, 1, radial_samples)[None, :]
        patch = 4*np.pi*rr**2*smooth_patch(rr, rl[:, None], sigma)
        # Independent normalization check on convolution quadrature.
        np.testing.assert_allclose(simpson(patch, x=rr, axis=1), 1, rtol=1e-6)
        sinc = np.sinc(rr[:, :, None]*k[None, None, :]/np.pi)
        wb = simpson((patch*bubble(rr))[:, :, None]*sinc, x=rr[:, :, None], axis=1)
        wb0 = simpson(patch*bubble(rr), x=rr, axis=1)
        wc = simpson(patch[:, :, None]*sinc, x=rr[:, :, None], axis=1)
        from analysis.gas_completion import top_hat_window
        expected_wc = np.exp(-.5*(sigma*k)**2)[None, :]*top_hat_window(rl[:, None]*k)
        np.testing.assert_allclose(wc, expected_wc, atol=1e-6)
        h = ub-wb
        h0 = ub0-wb0
        weight = number*m/rho
        J = integrate_above_mass(m, weight*h0, host_threshold)
        D = integrate_above_mass(m, weight[:, None]*gk[resolved]*h, host_threshold)
        Cgas = simpson(weight[:, None]*gk[resolved]*(uk-wc), x=m, axis=0)
        product = neutral*(D-J*B)
        # Convert raw density correction to the production q-normalized units.
        correction = eps/q*product
        # Response of E[e*x | delta_lin] to a linear density mode, keeping
        # the internal Poisson average exact. This neglects clustering terms
        # in conditional shot covariance and nonlinear density bispectra.
        Jbias = integrate_above_mass(m,
            weight[:, None]*model.b[iz, resolved, None]*h, host_threshold)
        Bbias = host_n*host_bias*mean_bubble_ft
        correction_two = eps*neutral/q*bg*(Jbias-J*Bbias)*linear
        mean_exact = q+eps*neutral*J
        old_poisson = Cgas+one
        exact_poisson = (q*Cgas+eps*neutral*(D+(1-J)*B))/mean_exact
        # Check general normalized identity, including corrected mean.
        np.testing.assert_allclose(exact_poisson,
            q/mean_exact*(old_poisson+correction), rtol=1e-12, atol=1e-12)
        results.append(dict(Rd_mpc=sigma, J=J, mean_ionized_electron_fraction=mean_exact,
                            mean_relative_shift=(mean_exact/q-1),
                            product_correction_mpc3=correction.tolist(),
                            product_to_retained_1h=(correction/one).tolist(),
                            product_to_retained_total=(correction/(one+two)).tolist(),
                            response_2h_correction_mpc3=correction_two.tolist(),
                            combined_correction_mpc3=(correction+correction_two).tolist(),
                            combined_to_retained_total=((correction+correction_two)/(one+two)).tolist(),
                            gas_poisson_mpc3=Cgas.tolist(),
                            exact_poisson_Pge_mpc3=exact_poisson.tolist()))
    return dict(z=z, k_mpc=k.tolist(), x_global=float(model.x_HeIII[iz]),
                x_poisson=float(1-neutral), q=float(q),
                bubble_central_fraction=float(bgrid[0]),
                bubble_1h_mpc3=one.tolist(), bubble_2h_mpc3=two.tolist(), variants=results)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fine', action='store_true')
    args = parser.parse_args()
    from QLFmodel.qlf_functions import QLF_model
    source = 'QLFmodel/data_files/Nb_tq_4_Me_12.0_C_2_alpha_2.3.csv'
    model = QLF_model(source, bubble_profile='tanh', profile_alpha=2.3)
    result = dict(scope=__doc__, source=source, toy_max_abs_error=check_poisson_identity(),
                  snapshots=[])
    for z in ([3.5] if args.fine else [3., 3.5, 4.]):
        row = snapshot(model, z, radial_samples=1025 if args.fine else 513,
                       profile_nodes=256 if args.fine else 128)
        result['snapshots'].append(row)
        print('z', row['z'], 'x', row['x_global'], 'xPoisson', row['x_poisson'], flush=True)
        for variant in row['variants']:
            indices = [0, 12, 24]
            print(' Rd', variant['Rd_mpc'], 'J', variant['J'], 'mean shift', variant['mean_relative_shift'],
                  'correction/total', np.array(variant['product_to_retained_total'])[indices], flush=True)
    target = ROOT/'output'/('ionization_density_product_check_fine.json' if args.fine
                            else 'ionization_density_product_check.json')
    target.write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()
