"""Illustrative gas-amplitude priors using the existing additive-correction spectra.

Independent fractional amplitude priors in fixed physical redshift bins; the
ordinary-gas shape in each bin is exact. This is not a calibrated gas-error model.
"""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'output/combined_corrections_snr/spectra.npz'


def main():
    p = np.load(SOURCE)
    if 'gas_model' not in p or str(p['gas_model']) != 'Sorini halo gas':
        raise ValueError('Regenerate the additive-correction spectra with the Sorini gas model first')
    z = p['z']
    zw = np.r_[(z[0]-z[1])/2, (z[:-2]-z[2:])/2, (z[-2]-z[-1])/2]
    result = dict(scope=__doc__, source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                  gas_model='Sorini halo gas', method='F_marg=F_ss-sum_j F_sA,j^2/(F_AA,j+1/sigma_A^2). '
                  'Original z quadrature weights; amplitudes multiply gas only; priors centered at true gas.',
                  caveats=['Additive helium correction remains incomplete.',
                           'Gas shape is known exactly; amplitudes independently constant in each specified bin.',
                           'Original noise weights; photo-z errors omitted.'], cases={})
    for case in ['mm_hd', 'vro_so']:
        s = p[case+'_baseline']+p[case+'_product']+p[case+'_mixed_fixed_mean']
        g = p[case+'_gas']
        w = zw[:, None]*p[case+'_weight']
        ss = float(np.sum(w*s*s))
        rows = []
        for width in [.5, 1.]:
            edges = np.arange(2., 5.+width/2, width)
            bins = []
            for lo, hi in zip(edges[:-1], edges[1:]):
                use = (z >= lo) & (z < hi)
                gg = float(np.sum(w[use]*g[use]**2))
                sg = float(np.sum(w[use]*s[use]*g[use]))
                bins.append(dict(z_low=float(lo), z_high=float(hi), F_AA=gg, F_sA=sg,
                                 fitted_fractional_gas_shift=sg/gg))
            estimates = []
            for prior in [0., .001, .003, .01, .03, .1, None]:
                penalty = 0. if prior is None else (None if prior == 0 else 1/prior**2)
                snr2 = ss if prior == 0 else ss-sum(b['F_sA']**2/(b['F_AA']+penalty) for b in bins)
                estimates.append(dict(fractional_prior_sigma=prior, snr=float(np.sqrt(snr2))))
            assert all(a['snr'] >= b['snr']-1e-12 for a,b in zip(estimates[:-1], estimates[1:]))
            rows.append(dict(delta_z=width, bins=bins, estimates=estimates))
        result['cases'][case] = rows
    target = ROOT / 'output/combined_corrections_snr/gas_prior_sensitivity.json'
    target.write_text(json.dumps(result, indent=2)+'\n')
    print(target)


if __name__ == '__main__':
    main()
