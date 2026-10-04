"""Simple least-squares illustrations using the existing Figure 7 spectra.

Run from the repository root: python analysis/pge_separation_demo.py
The two panels subtract independently fitted backgrounds from gas alone and
gas + reionization. No parameter covariance or detection forecast is computed.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('MPLCONFIGDIR', '/tmp/he_reionization_matplotlib')

from analysis.pge_separation import (
    MODEL_FILE, MODEL_OPTIONS, coadd_cube, get_cubes,
)


def fit_background(data, templates, error):
    """Fit template amplitudes by minimizing sum((data - model)^2 / error^2)."""
    data, templates, error = [np.asarray(x, dtype=float)
                              for x in (data, templates, error)]
    supported = np.isfinite(error)
    if (np.any(np.isnan(error)) or np.any(error <= 0)
            or not np.all(np.isfinite(data[supported]))
            or not np.all(np.isfinite(templates[supported]))):
        raise ValueError('Supported data/templates must be finite; errors positive')
    design = templates[supported] / error[supported, None]
    scale = np.linalg.norm(design, axis=0)
    if np.any(scale == 0):
        raise ValueError('Templates must be independent')
    amplitudes, _, rank, _ = np.linalg.lstsq(
        design / scale, data[supported] / error[supported], rcond=None)
    if rank != templates.shape[1]:
        raise ValueError('Templates must be independent')
    amplitudes /= scale
    return amplitudes, data - templates @ amplitudes


def main():
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter, ScalarFormatter

    cubes, provenance = get_cubes(
        np.round(np.arange(2.5, 4.31, .1), 10), np.geomspace(.15, 1.2, 25), 3)
    band = coadd_cube(cubes['mm_hd'], 3.1, 4.1)
    k, gas, reion, matter, error = [
        band[name] for name in ('k', 'gas', 'reion', 'matter', 'error')]
    backgrounds = {
        'matter_plus_constant': np.column_stack((matter, np.ones_like(matter))),
        'fixed_gas_shape': gas[:, None],
    }
    fits = {}
    for name, design in backgrounds.items():
        gas_amplitudes, gas_residual = fit_background(gas, design, error)
        total_amplitudes, total_residual = fit_background(gas + reion, design, error)
        _, signal_residual = fit_background(reion, design, error)
        # Refitting each spectrum must retain only the part of the added signal
        # that cannot be absorbed by a change in the background amplitudes.
        np.testing.assert_allclose(total_residual - gas_residual,
                                   signal_residual, rtol=1e-10, atol=1e-10)
        fits[name] = dict(gas_amplitudes=gas_amplitudes.tolist(),
                         total_amplitudes=total_amplitudes.tolist(),
                         gas_residual=gas_residual.tolist(),
                         total_residual=total_residual.tolist())
    np.testing.assert_allclose(fits['fixed_gas_shape']['gas_residual'], 0, atol=1e-10)
    # A noise-free injection checks the elementary two-physical-template fit.
    joint_amplitudes, joint_residual = fit_background(
        gas + reion, np.column_stack((gas, reion)), error)
    np.testing.assert_allclose(joint_amplitudes, [1, 1], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(joint_residual, 0, atol=1e-10)

    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False,
                         'axes.spines.right': False, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.25), sharex=True, sharey=True)
    titles = [r'(a) Fit $A P_{mm}^{\mathrm{lin}}+B$',
              r'(b) Fit $a P_{ge,\mathrm{template}}^{\mathrm{gal}}$']
    for ax, (name, fit), title in zip(axes, fits.items(), titles):
        ax.axhline(0, color='.6', lw=.8, zorder=0)
        ax.plot(k, reion, color='#1b8c59', ls=':', lw=2.4, zorder=3,
                label='Reionization before fitting')
        ax.plot(k, fit['gas_residual'], color='#c05a35', ls='--', lw=2,
                label='Gas minus its best fit')
        ax.plot(k, fit['total_residual'], color='#275ca4', lw=2,
                label='Gas + reion. minus its best fit')
        ax.set_title(title, loc='left', fontsize=12, pad=10)
        ax.set_xscale('log')
        ax.set_xlim(.15, 1.2)
        ax.set_xticks([.15, .3, .6, 1.2])
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel(r'$k\ [\mathrm{Mpc}^{-1}]$')
        ax.grid(alpha=.15)
    axes[0].set_ylabel(r'Power / residual $[\mathrm{Mpc}^{3}]$')
    fig.suptitle(r'MegaMapper / CMB-HD | $3.1<z<4.1$', fontsize=13, y=.995)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .94),
               ncol=3, frameon=False, fontsize=10)
    fig.text(.5, .025, r'$t_q=10^4\ \mathrm{yr},\ \bar C=5,\ '
             r'\alpha=1.7,\ M_e=5\times10^{11}M_\odot$'
             '\nModel curves; fits use the forecast inverse-variance weights.',
             ha='center', fontsize=10)
    fig.tight_layout(rect=(0, .095, 1, .88), w_pad=2)
    output = ROOT / 'output/pdf/pge_separation_simple.pdf'
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches='tight')
    fig.savefig(ROOT / 'tmp/pdfs/pge_separation_simple.png', dpi=160, bbox_inches='tight')
    plt.close(fig)
    paper_copy = ROOT / 'paper/figures/pge_separation_simple.pdf'
    shutil.copy2(output, paper_copy)

    report = dict(
        generator=str(Path(__file__).relative_to(ROOT)),
        generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        model_file=str(MODEL_FILE.relative_to(ROOT)), model_options=MODEL_OPTIONS,
        survey='MegaMapper / CMB-HD', z_range=[3.1, 4.1], k_range_mpc=[.15, 1.2],
        number_of_k_bins=len(k), provenance=provenance['mm_hd'],
        method='Independent weighted least-squares background fits; no noise realization',
        k_mpc=k.tolist(), gas=gas.tolist(), reion=reion.tolist(),
        error_used_for_weights=error.tolist(), fits=fits,
        joint_physical_template_amplitudes=joint_amplitudes.tolist(),
        limitations='Fixed gas shape is an optimistic assumption; no detection significance inferred',
        pdf_sha256=hashlib.sha256(output.read_bytes()).hexdigest())
    (ROOT / 'output/pge_separation_simple.json').write_text(json.dumps(report, indent=2) + '\n')
    print('Saved', output)
    print('Background amplitudes:', {name: fit['total_amplitudes'] for name, fit in fits.items()})
    print('Two-template injection recovered:', joint_amplitudes)


if __name__ == '__main__':
    main()
