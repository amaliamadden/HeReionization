"""Simple least-squares signal-retention examples across host mass and survey.

Run from the repository root: python analysis/pge_separation_demo.py
Plot the original reionization and the difference between independently fitted
gas-plus-reionization and gas-only residuals, for two host masses and two surveys. No parameter covariance or detection forecast is computed.
"""
from __future__ import annotations

import argparse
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
    experiment_cases, forecast_cube, forecast_signature,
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



MASS_EXAMPLES = {
    '12.0': (1e12, r'10^{12}', MODEL_FILE),
    '12.5': (5e12, r'5\times10^{12}', ROOT/'QLFmodel/data_files/Nb_tq_4_Me_12.5_C_2_alpha_2.3.csv'),
}
SURVEYS = {'mm_hd': 'MegaMapper / CMB-HD', 'vro_so': 'VRO / CMB-SO'}


def load_examples(labels):
    """Use validated original spectra, and compute the two higher-mass examples."""
    from QLFmodel.qlf_functions import QLF_model
    from core.my_units import MSolar

    examples = {}
    k_edges = np.geomspace(.15, 1.2, 25)
    z_edges = np.round(np.arange(3.1, 4.11, .1), 10)
    experiments = experiment_cases()
    manifest = json.loads((ROOT/'QLFmodel/data_files/generation_manifest.json').read_text())
    files = {entry['path']: entry for entry in manifest['files']}
    for label in labels:
        mass, _, model_file = MASS_EXAMPLES[label]
        examples[label] = {}
        model = None
        if label == '12.0':
            cubes, provenance = get_cubes(np.round(np.arange(2.5, 4.31, .1), 10), k_edges, 3)
            for case in SURVEYS:
                examples[label][case] = (coadd_cube(cubes[case], 3.1, 4.1), provenance[case])
            continue
        entry = files[str(model_file.relative_to(ROOT))]
        file_hash = hashlib.sha256(model_file.read_bytes()).hexdigest()
        assert entry['sed_alpha'] == MODEL_OPTIONS['profile_alpha'] and entry['sha256'] == file_hash
        for case in SURVEYS:
            survey, cmb = experiments[case]
            base_signature = forecast_signature(case, survey, cmb, z_edges, k_edges, 3)
            signature = hashlib.sha256((base_signature + str(model_file.relative_to(ROOT))
                                        + file_hash).encode()).hexdigest()
            cache = ROOT/f'output/pge_separation_cache/demo_{label}_{case}_{signature[:24]}.npz'
            if cache.exists():
                with np.load(cache) as saved:
                    cube = dict(saved)
                print(label, case, 'cache hit', flush=True)
            else:
                if model is None:
                    print('Loading mass', mass, flush=True)
                    model = QLF_model(str(model_file), **MODEL_OPTIONS)
                    np.testing.assert_allclose(model.Me/MSolar, mass, rtol=1e-10)
                print(label, case, 'computing spectra', flush=True)
                cube = forecast_cube(model, survey, cmb, z_edges, k_edges, 3)
                np.savez_compressed(cache, **cube)
                print(label, case, 'saved', flush=True)
            provenance = dict(path=str(cache.relative_to(ROOT)), signature=signature,
                              model_file=str(model_file.relative_to(ROOT)),
                              model_file_sha256=file_hash)
            examples[label][case] = (coadd_cube(cube, 3.1, 4.1), provenance)
    return examples


def analyze_example(band):
    gas, reion, matter, error = [band[name] for name in ('gas', 'reion', 'matter', 'error')]
    backgrounds = {
        'matter_plus_constant': np.column_stack((matter, np.ones_like(matter))),
        'fixed_gas_shape': gas[:, None],
    }
    fits = {}
    for name, design in backgrounds.items():
        gas_amplitudes, gas_residual = fit_background(gas, design, error)
        total_amplitudes, total_residual = fit_background(gas + reion, design, error)
        _, signal_residual = fit_background(reion, design, error)
        surviving = total_residual - gas_residual
        np.testing.assert_allclose(surviving, signal_residual, rtol=1e-9, atol=1e-9)
        fits[name] = dict(gas_amplitudes=gas_amplitudes.tolist(),
                         total_amplitudes=total_amplitudes.tolist(),
                         gas_residual=gas_residual.tolist(),
                         total_residual=total_residual.tolist(),
                         surviving_reionization=surviving.tolist())
    np.testing.assert_allclose(fits['fixed_gas_shape']['gas_residual'], 0, atol=1e-9)
    joint_amplitudes, joint_residual = fit_background(
        gas + reion, np.column_stack((gas, reion)), error)
    np.testing.assert_allclose(joint_amplitudes, [1, 1], rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(joint_residual, 0, atol=1e-9)
    return dict(k_mpc=band['k'].tolist(), gas=gas.tolist(), reion=reion.tolist(),
                error_used_for_weights=error.tolist(), fits=fits,
                joint_physical_template_amplitudes=joint_amplitudes.tolist())


def complete_example(band, provenance, survey):
    """Replace the halo-only baseline using each example's own noise weights."""
    from analysis.gas_completion import coadded_spectra
    from core.my_units import Mpc

    with np.load(ROOT/provenance['path'], allow_pickle=False) as saved:
        cube = dict(saved)
    select = (cube['z'] > 3.1) & (cube['z'] < 4.1)
    completed = coadded_spectra(cube['k']/Mpc, cube['z'][select],
                               cube['error'][select]*Mpc**3, survey)
    np.testing.assert_allclose(completed['error']/Mpc**3, band['error'], rtol=1e-12)
    variants = completed['bands']/Mpc**3
    results = [analyze_example(dict(band, gas=gas)) for gas in variants]
    original = analyze_example(band)
    # For a fixed linear design, the residual difference projects only the
    # added signal. A change in the baseline must leave A P_lin+B unchanged.
    for result in results:
        np.testing.assert_allclose(
            result['fits']['matter_plus_constant']['surviving_reionization'],
            original['fits']['matter_plus_constant']['surviving_reionization'],
            rtol=1e-9, atol=1e-9)
    result = results[completed['fiducial_index']]
    result['gas_completion'] = dict(
        radii_mpc=completed['radii_mpc'].tolist(),
        fiducial_radius_mpc=float(completed['radii_mpc'][completed['fiducial_index']]),
        gas_variants=variants.tolist(),
        surviving_fixed_gas_variants=[
            r['fits']['fixed_gas_shape']['surviving_reionization'] for r in results],
        original_halo_gas=original)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compute-only', action='store_true')
    parser.add_argument('--mass-label', choices=list(MASS_EXAMPLES))
    args = parser.parse_args()
    if args.mass_label and not args.compute_only:
        parser.error('--mass-label is only for precomputing an individual example')
    examples = load_examples([args.mass_label] if args.mass_label else list(MASS_EXAMPLES))
    if args.compute_only:
        return

    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter, ScalarFormatter
    from analysis.plotstyle import DEFAULT_GRID, paper_subplots, save_paper_figure
    # Same 2x2 size as the SNR figure, so text matches at full line width.
    fig, axes = paper_subplots('pge_separation_simple.pdf', 2, 2,
                              figsize=(12, 9), sharex=True, sharey=True)
    results = {}
    experiments = experiment_cases()
    for col, (label, cases) in enumerate(examples.items()):
        mass, _, model_file = MASS_EXAMPLES[label]
        results[label] = dict(mass_msun=mass, model_file=str(model_file.relative_to(ROOT)), cases={})
        for row, case in enumerate(SURVEYS):
            band, provenance = cases[case]
            result = complete_example(band, provenance, experiments[case][0])
            result['provenance'] = provenance
            results[label]['cases'][case] = result
            ax = axes[row, col]
            k = band['k']
            ax.axhline(0, color='.6', lw=.8, zorder=0)
            ax.plot(k, band['reion'], color='#303030', ls='--', lw=2.1, zorder=3,
                    label='Original reionization signal')
            ax.plot(k, result['fits']['matter_plus_constant']['surviving_reionization'],
                    color='#c05a35', lw=2.2, label=r'Remaining: $A P_{\rm lin}+B$ fit')
            ax.plot(k, result['fits']['fixed_gas_shape']['surviving_reionization'],
                    color='#275ca4', lw=2.2, label='Remaining: extended gas shape fit')
            if col == 0:
                ax.set_ylabel(SURVEYS[case]+'\n'+r'$P_{ge}^{\rm reion}\ [\mathrm{Mpc}^{3}]$')
            if row == 1:
                ax.set_xlabel(r'$k\ [\mathrm{Mpc}^{-1}]$')
            ax.set_xscale('log')
            ax.set_xlim(.15, 1.2)
            ax.set_xticks([.15, .3, .6, 1.2])
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.grid(which='major', **DEFAULT_GRID)
    output = ROOT/'figures/pge_separation_simple.pdf'
    output.parent.mkdir(parents=True, exist_ok=True)
    preview = ROOT/'figures/diagnostics/pge_separation/pge_separation_simple.png'
    preview.parent.mkdir(parents=True, exist_ok=True)
    save_paper_figure(fig, output)
    fig.savefig(preview, dpi=160, bbox_inches=None)
    plt.close(fig)
    shutil.copy2(output, ROOT/'paper/figures/pge_separation_simple.pdf')
    report = dict(
        generator=str(Path(__file__).relative_to(ROOT)),
        generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        gas_completion_sha256=hashlib.sha256((ROOT/'analysis/gas_completion.py').read_bytes()).hexdigest(),
        model_options=MODEL_OPTIONS, z_range=[3.1, 4.1], k_range_mpc=[.15, 1.2],
        number_of_k_bins=24, examples=results,
        method='Surviving signal = independently fitted total residual minus fitted gas residual',
        limitations='Each gas-shape fit frees amplitude only. Shading spans illustrative smoothing choices, not a confidence interval or joint shape marginalization. No detection significance inferred.',
        pdf_sha256=hashlib.sha256(output.read_bytes()).hexdigest())
    (ROOT/'output/pge_separation_simple.json').write_text(json.dumps(report, indent=2)+'\n')
    print('Saved', output, flush=True)


if __name__ == '__main__':
    main()
