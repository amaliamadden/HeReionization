"""Joint bubble 1h, bubble 2h, and full-background amplitude forecasts.

Run: python3.11 -m analysis.bubble_background_forecast
Uses the verified optimistic-benchmark templates and covariance unchanged.
"""
import json

import numpy as np

from analysis.fisher_gas_forecast import amplitude_forecast, quadrature_weights
from analysis.halo_component_manuscript import verified_report as verified_components
from analysis.halo_component_snr import split_forecast
from analysis.snr_grid import ROOT, digest

REPORT = ROOT / 'output/shared_background/bubble_components.json'
CASES = ('vro_so', 'vro_aso_baseline', 'vro_aso', 'mm_hd', 'mm_aso')


def verified_report():
    report = json.loads(REPORT.read_text())
    assert report['complete']
    assert digest(ROOT / report['generator']) == report['generator_sha256']
    for name, expected in report['inputs'].items():
        assert digest(ROOT / name) == expected, name
    return report


def main():
    old = verified_components()
    baseline_path = ROOT / 'output/aso_foregrounds/results.json'
    baseline = json.loads(baseline_path.read_text())
    inputs = {str(baseline_path.relative_to(ROOT)): digest(baseline_path),
              'output/halo_component_snr/results.json':
                  digest(ROOT / 'output/halo_component_snr/results.json')}
    for name in ('fisher_gas_forecast.py', 'halo_component_snr.py'):
        inputs['analysis/' + name] = digest(ROOT / 'analysis' / name)
    results = {}
    for case in CASES:
        path = ROOT / 'output/aso_foregrounds' / f'{case}_spectra.npz'
        assert digest(path) == baseline['files'][path.name]
        inputs[str(path.relative_to(ROOT))] = digest(path)
        with np.load(path) as f:
            data = dict(f)
        parent = 'vro_aso' if case.startswith('vro') else 'mm_aso'
        path = ROOT / 'output/halo_component_snr' / f'{parent}_components.npz'
        inputs[str(path.relative_to(ROOT))] = digest(path)
        with np.load(path) as f:
            components = dict(f)
        for coordinate in ('z', 'k_mpc'):
            np.testing.assert_array_equal(data[coordinate], components[coordinate])
        one, two = components['helium_one'], components['helium_two']
        background = data['gas_one'] + data['gas_two']
        np.testing.assert_allclose(one + two, data['helium'], rtol=1e-12)
        precision = quadrature_weights(data['z'])[:, None] * data['weight']
        free = split_forecast(one, two, background[..., None], precision)
        fixed = split_forecast(one, two, np.empty((*one.shape, 0)), precision)

        # Independently construct and invert the full three-parameter Fisher.
        templates = np.stack((one, two, background), axis=-1)
        design = templates.reshape(-1, 3) * np.sqrt(precision.ravel())[:, None]
        fisher = design.T @ design
        scale = np.sqrt(np.diag(fisher))
        correlation = fisher / scale[:, None] / scale[None, :]
        assert np.linalg.eigvalsh(correlation).min() > 1e-12
        covariance = np.linalg.inv(correlation) / scale[:, None] / scale[None, :]
        joint_snr = 1 / np.sqrt(np.diag(covariance))
        background_snr = amplitude_forecast(
            background, np.stack((one, two), axis=-1), precision)['snr']
        np.testing.assert_allclose(joint_snr,
            [free['joint_snr']['one'], free['joint_snr']['two'], background_snr],
            rtol=1e-10)
        schur = fisher[:2, :2] - np.outer(fisher[:2, 2], fisher[2, :2]) / fisher[2, 2]
        np.testing.assert_allclose(schur, free['effective_fisher'], rtol=1e-10)
        for mode in ('conditional_snr', 'joint_snr'):
            for component in ('one', 'two'):
                np.testing.assert_allclose(fixed[mode][component],
                    old['cases'][case]['helium']['fixed'][mode][component], rtol=1e-12)
        np.testing.assert_allclose(free['tied_amplitude_snr'],
            baseline['cases'][case]['forecasts']['shared_total']['snr'], rtol=1e-12)
        assert all(free['joint_snr'][c] <= fixed['joint_snr'][c] * (1 + 1e-12)
                   for c in ('one', 'two'))
        results[case] = dict(
            fixed_background=dict(joint_snr=fixed['joint_snr'], parameter_count=2),
            free_background=dict(joint_snr=dict(one=float(joint_snr[0]),
                                                two=float(joint_snr[1]),
                                                background=float(joint_snr[2])),
                                 parameter_count=3,
                                 fisher=fisher.tolist(), covariance=covariance.tolist(),
                                 tied_helium_snr=free['tied_amplitude_snr']))
        print(case, results[case]['free_background']['joint_snr'])
    report = dict(complete=True,
        definition='A_He,1h*R_1h + A_He,2h*R_2h + A_bg*(G_1h+G_2h)',
        parameter_order=['A_He,1h', 'A_He,2h', 'A_bg'],
        assumptions='All amplitudes fiducially one and common across k and z; no amplitude priors or positivity bounds; fixed templates, history, K(z), and covariance.',
        model=old['model'], cases=results, inputs=inputs,
        generator=str(__file__).removeprefix(str(ROOT) + '/'), generator_sha256=digest(__file__),
        checks=dict(survey_fits=5, full_fisher_vs_projection_rtol=1e-10,
                    schur_complement_rtol=1e-10, fixed_background_preserved_rtol=1e-12,
                    tied_helium_matches_table_vi_rtol=1e-12))
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
