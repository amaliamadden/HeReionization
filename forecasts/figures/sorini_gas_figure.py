"""Plot the original Sorini one-halo, two-halo, and total gas spectra."""
from pathlib import Path
import json
import numpy as np
from core.gasprofile import cached_gas_spectra, SORINI_GAS_MODEL
from forecasts.figures.plotstyle import paper_subplots, save_paper_figure

ROOT = Path(__file__).resolve().parents[2]


def make_sorini_gas_figure(output_path, data_folder=ROOT/'output/forecasts/sorini_gas_figure', *, preview_path=None):
    from core.my_units import Mpc
    from core.surveyclass import VRO

    output_path, data_folder = Path(output_path), Path(data_folder)
    preview_path = Path(preview_path or ROOT/'output/forecasts/sorini_gas_figure/preview.png')
    for path in (output_path.parent, data_folder, preview_path.parent):
        path.mkdir(parents=True, exist_ok=True)
    k_mpc = np.geomspace(1e-3, 10., 320)
    result = cached_gas_spectra(k_mpc/Mpc, np.array([3.5]), VRO)
    arrays = {name+'_mpc3': result[name][0]/Mpc**3 for name in ('one', 'two', 'total')}
    np.testing.assert_allclose(arrays['total_mpc3'], arrays['one_mpc3']+arrays['two_mpc3'], rtol=1e-13)
    assert all(np.all(np.isfinite(v)) and np.all(v > 0) for v in arrays.values())
    np.savez_compressed(data_folder/'vro_curves.npz', k_mpc=k_mpc, z=result['z'], **arrays)
    fig, ax = paper_subplots(output_path.name, figsize=(7, 5.8))
    for name, label, color, style in [('total', 'Total gas', '#4c4ec6', '-'),
                                     ('one', '1-halo', '#d05b25', '--'),
                                     ('two', '2-halo', '#008b8b', '-.')]:
        ax.plot(k_mpc, arrays[name+'_mpc3'], color=color, ls=style, lw=2.2, label=label)
    ax.set(xscale='log', yscale='log', xlim=(k_mpc[0], k_mpc[-1]),
           title=r'VRO, $z=3.5$', xlabel=r'$k$ [Mpc$^{-1}$]',
           ylabel=r'$P_{ge}^{\rm gas}$ [Mpc$^3$]')
    ax.tick_params(which='both', direction='in', top=True, right=True)
    ax.grid(which='major', color='0.85', lw=.6)
    ax.legend(frameon=False, loc='lower left')
    save_paper_figure(fig, output_path)
    fig.savefig(preview_path, dpi=170)
    validation = dict(model=SORINI_GAS_MODEL, redshift=3.5, survey='VRO',
                      components_sum_to_total=True, finite_and_positive=True, checks_passed=True)
    (data_folder/'validation.json').write_text(json.dumps(validation, indent=2)+'\n')
    return fig
