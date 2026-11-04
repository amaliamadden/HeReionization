"""Figure 3: ionization histories for two fixed-parameter families.

Use the paper's history solver and interpolation to vary alpha at C=2 and
C at alpha=2.3. Shade the envelope of each sampled range and draw the shared
fiducial history through completion, omitting its saturated plateau.
"""
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

ALPHA_RANGE = (1.1, 2.3)
CLUMPING_RANGE = (1., 5.)
COMPLETION_RANGE = (2.5, 3.)
HEADLINE = (2.3, 2.)


def plot_ionization_history(z_vals, colors, output_folder):
    import matplotlib.pyplot as plt
    from forecasts.figures.plotstyle import paper_subplots, save_paper_figure, DEFAULT_GRID
    from QLFmodel.qlf_functions import get_x_HeIII_history

    z = np.linspace(max(z_vals), min(z_vals), 801)
    alphas = np.array([1.1, 1.4, 1.7, 2.0, 2.3])
    clumping = np.arange(1., 6.)
    alpha_curves = np.clip([get_x_HeIII_history(a)((HEADLINE[1], z)) for a in alphas], 0, 1)
    c_curves = np.clip([get_x_HeIII_history(HEADLINE[0])((c, z)) for c in clumping], 0, 1)
    result = dict(z=z, alphas=alphas, clumping=clumping,
                  alpha_curves=alpha_curves, c_curves=c_curves,
                  fixed_C=HEADLINE[1], fixed_alpha=HEADLINE[0])
    fig, axes = paper_subplots('xe_hist.pdf', 1, 2, figsize=(12, 4.8), sharex=True, sharey=True)
    fiducial = alpha_curves[-1]
    # Draw the history through completion, without its saturated plateau.
    completion_z = brentq(
        lambda redshift: float(get_x_HeIII_history(HEADLINE[0])((HEADLINE[1], redshift))) - 1,
        z[-1], z[0])
    unfinished = z > completion_z
    line_z = np.append(z[unfinished], completion_z)
    line_fraction = np.append(fiducial[unfinished], 1.)
    for ax, values, curves, symbol, title in zip(
            axes, (alphas, clumping), (alpha_curves, c_curves),
            (r'\alpha', r'\bar C'),
            (r'(a) Varying $\alpha$; $\bar C=2$', r'(b) Varying $\bar C$; $\alpha=2.3$')):
        ax.axvspan(*COMPLETION_RANGE, color='0.9', linewidth=0, zorder=0)
        ax.fill_between(z, curves.min(axis=0), curves.max(axis=0),
                        where=curves.min(axis=0) < 1, interpolate=True,
                        color=colors[0], alpha=.25, linewidth=0,
                        label=rf'${values[0]:g}\leq {symbol}\leq {values[-1]:g}$')
        ax.plot(line_z, line_fraction, color=colors[0], linewidth=2.2, label='Fiducial')
        ax.set(xlim=(2, 6), ylim=(0, 1.02), xticks=[2, 3, 4, 5, 6], xlabel=r'$z$', title=title)
        ax.grid(**DEFAULT_GRID)
        ax.legend(loc='upper right', frameon=False)
    axes[0].set_ylabel(r'$\bar{x}_{\rm He}$')
    fig.tight_layout(w_pad=2.2)
    save_paper_figure(fig, Path(output_folder)/'xe_hist.pdf', layout=False)
    plt.show()
    return result
