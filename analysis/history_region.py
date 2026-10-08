"""Figure 3: the continuous completion-allowed (alpha, C) region.

Use the same history solver and interpolation as the rest of the paper.
At each alpha, solve for the C interval with x(3) <= 1 <= x(2.5).
The history is monotonic in C, so its pointwise extrema occur on these
interval boundaries. Include the alpha values where boundaries meet C=1,5.
"""
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

ALPHA_RANGE = (1.1, 2.3)
CLUMPING_RANGE = (1., 5.)
COMPLETION_RANGE = (2.5, 3.)
HEADLINE = (2.3, 2.)


def allowed_region(z, n_alpha=241):
    from QLFmodel.qlf_functions import get_x_HeIII_history

    z = np.asarray(z)
    if z.ndim != 1 or np.any(np.diff(z) >= 0):
        raise ValueError('Expected decreasing redshifts')
    low_a, high_a = ALPHA_RANGE
    low_c, high_c = CLUMPING_RANGE
    late, early = COMPLETION_RANGE
    alpha = list(np.linspace(low_a, high_a, n_alpha))
    # Exact intersections prevent the discrete alpha mesh from trimming corners.
    for c in CLUMPING_RANGE:
        for zend in COMPLETION_RANGE:
            f = lambda a: float(get_x_HeIII_history(a)((c, zend))) - 1
            if f(low_a) * f(high_a) < 0:
                alpha.append(brentq(f, low_a, high_a, xtol=1e-11))
    bounds, curves = [], []
    for a in sorted(set(alpha)):
        history = get_x_HeIII_history(a)
        early_f = lambda c: float(history((c, early))) - 1
        late_f = lambda c: float(history((c, late))) - 1
        if early_f(high_c) > 1e-9 or late_f(low_c) < -1e-9:
            continue
        cmin = (low_c if early_f(low_c) <= 0 else
                high_c if early_f(high_c) >= 0 else
                brentq(early_f, low_c, high_c, xtol=1e-11))
        cmax = (high_c if late_f(high_c) >= 0 else
                low_c if late_f(low_c) <= 0 else
                brentq(late_f, low_c, high_c, xtol=1e-11))
        if cmin > cmax + 1e-9:
            raise ValueError('Inverted allowed C interval')
        bounds.append((a, cmin, cmax))
        boundary = np.clip(history((np.array([cmin, cmax])[:, None], z[None, :])), 0, 1)
        # Check the ordering used to construct the envelope, including interior C.
        interior = np.clip(history(((cmin+cmax)/2, z)), 0, 1)
        assert np.all(boundary[0] >= interior - 1e-10)
        assert np.all(interior >= boundary[1] - 1e-10)
        assert early_f(cmin) <= 1e-8 and late_f(cmax) >= -1e-8
        curves.extend(boundary)
    curves = np.asarray(curves)
    return dict(z=z, bounds=np.asarray(bounds), lower=curves.min(axis=0),
                upper=curves.max(axis=0),
                headline=np.clip(get_x_HeIII_history(HEADLINE[0])((HEADLINE[1], z)), 0, 1))


def plot_ionization_history(z_vals, colors, output_folder):
    import matplotlib.pyplot as plt
    from analysis.plotstyle import paper_subplots, save_paper_figure, DEFAULT_GRID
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
