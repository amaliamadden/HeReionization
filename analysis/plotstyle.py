"""Common paper-figure styling, shared by the notebook and the analysis scripts."""
import os

import matplotlib.pyplot as plt

FIGSIZE = (7, 5)
LABEL_FONTSIZE = 15
TICK_FONTSIZE = 14
LEGEND_FONTSIZE = 15
LEGEND_TITLE_FONTSIZE = 15
TITLE_FONTSIZE = 15
SAVE_KWARGS = dict(format='pdf', bbox_inches='tight', pad_inches=0.02)

DEFAULT_GRID = dict(linewidth=0.7, color='gray', alpha=0.3)
DEFAULT_FIGSIZE = FIGSIZE


def apply_style():
    """Set the common rcParams; call again after plt.rcdefaults()."""
    plt.rcParams.update({
        'figure.figsize': FIGSIZE,
        'axes.labelsize': LABEL_FONTSIZE,
        'axes.titlesize': TITLE_FONTSIZE,
        'xtick.labelsize': TICK_FONTSIZE,
        'ytick.labelsize': TICK_FONTSIZE,
        'legend.fontsize': LEGEND_FONTSIZE,
        'legend.title_fontsize': LEGEND_TITLE_FONTSIZE,
    })


apply_style()


def setup_plot(xlabel, ylabel, xscale='log', yscale='log',
               xlim=None, ylim=None, figsize=DEFAULT_FIGSIZE,
               grid=True, grid_minor_x=False, grid_minor_y=False,
               label_fontsize=LABEL_FONTSIZE, tick_fontsize=TICK_FONTSIZE):
    """Set up a new figure with the common paper-figure styling."""
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlabel(xlabel, fontsize=label_fontsize)
    ax.set_ylabel(ylabel, fontsize=label_fontsize)
    ax.set_xscale(xscale)
    ax.set_yscale(yscale)
    if xlim:
        ax.set_xlim(xlim)
    if ylim:
        ax.set_ylim(ylim)
    ax.tick_params(axis='both', which='both', labelsize=tick_fontsize)
    if grid:
        ax.grid(which='major', **DEFAULT_GRID)
        if grid_minor_x:
            ax.grid(which='minor', axis='x', **DEFAULT_GRID)
        if grid_minor_y:
            ax.grid(which='minor', axis='y', **DEFAULT_GRID)
    return fig, ax


def finalize_plot(output_folder, filename, legend_loc='best', legend_kwargs=None,
                  legend_fontsize=LEGEND_FONTSIZE):
    """Add legend, save figure, and show with the common paper-figure styling."""
    if legend_kwargs is None:
        legend_kwargs = {}
    ax = plt.gca()
    handles, labels = ax.get_legend_handles_labels()
    if handles and ax.get_legend() is None:
        ax.legend(loc=legend_loc, fontsize=legend_fontsize, **legend_kwargs)
    plt.gcf().tight_layout()
    plt.savefig(os.path.join(output_folder, filename), **SAVE_KWARGS)
    plt.show()
