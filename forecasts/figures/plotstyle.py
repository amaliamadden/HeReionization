"""Common styling with uniform text size at each figure's manuscript width."""
import os
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
from matplotlib.axis import Axis
from matplotlib.text import Text

FIGSIZE = (7, 5)
LABEL_FONTSIZE = 15
TICK_FONTSIZE = 15
LEGEND_FONTSIZE = 15
LEGEND_TITLE_FONTSIZE = 15
TITLE_FONTSIZE = 15
SAVE_KWARGS = dict(format='pdf', bbox_inches=None)

DEFAULT_GRID = dict(linewidth=0.7, color='gray', alpha=0.3)
DEFAULT_FIGSIZE = FIGSIZE


def copy_to_paper(figure_dir, filenames, paper_dir=None):
    """Copy selected figures, optionally renaming them for the manuscript."""
    figure_dir = Path(figure_dir)
    paper_dir = Path(paper_dir or Path(__file__).resolve().parents[2] / 'paper/figures')
    if not paper_dir.is_dir():
        raise FileNotFoundError(f'Paper figure directory does not exist: {paper_dir}')
    for source in filenames:
        if not (figure_dir / source).is_file():
            raise FileNotFoundError(figure_dir / source)
    for source, destination in filenames.items():
        shutil.copy2(figure_dir / source, paper_dir / destination)

# Widths match paper/draft new.tex. TeX uses 72.27 points per inch, whereas
# Matplotlib and PDF font sizes use 72 points per inch. Keeping the entire
# canvas at export makes the manuscript's includegraphics scaling predictable.
PAPER_TEXTWIDTH_IN = 510 / 72.27
PAPER_FONTSIZE = 9
PAPER_FRAME_IN = 5.2 / 72.27  # Two 2pt pads and two 0.6pt border rules.
PAPER_WIDTH_FRACTIONS = {
    'phibol.pdf': 0.48,
    'weighted_phibol.pdf': 0.48,
    'front_thickness_vs_redshift.pdf': 0.48,
    'window_functions_vs_alpha.pdf': 0.48,
    'xe_hist.pdf': 1.0,
    'NbV.pdf': 0.6,
    'pbR.pdf': 0.64,
    'SNR.pdf': 1.0,
    'pge_sorini_gas.pdf': 0.64,
    'pge_separation_simple.pdf': 1.0,
}


def paper_width_inches(filename):
    """Return the final image width, excluding any manuscript revision frame.

    Supplementary standalone outputs use the ordinary half-width panel size.
    Update this mapping when changing figure widths in the manuscript.
    """
    name = Path(filename).name if filename is not None else ''
    framed = name == 'pge_separation_simple.pdf'
    if name.startswith('pge_') and name.endswith('_combined.pdf'):
        fraction, framed = 0.44, True
    elif name.startswith('pge_reion'):
        fraction = 0.44
    elif name.startswith('pge_z_'):
        fraction = 0.45
    else:
        fraction = PAPER_WIDTH_FRACTIONS.get(name, 0.48)
    return fraction * PAPER_TEXTWIDTH_IN - (PAPER_FRAME_IN if framed else 0)


def paper_fontsize(filename, width_inches):
    """Source size needed for 9 PDF points after manuscript scaling."""
    return PAPER_FONTSIZE * width_inches / paper_width_inches(filename)


def apply_style(fontsize=15):
    """Set every text category; call again after plt.rcdefaults()."""
    plt.rcParams.update({
        'figure.figsize': FIGSIZE,
        'font.size': fontsize,
        'axes.labelsize': fontsize,
        'axes.titlesize': fontsize,
        'xtick.labelsize': fontsize,
        'ytick.labelsize': fontsize,
        'legend.fontsize': fontsize,
        'legend.title_fontsize': fontsize,
        'figure.titlesize': fontsize,
        'figure.labelsize': fontsize,
    })


apply_style()


def paper_subplots(filename, *args, figsize=FIGSIZE, **kwargs):
    """Create axes with text sized for this output's manuscript placement."""
    apply_style(paper_fontsize(filename, figsize[0]))
    return plt.subplots(*args, figsize=figsize, **kwargs)


def setup_plot(xlabel, ylabel, xscale='log', yscale='log',
               xlim=None, ylim=None, figsize=DEFAULT_FIGSIZE,
               grid=True, grid_minor_x=False, grid_minor_y=False,
               label_fontsize=None, tick_fontsize=None, filename=None):
    """Set up a new figure with the common paper-figure styling."""
    fig, ax = paper_subplots(filename, figsize=figsize)
    ax.set_xlabel(xlabel, fontsize=label_fontsize)
    ax.set_ylabel(ylabel, fontsize=label_fontsize)
    ax.set_xscale(xscale)
    ax.set_yscale(yscale)
    if xlim:
        ax.set_xlim(xlim)
    if ylim:
        ax.set_ylim(ylim)
    if tick_fontsize is not None:
        ax.tick_params(axis='both', which='both', labelsize=tick_fontsize)
    if grid:
        ax.grid(which='major', **DEFAULT_GRID)
        if grid_minor_x:
            ax.grid(which='minor', axis='x', **DEFAULT_GRID)
        if grid_minor_y:
            ax.grid(which='minor', axis='y', **DEFAULT_GRID)
    return fig, ax


def save_paper_figure(fig, path, layout=True, rect=None):
    """Normalize all text and save a fixed canvas at the manuscript size ratio.

    Normalization includes secondary axes, scientific-notation offsets, figure
    legends and annotations. Mathematical subscripts retain their natural size.
    """
    fontsize = paper_fontsize(path, fig.get_figwidth())
    for axis in fig.findobj(match=Axis):
        axis.set_tick_params(which='both', labelsize=fontsize)
    # Tick labels can be created lazily; materialize them before normalization.
    fig.canvas.draw()
    for artist in fig.findobj(match=Text):
        artist.set_fontsize(fontsize)
    if layout:
        fig.tight_layout(rect=rect)
    with plt.rc_context({'savefig.bbox': None}):
        fig.savefig(path, **SAVE_KWARGS)


def finalize_plot(output_folder, filename, legend_loc='best', legend_kwargs=None,
                  legend_fontsize=None):
    """Add a legend, save the uniformly sized figure, and show it."""
    if legend_kwargs is None:
        legend_kwargs = {}
    ax = plt.gca()
    handles, labels = ax.get_legend_handles_labels()
    if handles and ax.get_legend() is None:
        ax.legend(loc=legend_loc, fontsize=legend_fontsize, **legend_kwargs)
    save_paper_figure(plt.gcf(), os.path.join(output_folder, filename))
    plt.show()
