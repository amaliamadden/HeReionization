# Forecasts

The forecasts estimate how clearly future surveys could see the helium signal. The paper's baseline combines the bubble model with galaxies, ordinary gas, CMB and kSZ power, and instrument noise, without foreground residuals.

## Figures and saved inputs

The [output index](../output/forecasts/README.md) lists the saved results by calculation:

- [simple_noise_forecast/reference/](../output/forecasts/simple_noise_forecast/reference/) contains the earlier power spectra, full signal-to-noise scans, supporting data and figures.
- [compact_snr_figures/reference/](../output/forecasts/compact_snr_figures/reference/) contains the earlier compact signal-to-noise plots.
- [test_notebooks/figures/](../test_notebooks/figures/) contains notebook plots, with earlier versions in `reference/`.

The `reference/` folders preserve the forecasts recalculated after the recombination correction. They are separate from the current outputs written by the commands below.

The current paper adopts an episodic lifetime of **10^5 yr**, retains 10^4 yr
in the lifetime scan, and compares the main curves with 10^6 yr. With the
compatible local inputs described below, regenerate the benchmark and figures:

```sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg \
    python -m forecasts.paper.lifetime_benchmark
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg \
    python -m forecasts.paper.benchmark_bubble_figures
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg \
    python -m forecasts.paper.foreground_free_figures
```

The benchmark calculation writes new history tables, spectra, and all four
survey forecasts to `output/forecasts/fiducial_tq5/`. It reuses the seven
validated 10^5-yr lifetime models and computes the other 35 history models,
checking that their ionization histories and kSZ coefficients are unchanged.
The original scans and their 10^4-yr cache identities remain as provenance
and regression references. They are not the current paper benchmark.

The bubble-figure driver regenerates Figures 2(b), 4, and 5 from selected
notebook cells and records partial execution explicitly. The final command
writes bandpower data to `output/forecasts/foreground_free_paper/` and copies
Figures 7, 8, and 9 into `paper/figures/`. Noise weights and ordinary-gas
templates are unchanged. Figure 9 uses the new 10^5-yr history scan.

Compile from `paper/` using a job name without spaces, so REVTeX's generated
notes bibliography can be read by BibTeX:

```sh
latexmk -pdf -jobname=compiled_paper -outdir=tmp/fiducial_tq5_build \
    -interaction=nonstopmode -halt-on-error 'draft new.tex'
cp tmp/fiducial_tq5_build/compiled_paper.pdf compiled_paper.pdf
```

To redraw only Figure 7 from the existing bandpower files, without
recalculating them, run:

```sh
MPLBACKEND=Agg python -m forecasts.figures.fig7_layout_preview --paper
```

This updates `paper/figures/pge_instrument_grid.pdf`, including the approved
legend placement, axis padding, colors, and line widths.

The earlier shared plots, spectra and scan results are included in the GitHub checkout. The new 10^5-yr history tables, reusable caches, and other local generated outputs are not included. Historical notebook diagnostics are saved as `reference.json` in the matching signal-to-noise folder, plus `snr_grid_reference.json`; some of their bubble tables have since been retired.

The paper forecast scripts use saved spectra, scan results and the scan source archive in the standard `output/forecasts/` folders. Those inputs must match the bubble tables and pass their checks. The shared results do not provide all of those inputs in the required locations, so the commands below cannot regenerate the figures directly from a checkout.

The paper notebook reads local `results.json` files and `snr_grid_current.json` after checking their physics and bubble tables. The saved reference diagnostics do not replace those current inputs. Recalculating the grid with `snr/snr_grid.py` stops at one model that needs a larger volume grid than the automatic limit currently allows.

With a compatible set of inputs, run these commands from the project folder:

```sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg \
    python -m forecasts.paper.simple_noise_forecast
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg \
    python -m forecasts.paper.so_compact_forecast
MPLBACKEND=Agg python -m forecasts.figures.compact_snr_figures
```

The first writes forecast and bandpower plots to `output/forecasts/simple_noise_forecast/`. The second adds SO to the saved amplitude scans, using the same foreground radio-source cuts as ASO as an illustrative assumption. The third writes two signal-to-noise plots to `output/forecasts/compact_snr_figures/`. Add `--paper` to copy the relevant figures to `paper/figures/`, which belongs to a separate paper repository.

## Code in this folder

| Folder | Purpose |
| --- | --- |
| `paper/` | Makes the paper forecast, bandpowers and model scans from saved spectra. |
| `snr/` | Calculates signal-to-noise grids and compares ionization histories and surveys. |
| `analysis/` | Studies how ordinary gas and the one-halo and two-halo signals affect forecasts. |
| `survey/` | Calculates survey noise, foregrounds and the effects of redshift uncertainty and galaxy motions. |
| `common/` | Shares file handling and bandpower calculations. |
| `figures/` | Makes and styles the plots. |

The historical scripts for the recombination comparison are kept in [analysis/recombination/](analysis/recombination/). Their README describes the original temporary workspace; use the current entry points below for new calculations.

The current paper entry points are `paper/lifetime_benchmark.py` for the benchmark calculations and `paper/foreground_free_figures.py` for Figures 7--9. The notebook's earlier signal-to-noise grid uses `snr/snr_grid.py`; the other files support these calculations or explore particular survey and model choices.

The physics and units are in `core/`; the quasar and bubble models are in `QLFmodel/`.

## FLAMINGO galaxy--matter supplement

With the original local handoff in `output/forecasts/flamingo_handoff/`, run:

```sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg \
    python -m forecasts.paper.export_flamingo_pgm
python output/forecasts/flamingo_pgm/example.py
```

This creates `output/forecasts/flamingo_pgm.zip` with MegaMapper and VRO
galaxy--matter spectra on the exact original 30 by 56 grid. Each table
contains total, one-halo and two-halo power in comoving Mpc³. The NFW model
uses the existing density-matched galaxy HODs and includes the unresolved
low-mass contribution to the matter two-halo kernel. The bundle documents
the normalization and limitations, and includes a NumPy loader. These are
analytic predictions for comparison with FLAMINGO. The exporter verifies
the original source hashes and leaves the original handoff unchanged.
