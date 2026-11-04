# Paper forecasts

The physical model lives in `../core/` and `../QLFmodel/`. This folder contains
the forecast and plotting code needed by `../test_notebooks/paper figures.ipynb` and the
current paper's forecast figures.

- The Python files here calculate SNR and bandpower forecasts.
- `figures/`: plotting functions and figure drivers.

Shared calculations live in `core/`, the bubble extraction cache lives in
`QLFmodel/`, and the foreground tables live in `core/cmb/`.

## Current figures

Run the notebook for the model figures. Its original SNR panels also depend on
saved fiducial calculations whose provenance predates this reorganization;
they need fresh compatible inputs before those panels can be rerun. The original
grid calculation is:

```sh
OMP_NUM_THREADS=2 MPLBACKEND=Agg python -m forecasts.snr_grid --workers 1
```

The paper's published-depth foreground and bandpower forecasts and its two
compact SNR figures are generated in this order:

```sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg \
  python -m forecasts.simple_noise_forecast
MPLBACKEND=Agg python -m forecasts.figures.compact_snr_figures
```

The first command writes `output/forecasts/simple_noise_forecast/`; the second reads its
report and writes `output/forecasts/compact_snr_figures/`. Add `--paper` to either
command to copy the figures used by the manuscript into `paper/figures/` as well.
The ASO bandpower files are renamed to match the manuscript's `_simple` filenames.
The paper is maintained as a separate repository.

## Output folders

- `output/forecasts/simple_noise_forecast/figures/`: the current bandpower and
  scan plots; the report and numerical results are in its parent folder.
- `output/forecasts/compact_snr_figures/`: the two compact SNR figures used in
  the paper, their plotting data and manifest.
- The other folders in `output/forecasts/`: earlier numerical calculations used
  as inputs, cross-checks, or by the original notebook forecast panels. In
  particular, `aso_foregrounds/`, `aso_goal_forecasts/`, `aso_goal_photoz/`,
  `halo_component_snr/`, `allowed_tq6_snr/`, and `no_foreground_figures/`
  contain saved inputs needed to reproduce the current forecast.
- `output/cache/`: reusable notebook, SNR-grid, bubble and gas caches.
- `output/validation/`: the recombination correction validation record.

Historical reports keep the paths recorded when they were generated. The
forecast code resolves those paths to the reorganized folders and checks the
original file hashes.

## Saved inputs and provenance

The foreground frequency conversions use `core/my_units.py` and its canonical
CMB temperature. The published-depth forecast reweights existing spectra in
`output/`; it does not recalculate the bubble model. Those spectra predate a model correction, as
explained in the main README. The forecast records the source mismatch in its
report. The lifetime and history scan reports also record hashes of the scripts
that generated their saved arrays. Their exact historical source files are stored
in `output/forecasts/analysis_source_provenance.tar.gz`, alongside the saved inputs, and
checked when reweighting. They are historical evidence, not the current code.
Keep that archive with the cached scan reports.

Moving the code changes its source paths and hashes. Existing notebook caches,
figure manifests, and saved forecast reports may therefore be marked stale;
regenerate them from the appropriate inputs instead of updating their hashes by
hand. In particular, recomputing physical predictions with the corrected model
requires regenerating the underlying bubble tables and spectra, not merely
rerunning the reweighting command above.

## Files

### Shared helpers

| File | Purpose |
| --- | --- |
| `../core/notebook_cache.py` | Cache keys and read/write operations used by the plotting notebook. |
| `../core/kszfunctions.py` | kSZ calculations and inverse-variance bandpower coaddition. |
| `../core/gasprofile.py` | Sorini gas spectra and their cache. |
| `../core/cmb_foregrounds.py` | Analytic foreground covariance and minimum-variance CMB cleaning. |
| `../core/hotinli_radio.py` | Radio-source foreground model and its flux cuts. |
| `../core/preamble.py` | Shared spherical top-hat window `W(k, R)`. |
| `../QLFmodel/bubble_pdf_cache.py` | Optional cache for expensive bubble-distribution extraction. |

### Forecasts

| File | Purpose |
| --- | --- |
| `allowed_tq6_snr.py` | Forecasts the allowed ionization histories at a quasar lifetime of one million years. |
| `aso_goal_forecasts.py` | Earlier ASO goal-sensitivity weights, scans, and bandpowers. |
| `aso_photoz_forecasts.py` | Adds the adopted VRO photo-z treatment to those earlier forecasts. |
| `band_forecast.py` | Reweights cached bandpowers for a chosen instrument; used by the current forecast. |
| `fisher_gas_forecast.py` | Fisher-matrix calculations for helium and ordinary-gas amplitudes; also has its own forecast driver. |
| `foreground_forecasts.py` | Earlier foreground, photo-z, and RSD reweighting of the Fisher forecasts. |
| `halo_component_scan.py` | Extends component and gas-amplitude forecasts across the lifetime scan. |
| `halo_component_snr.py` | Separates one- and two-halo bubble SNRs for a benchmark model. |
| `halo_history_scan.py` | Calculates the component forecasts across ionization histories. |
| `model_scan_fisher.py` | Gas-marginalized fits for each model in a scan; also supplies shared numerical helpers. |
| `optimistic_scan.py` | Finds the optimistic model within the adopted observational constraints. |
| `photoz_forecast.py` | Photo-z and redshift-space-distortion contribution to the kSZ covariance. |
| `redshift_covariance.py` | Prepares the spectra and evaluates the shared photo-z/RSD covariance. |
| `rounded_fiducial_snr.py` | Calculates a rounded fiducial model tuned to finish at redshift 2.7. |
| `scan_forecast.py` | Reweights saved lifetime and history scans; shared by the recent noise forecasts. |
| `shared_background_forecast.py` | Fits one ordinary-gas amplitude shared across redshift. |
| `simple_noise_forecast.py` | Current published-depth ASO forecast, with the adopted radio foreground and optional foreground-free comparison. |
| `snr_grid.py` | Calculates and caches the original notebook SNR grid. |
| `survey_bias_comparison.py` | Compares survey bias conventions and supplies some forecast helpers. |
| `total_snr.py` | Forecasts helium plus ordinary gas with the paper covariance. |

### Figures

| File | Purpose |
| --- | --- |
| `figures/allowed_tq6_snr_figure.py` | Plots those allowed histories. |
| `figures/aso_goal_figures.py` | Plots saved ASO forecasts; also used to render the current bandpower figures. |
| `figures/bandpower_plotting.py` | Places plotted bandpowers on a reference curve without changing the measured values. |
| `figures/compact_snr_figures.py` | Makes the current compact lifetime and history SNR figures. |
| `figures/fiducial_snr_figure.py` | Plots the notebook SNR grid with the directly calculated fiducial point. |
| `figures/halo_component_figures.py` | Plots the lifetime-scan component and gas forecasts. |
| `figures/history_region.py` | Draws the ionization-history figure. |
| `figures/model_scan_fisher_figures.py` | Plots known-gas and marginalized-gas model scans. |
| `figures/plotstyle.py` | Shared paper-figure sizes, fonts, and saving functions. |
| `figures/scan_curves.py` | Groups scan points by model and interpolates them for SNR plots. |
| `figures/snr_scan_plots.py` | Renders the forecast SNR scans. |
| `figures/sorini_gas_figure.py` | Makes the ordinary-gas appendix figure. |
