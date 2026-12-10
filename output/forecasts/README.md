# Forecast results

Results are grouped by the calculation that produces them. Start with the
[forecast guide](../../forecasts/README.md) for commands and required inputs.

## Saved results included in GitHub

| Location | Contents |
| --- | --- |
| [simple_noise_forecast/reference/](simple_noise_forecast/reference/) | Earlier power spectra and full signal-to-noise scans. `figures/` contains plots; `bands.json` and `results.json` contain the calculated values; the other files hold model spectra and survey weights. |
| [compact_snr_figures/reference/](compact_snr_figures/reference/) | Compact lifetime and ionization-history plots, with their plotted data. |
| [snr_grid_reference.json](snr_grid_reference.json) | Earlier notebook signal-to-noise grid diagnostic. |
| [allowed_tq6_snr/reference.json](allowed_tq6_snr/reference.json) | Notebook diagnostic for allowed histories at a million-year quasar lifetime. |
| [fiducial_snr/reference.json](fiducial_snr/reference.json) | Notebook diagnostic for the fiducial model. |
| [rounded_fiducial_snr/reference.json](rounded_fiducial_snr/reference.json) | Notebook diagnostic for the rounded fiducial parameters. |

Notebook plots are in [test_notebooks/figures/](../../test_notebooks/figures/),
with earlier versions in [reference/](../../test_notebooks/figures/reference/).

These reference results were saved after the recombination correction. Their
scientific values and recorded source hashes are preserved. Paths in the reports
are relative to the project root unless explicitly recorded as historical
absolute paths. Some bubble tables referenced by the notebook diagnostics have
since been retired. The diagnostics retain the baseline provenance described in
each report and are not inputs for current forecast calculations.

## Current paper outputs generated locally

The current paper uses a **100,000-year quasar lifetime**. Its calculations write:

- `fiducial_tq5/`: benchmark tables, spectra and survey forecasts.
- `foreground_free_paper/`: current bandpowers and Figures 7–9.
- `simple_noise_forecast/` and `compact_snr_figures/`: outputs from the other
  forecast and plotting commands, alongside their saved `reference/` folders.

These generated outputs and the complete set of reusable inputs are local and
are not included in the GitHub checkout. The saved reference results do not
supply all inputs required to rerun the current paper. See the
[forecast guide](../../forecasts/README.md) for details.
