# Forecast results

This folder contains the saved figures and calculation results for the helium forecast.

- `bandpowers/` contains the paper power-spectrum plots and their data.
- `compact_figures/` contains the compact paper signal-to-noise plots.
- `scan/` contains the full signal-to-noise scans, model spectra and survey weights. Paths in `scan/results.json` are relative to the project folder.
- `notebook_figures/` contains the paper notebook plots.
- `special_tables/` contains bubble tables used by the notebook forecasts. The four `notebook_*.json` files contain their calculated signal-to-noise values.

The notebook reports are diagnostic results, not inputs for the standard forecast commands. Their provenance fields describe the reference reports used for comparison, as noted in each file.

The paper forecast scripts need compatible inputs in their standard `output/forecasts/` folders. See the [forecast guide](../../../forecasts/README.md) for their requirements.
