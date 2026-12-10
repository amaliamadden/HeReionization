# Historical recombination comparison

Copied on 2026-11-04 from `/tmp/he-recombination-rerun/`, which macOS clears on reboot.
These scripts recalculated the forecasts after the recombination correction.
The saved results now live beside their respective calculations:

- [simple_noise_forecast/reference/](../../../output/forecasts/simple_noise_forecast/reference/) holds the bandpowers, scans, model spectra and survey weights.
- [compact_snr_figures/reference/](../../../output/forecasts/compact_snr_figures/reference/) holds the compact plots.
- [test_notebooks/figures/reference/](../../../test_notebooks/figures/reference/) holds the earlier notebook plots.
- The [output index](../../../output/forecasts/README.md) lists the notebook diagnostics.

These are historical scripts, not the entry points for new calculations. They
used the `/tmp` working folder (`WORK`), so they run only with it present or
with their paths updated. `old-code/` holds unchanged snapshots of the earlier
forecast modules they compared against. The large caches and intermediate
outputs were not copied. Use the [forecast guide](../../README.md) for the
current commands.

`recompute_scans.py` handles the one bubble table that needs 2**24 volume bins
(`Nb_tq_4_Me_10.0_C_5_alpha_2.0.csv`, listed in `grid_requirements.json`). It
raises `bubble_pdf.GRID_MAX_NV` at runtime for that table only and uses a
separate bubble cache.
