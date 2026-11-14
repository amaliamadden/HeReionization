# Recombination rerun scripts

Copied on 2026-11-04 from `/tmp/he-recombination-rerun/`, which macOS clears on reboot.
These scripts produced `output/forecasts/recombination_rerun/`. They used the
`/tmp` working folder (`WORK`), so they run only with it present or with their
paths updated. `old-code/` holds the earlier forecast modules they compared
against. The large caches and intermediate outputs were not copied.

`recompute_scans.py` handles the one bubble table that needs 2**24 volume bins
(`Nb_tq_4_Me_10.0_C_5_alpha_2.0.csv`, listed in `grid_requirements.json`). It
raises `bubble_pdf.GRID_MAX_NV` at runtime for that table only and uses a
separate bubble cache.
