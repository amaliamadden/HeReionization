# Helium reionization and kSZ forecasts

Research code for quasar-driven helium reionization, bubble profiles, galaxy–electron power spectra, and kinetic Sunyaev–Zel'dovich (kSZ) forecasts. The main scientific implementation is in `core/` and `QLFmodel/`; `paper figures.ipynb` defines the paper figures.

This is a research checkout. Installation as a standalone package and complete reproduction from a fresh public checkout are still being prepared.

## Repository guide

| Path | Contents |
| --- | --- |
| `core/` | Cosmology, natural units, CAMB/HMF interfaces, surveys, gas profiles, and kSZ calculations. |
| `QLFmodel/` | Quasar luminosity functions, ionization histories, bubble distributions and profiles. |
| `QLFmodel/data_files/` | Precomputed bubble-distribution tables and their generation manifest. |
| `QLFmodel/qc/` | QLF calculator source, its generation script, and tabulated QLF inputs. |
| `analysis/` | Numerical forecasts, plotting helpers, and figure-generation drivers. Some scripts support historical calculation workflows. |
| `figures/` | Current scientific PDFs, example plots, diagnostic previews and historical figure copies, with generation and relocation records. |
| `tests/` | Scientific regression tests and checks of notebook/data provenance. |
| `output/` | Calculated results, caches, run records, and captured source snapshots. Some of these files are inputs to later calculations. |
| `paper/` | A separately maintained manuscript repository, excluded from this repository's tracked files. |

## Local checkout and public availability

The publication set includes the current scientific work, all 26 maintained test modules and their shared inventory fixture in `tests/conftest.py`. It also includes the 14 selected scientific source additions: `core/uv_luminosity_function.py` and the current SNR, gas-comparison and figure-refresh modules in `analysis/`. Tests are no longer excluded by `.gitignore`.

The current figure inputs and evidence included in that publication set are:

- `output/figure7_no_reference/generation.json`
- `output/main_pge_refresh/bands_mm_hd.npz`
- `output/main_pge_refresh/bands_vro_so.npz`

The two current allowed-history PDFs, `figures/SNR_MM_CMB_HD_allowed_histories_tq6.pdf` and `figures/SNR_VRO_CMB_SO_allowed_histories_tq6.pdf`, are also included. Most generated files under `output/` remain ignored, including some historical inputs and caches used by the SNR workflow. This publication set does not yet provide a complete fresh-run sequence. Historical and example figure exports remain local-only.

Manuscript source and build products remain local under `paper/`, `tmp/`, and ignored parts of `output/`. The generated `output/pdf/helium_reionization_ksz_draft.pdf` and its validation sidecar are excluded from Git tracking while their local copies are preserved. The manuscript build/update utilities `analysis/build_ionization_density_note.py`, `analysis/update_rubin_lbg_text.py`, and `analysis/update_rubin_uv_text.py` are also ignored. The five maintained scientific notebooks, figure-generation code and current scientific figure PDFs remain part of the research repository; generated example and legacy exports are retained locally.

## Environment and units

Run commands from the repository root in the existing scientific Python environment. The source imports NumPy, SciPy, Matplotlib, Astropy, CAMB, hmf, pandas, xarray, and IPython. The history-figure driver additionally uses nbformat; tests use pytest. A Jupyter interface is needed to work interactively with the notebooks.

A recorded figure-generation environment used Python 3.11.7, NumPy 1.26.4, SciPy 1.12.0, Matplotlib 3.8.0, Astropy 6.0.0, CAMB 1.5.4, and hmf 3.4.4. These are historical provenance values, not a complete or newly validated installation specification. Dependency packaging and version policy are pending.

Scientific functions generally use the natural units in `core/my_units.py`. Multiply a numeric physical value by its unit constant when passing it to a function; divide a returned quantity by the appropriate constant to obtain a value in that unit. Check each function's docstring for array shapes, physical/comoving conventions, and redshift ordering.

Imports can initialize cosmological tables, load data, and change Matplotlib defaults. Several analysis scripts also change the process working directory on import, so they should not be imported indiscriminately as a smoke test.

## Notebooks

| Notebook | Role |
| --- | --- |
| `paper figures.ipynb` | Main paper-figure definitions and plotting workflow. |
| `QLFmodel/bubble_profile_tests.ipynb` | Bubble-profile comparisons and radial-convergence diagnostics. |
| `sorini_reproduction/sorini reproduction.ipynb` | Seven scientific example plots: gas-profile fits and comparisons, Fourier profile, cross-power spectrum and ionization profile. |
| `QLFmodel/bubble distribution tests.ipynb` | Bubble-distribution derivation and convergence checks. |
| `QLFmodel/qc/qlf kendrick.ipynb` | QLF table sanity plots. |

The Sorini notebook contains 16 code cells after removing print-only checks, an isolated trial-radius calculation, an empty cell and an overwritten function definition. All seven scientific plotting examples are retained.

These five notebooks form the maintained notebook inventory. `halo model tests.ipynb` is retained locally and excluded from Git tracking. Checks that depended solely on that retired notebook have been removed; the production halo-model tests remain. `snr_candidate_execution.ipynb` is also retained locally and excluded from Git tracking. Five maintained scientific notebooks remain tracked. Both diagnostic notebooks now save into separate subfolders of `figures/diagnostics/`. The maintained tests do not depend on either historical notebook or on private checkpoint notebooks. Older exploratory notebooks are not substitutes for the current paper calculation. Some example notebooks expect their own directory as the working directory, including the QLF table sanity notebook and the bubble-distribution notebook; inspect their initial path setup before executing them.

## Figure locations

Scientific figure files in the research repository are collected under `figures/`:

| Path | Contents and Git policy |
| --- | --- |
| `figures/*.pdf` | The 23 current scientific figures; their existing filenames are preserved. |
| `figures/examples/bubble_profiles/` | The 14 generated bubble-profile example PNGs; local-only and ignored. |
| `figures/examples/sorini/` | The seven generated Sorini reproduction PNGs; local-only and ignored. |
| `figures/diagnostics/<workflow>/` | Local previews and diagnostic plots; ignored. |
| `figures/archive/qlf_legacy/` | The 17 historical QLF PDFs previously under `QLFmodel/QLFmodel/figures/`; local-only and ignored. |
| `figures/archive/output/` and `figures/archive/tmp/` | Local historical figure copies, preserving their former directory structure; ignored. |
| `figures/relocations.json` | Old and new paths, SHA-256 hashes and original Git status for the relocated figures. |

The paper-figure, bubble-profile and Sorini notebooks find the repository root when launched from a directory inside the checkout. Their save locations therefore stay fixed even when the working directory changes. Updated analysis drivers also write previews and figure backups into the corresponding central subfolders; numerical results and caches remain under `output/`.

The consolidation moved 695 files without changing their contents. The 38 formerly tracked example/historical exports were subsequently made local-only under F01; all 695 relocated files are now ignored. Their original Git status remains recorded as historical information in the relocation registry. Existing generation records retain their original paths and hashes. `figures/generate_manifest.py` resolves relocated paths through `relocations.json` and continues to check the original content hashes. A relocation is not a new figure-generation run. Captured historical scripts and notebooks also retain their original paths; use maintained drivers for new runs.

The separate `paper/` manuscript repository and its 49 figure copies remain local and excluded from this repository. The central figure layout covers the research repository; manuscript copies stay with the separate manuscript project. Manuscript documents, page renders, reference papers and review PDFs are documents and remain in their document directories.

## Numerical and plotting entry points

The following commands describe existing interfaces. They have not all been rerun following the cleanup. Forecast drivers write results and can perform substantial CAMB/HMF and bubble-profile calculations; plotting drivers can overwrite figure files and captured run records.

| Task | Command from the repository root | Required inputs and behavior |
| --- | --- | --- |
| Recompute the 70-model SNR grid | `OMP_NUM_THREADS=2 MPLBACKEND=Agg python -m analysis.snr_grid --workers 1` | Requires the bundled bubble tables; writes `output/snr_grid_current.json` and caches under `output/snr_grid_cache/`. The serial worker option avoids spawning an OpenMP process pool. |
| Compute allowed histories at a lifetime of one million years | `OMP_NUM_THREADS=2 MPLBACKEND=Agg python -m analysis.allowed_tq6_snr` | Requires a complete, current SNR grid and matching weights under `output/completion_snr/`; writes `output/allowed_tq6_snr/`. |
| Compute the lower-panel representative model | `OMP_NUM_THREADS=2 MPLBACKEND=Agg python -m analysis.rounded_fiducial_snr` | Requires the current grid and the same completion weight caches; writes `output/rounded_fiducial_snr/`. |
| Render the current five SNR PDFs | `MPLBACKEND=Agg python -m analysis.fiducial_snr_figure` | Requires complete, hash-matching grid, fiducial, allowed-history and rounded-model results and their model tables. Executes selected notebook plotting cells. |
| Render the two combined gas-plus-reionization panels | `MPLBACKEND=Agg python -m analysis.refresh_pge_combined` | Reads `output/main_pge_refresh/results.json`, `bands_mm_hd.npz`, and `bands_vro_so.npz`; records a partial figure-generation run. |
| Render the gas appendix figure | `MPLBACKEND=Agg python -m analysis.refresh_uv_gas_figure` | Uses the production gas calculation and writes figure/run records. |
| Calculate gas-plus-helium SNR | `OMP_NUM_THREADS=2 MPLBACKEND=Agg python -m analysis.total_snr` | Requires the current grid, rounded-model result and matching completion weights; writes `output/total_snr/`. |

The SNR plotting driver and several figure-refresh drivers also copy PDFs into `paper/figures/`. That directory must exist for those entry points. Use a disposable research checkout when experimenting with these drivers if the manuscript should remain unchanged.

The completion weight caches are generated by `analysis.completion_snr`, which currently reads mass samples from the ignored historical file `output/rubin_uv_lf_update/before/output/snr_grid_current.json`. This dependency still prevents a self-contained fresh-run sequence. The older `analysis.fiducial_snr` and `analysis.refresh_snr_forecasts` generators use a historical external-bias convention for Rubin; they are not interchangeable with the current survey-dependent SNR calculation. `analysis.snr_figure` also retains older output filenames. Keep these historical helpers and records until their dependencies are explicitly reconciled.

## Input data and provenance

The 285 bubble-distribution CSVs under `QLFmodel/data_files/` are model inputs. The QLF interpolator reads 21 decimal-name tables from redshift 2.0 to 6.0 in steps of 0.2. Five integer-name legacy QLF copies are retained; the sanity notebook reads the z=3-6 copies, and all five appear in historical source inventories.

The runtime CMB templates are `core/cmb/lensing.csv`, `late-ksz.csv`, and `reio-ksz.csv`. The `HD.csv`, `S4.csv`, and `SO.csv` files are reference curves: the current forecasts use the analytic channel-noise prescription instead. `core/cmb/wpd_project.tar` preserves the digitization project.

`python -m QLFmodel.regenerate_bubble_data` regenerates every bubble CSV by default; explicit file arguments restrict it to selected tables. This overwrites data and its generation manifest, so it is a regeneration operation, not a routine verification step.

Cache and provenance records contain hashes of complete source files. Documentation or formatting changes can invalidate those hashes even when equations are unchanged. The current saved SNR reports have source-hash mismatches after the cleanup; their loaders will reject stale records. Do not edit captured hashes to make a check pass. New numerical/figure runs must be recorded separately while retaining the original generation evidence.

`figures/generation_manifest.json` contains current sources and nested historical records. Its checker validates current source/evidence hashes and figure records; it does not recursively validate every historical source. Some historical evidence exists only in the local `output/` tree. A passing current figure check therefore does not establish that every numerical cache is current or that the entire history is available in a public checkout.

## Verification

Run the regression suite from the repository root in the scientific environment:

```sh
OMP_NUM_THREADS=2 MPLBACKEND=Agg python -m pytest tests/
```

Check the current figure record without changing it. Source/notebook cleanup has not been followed by figure regeneration, so source-hash mismatches are expected until a new run is recorded:

```sh
python -B figures/generate_manifest.py --check
```

After the figure consolidation, the full regression suite reported 171 passed and one failed test (72 warnings, 145.29 seconds). The remaining failure, `test_figure_manifest_matches_recorded_generation`, reports that the saved figure record predates the approved changes to `paper figures.ipynb`; affected figures must be rerun and their actual generation recorded before it can pass. The new checks cover notebook save locations from different working directories and continued hash validation after a figure moves. All 695 relocated figures, the 23 current root PDFs and 24 affected historical records were independently verified unchanged. The shared source inventory now limits the HMF and cosmology scans to maintained scientific files and the five maintained notebooks, excluding scratch work, historical output snapshots, retired/local notebooks, and private checkpoints. Production halo-model tests and the scientific assertions and tolerances remain in place.

After the F01/F02 local-only exclusions and Sorini notebook cleanup, the 25 affected notebook, inventory, SNR-configuration and save-location checks passed (7 warnings, 8.30 seconds). All seven retained Sorini plotting cells and their saved outputs match the pre-cleanup notebook; figures were not regenerated. The direct figure-manifest check still reports only the existing paper-notebook source mismatch.

The exact public snapshot was then tested in an isolated checkout containing only its 490 publication files: 171 tests passed and the same figure-provenance test failed (72 warnings, 137.96 seconds). No manuscript, retired notebook or local figure archive was needed by that test run.

The cleanup edits preserve scientific constants and equations; publication also includes the separately approved current scientific work. Historical-cache preparation, expensive forecast and figure regeneration, and installable-package support remain separate work.
