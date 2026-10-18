# CLAUDE.md

Context for Claude Code sessions working in this repository.

## Project overview

This is research code for forecasting how well a kinetic Sunyaev–Zel'dovich (kSZ)
signal from quasar-driven helium (He II -> He III) reionization can be detected by
cross-correlating CMB maps with galaxy surveys. Quasar luminosity functions set
ionizing photon rates, which give He III ionization histories and ionized-bubble
size distributions (with tanh or top-hat bubble profiles). These feed a halo model
of the galaxy–electron power spectrum P_ge (with a separate halo-gas contribution
based on Sorini et al. 2024). The code then computes kSZ signal-to-noise ratios
over a grid of model parameters for survey pairs such as Rubin (`VRO`) + Simons
Observatory (`CMB_SO`) and MegaMapper (`megamapper`) + CMB-HD (`CMB_HD`).

## Repository layout

- `core/`: shared physics library.
  - `cosmology.py`: the single source of truth for cosmological parameters.
  - `my_units.py`: natural units (GeV = 1).
  - `preamble.py`: star-imported by most modules. Loads numpy, scipy, matplotlib, hmf, camb, IPython.
  - `camb_wrapper.py` and `hmf_wrapper.py`: matter power and halo mass function.
  - `kszfunctions.py`: NFW profiles, halo bias, HOD, P_gg/P_gv, `SNR()`, `Delta_Pge()`.
  - `surveyclass.py`: `GalaxySurvey` and survey instances, plus `CMB_experiment`, `CMB_SO`, `CMB_HD`.
  - `survey_inputs.py` and `uv_luminosity_function.py`: survey number densities and biases.
  - `gasprofile.py`: Sorini gas profiles.
  - `redshift_ordering.py`: checks that redshift axes are in the expected order.
  - `core/cmb/`: CMB spectra and noise CSVs.
- `QLFmodel/`: quasar and bubble model.
  - `qlf_interpolated.py`: `dndlogL`.
  - `qlf_functions.py`: ionization histories, `N_M_V`, and `QLF_model`, which loads a bubble table.
  - `bubble_pdf.py` and `bubble_profiles.py`: bubble PDFs and window functions.
  - `regenerate_bubble_data.py`: rebuilds the bubble CSV tables.
- `QLFmodel/data_files/`: precomputed bubble tables named `Nb_tq_<tq>_Me_<Me>_C_<C>[_alpha_<alpha>].csv` (quasar lifetime, host-mass threshold, clumping factor, SED slope). There are about 285 files, roughly 1.6 GB in total. Read them; don't regenerate or rewrite them unless asked.
- `QLFmodel/qc/`: the C luminosity-function calculator (`qlf_calculator.c`, `run_qlf.sh`) and its `qlf_z*.txt` outputs.
- `analysis/`: forecast drivers, figure-refresh scripts, and plotting helpers (`plotstyle.py`, `bandpower_plotting.py`). Each script's module docstring says what it does. Run them as modules from the repo root, for example `python -m analysis.snr_grid`.
- `paper figures.ipynb`: the main plotting notebook. It finds the repo root, `chdir`s there, and writes PDFs into `figures/`.
- `figures/`: paper figure PDFs, plus `generate_manifest.py`, `generation_manifest.json` (SHA256 provenance) and `relocations.json`.
- `output/`: numerical results, caches, and JSON provenance records.
- `sorini_reproduction/`: notebook comparing against the Sorini gas model.
- `tests/`: pytest regression and consistency checks.

## Setup

There is no requirements.txt or pyproject. The README pins the tested environment, Python 3.11 with:

```sh
python -m pip install numpy==1.26.4 scipy==1.12.0 matplotlib==3.8.0 \
    astropy==6.0.0 camb==1.5.4 hmf==3.4.4 pandas==2.1.4 \
    xarray==2023.6.0 ipython==8.20.0
python -m pip install pytest nbformat   # needed for the tests
```

- scipy must be older than 1.14, because `core/preamble.py` and `qlf_functions.py` use `scipy.integrate.simps`.
- `camb==1.5.4` is published only as source and needs a Fortran compiler. If there's no gfortran, a binary wheel of `camb` 1.5.x (for example 1.5.9) installs and passes the tests.
- Imports are slow, because `preamble` initializes CAMB and HMF.

## Running

Always run from the repo root. Modules import `core.*`, `QLFmodel.*`, `analysis.*` and `figures.*` as top-level packages.

- Tests: `MPLBACKEND=Agg python -m pytest -q tests`. Use `python -m pytest`; a bare `pytest` fails at collection with import errors. The full suite takes about 5 minutes.
- SNR grid (slow): `OMP_NUM_THREADS=2 MPLBACKEND=Agg python -m analysis.snr_grid --workers 1`. This writes `output/snr_grid_current.json` and `output/snr_grid_cache/`.
- Check figure provenance: `python figures/generate_manifest.py --check`.
- README examples: QLF, bubble windows, and gas P_ge. See README.md.

## Conventions

- Units: values are multiplied by constants from `core/my_units.py` (`Mpc`, `MSolar`, `L_sun`, ...), and outputs are divided by the same constant to convert back. Exception: bubble-profile helpers named `*_mpc` take plain comoving Mpc or Mpc^-1 numbers.
- Change cosmological parameters only in `core/cosmology.py`. The bundled tables and caches assume the current values, so changing them means regenerating those tables and caches.
- Redshift order is checked. Forecast redshift arrays must be strictly descending (earliest first; see `_require_descending_redshifts` in `kszfunctions.py`), and `QLF_model` arrays are labelled `earliest_first`.
- Figure provenance: `figures/generation_manifest.json` records SHA256 hashes of the figure PDFs and their sources, and `tests/test_figure_manifest.py` checks them. If you edit the notebook or a figure source without rerunning and re-recording, that test fails. Don't hand-edit the manifest hashes.
- `.gitignore` excludes `output/` and several local-only paths (`paper/`, `tmp/`, `*audit*`, `figures/diagnostics/`, `figures/archive/...`). Some files under `output/` are still tracked. Don't commit new large outputs, caches, or regenerated figures unless asked.
- `tests/conftest.py` lists the notebooks and local-only scripts the tests expect. Update it if you add or remove a notebook.

## Known state

- On `main` at fb3415c, `tests/test_figure_manifest.py::test_figure_manifest_matches_recorded_generation` fails with "source changed or missing: paper figures.ipynb". The other 171 tests pass. TODO for the authors: rerun the notebook and refresh the manifest, or confirm this is expected.

## Collaboration notes for Claude

- More than one person works in this repo. Don't assume you know everyone's in-progress work.
- Work on a feature branch and push that branch. Never push to `main`.
- Don't open pull requests unless asked.
- Keep changes minimal and scoped to the request. Don't reformat or refactor scientific code you weren't asked to touch, and don't regenerate tables, caches, or figures unless asked.
- Run the test suite (`python -m pytest tests`) before pushing, and report any failures, including ones that were already there.
