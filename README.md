# Helium reionization and the kSZ effect

This project models how quasars ionize helium in the early universe. It predicts how well galaxy surveys and measurements of the cosmic microwave background (CMB) could see the resulting signal through the kinetic Sunyaev–Zel'dovich (kSZ) effect.

## Get started

Create a Python environment from the project folder:

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==1.26.4 scipy==1.12.0 matplotlib==3.8.0 \
    astropy==6.0.0 camb==1.5.4 hmf==3.4.4 pandas==2.1.4 \
    xarray==2023.6.0 ipython==8.20.0 jupyterlab
jupyter lab
```

Open a notebook in `test_notebooks/`:

- [Paper figures](test_notebooks/paper%20figures.ipynb) plots the bubble model and survey forecasts.
- [Bubble profiles](test_notebooks/bubble_profile_tests.ipynb) explores the shapes of ionized bubbles.
- [Sorini reproduction](test_notebooks/sorini%20reproduction.ipynb) explores the ordinary-gas model.

Each notebook includes its figures, so they can be viewed directly on GitHub. The notebooks also save plots in `test_notebooks/figures/`. Some forecast plots need saved calculations in `output/forecasts/`.

## Forecast figures

The paper forecast combines the helium signal with ordinary gas, survey noise and foregrounds. The [forecast guide](forecasts/README.md) explains the calculations and how to run them.

Saved figures and calculation results are included in `output/forecasts/recombination_rerun/`. The forecast scripts also need compatible spectra and scan results in their standard input folders; the shared results do not supply all of those inputs. See the [forecast guide](forecasts/README.md) for details.

## Project folders

| Folder | What's inside |
| --- | --- |
| [core/](core/) | Cosmology, galaxy surveys, gas profiles, units and kSZ calculations. |
| [QLFmodel/](QLFmodel/) | Quasar luminosity functions, ionization histories and bubble models. |
| [QLFmodel/data_files/](QLFmodel/data_files/) | Bubble-distribution tables used by the model. |
| [forecasts/](forecasts/) | Forecast calculations and plotting code. |
| [test_notebooks/](test_notebooks/) | Notebooks and their figures. |
| `output/` | Saved forecast results and figures, plus local caches. |
| [tests/](tests/) | Checks for the scientific code. |

Calculations use the units in [core/my_units.py](core/my_units.py). For example, multiply a distance in megaparsecs by `Mpc` and divide a wavenumber in inverse megaparsecs by `Mpc` before passing them to the bubble-profile functions.
