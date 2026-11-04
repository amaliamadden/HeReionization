# Helium reionization and kSZ forecasts

Python tools for modeling quasar-driven helium reionization, ionized bubbles, galaxy–electron power spectra, and kinetic Sunyaev–Zel'dovich (kSZ) signal-to-noise ratios. Use the model functions directly for your own calculations, or explore the notebooks and plotting scripts.

## Main manuscript

The Fisher manuscript is now the main draft in `paper/draft new.tex`. The `paper/` directory is a separate Git repository synced to Overleaf. The previous manuscript is preserved in `paper/old notes/draft pre-fisher.tex`. Build from `paper/` with `latexmk -pdf -jobname=helium_reionization_ksz_draft "draft new.tex"`.

The 19 October recombination correction makes individual episodes use the same evolving mean electron density as the global history (Eqs. 6 and 8). The generation code and manuscript now implement this common mean-density approximation. **The bundled bubble CSVs and saved forecast figures/SNRs still use the earlier fixed pre-HeIII density and have not been regenerated.** Regenerate the bubble tables with `python -m QLFmodel.regenerate_bubble_data`, then refresh the dependent spectra and forecasts before treating those outputs as predictions of the revised model. The matched-source continuous-equation check and fresh finite-grid moment diagnostics are recorded separately in `output/validation/recombination_consistency/validation.json`; the latter still show numerical integration residuals.

## Repository guide

| Path | What you will find |
| --- | --- |
| [`core/`](core/) | Cosmology, units, CAMB/HMF interfaces, galaxy surveys, gas profiles and kSZ calculations. |
| [`core/cmb/`](core/cmb/) | CMB power-spectrum templates and reference noise curves. |
| [`QLFmodel/`](QLFmodel/) | Quasar luminosity functions, helium ionization histories, bubble distributions and profiles. |
| [`QLFmodel/data_files/`](QLFmodel/data_files/) | Precomputed bubble-distribution tables loaded by `QLF_model`. |
| [`QLFmodel/qc/`](QLFmodel/qc/) | Luminosity-function calculator and tabulated inputs. |
| [`forecasts/`](forecasts/) | Forecast calculations, plotting helpers and batch drivers; see the [file guide](forecasts/README.md). |
| [`test_notebooks/`](test_notebooks/) | Paper-figure, bubble-profile and Sorini gas-profile notebooks. |
| [`test_notebooks/figures/`](test_notebooks/figures/) | Figures produced by the notebooks. |
| [`output/`](output/) | Forecast results, reusable caches and validation records; see the [output guide](forecasts/README.md#output-folders). |
| [`tests/`](tests/) | Scientific regression and consistency checks. |

`test_notebooks/generate_manifest.py` records figure provenance. The existing
manifest and relocation records in `test_notebooks/figures/` describe earlier
runs and are stale after the code and figure moves; a fresh notebook run is
needed to record current provenance.

On this Mac, `forecasts/` is hidden in Finder; the setting is local and is not stored in Git.

## Getting started

Run from the repository root using Python 3.11. The examples below were checked with these dependency versions:

```sh
git clone https://github.com/amaliamadden/HeReionization.git
cd HeReionization
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==1.26.4 scipy==1.12.0 matplotlib==3.8.0 \
    astropy==6.0.0 camb==1.5.4 hmf==3.4.4 pandas==2.1.4 \
    xarray==2023.6.0 ipython==8.20.0
```

Use a Jupyter interface to explore the notebooks. Initial imports can take time because they initialize cosmological calculations.

## Example plots

These standalone examples adapt calculations from the [plotting notebook](test_notebooks/paper%20figures.ipynb) into shorter scripts. Run each in Python from the repository root. They use bundled inputs and compute their results directly.

### Quasar luminosity functions

Compare the B-band luminosity function at redshifts 2–6. The density is per natural logarithm of luminosity.

```python
import numpy as np
import matplotlib.pyplot as plt
from core.my_units import L_sun, Mpc
from QLFmodel.qlf_interpolated import dndlogL

luminosity = np.geomspace(1e7, 1e16, 200) * L_sun
for z in [2, 3, 4, 5, 6]:
    phi = dndlogL(z, luminosity)[0] * Mpc**3
    plt.loglog(luminosity / L_sun, phi, label=f"z = {z}")
plt.xlabel(r"$L_B$ [$L_\odot$]")
plt.ylabel(r"$dn/d\ln L_B$ [Mpc$^{-3}$]")
plt.legend()
plt.show()
```

### Bubble-profile windows

Compare diffuse tanh profiles with a top-hat bubble. Here, `radius = 2.0` is an example effective comoving radius in Mpc; choose another positive value to change the bubble size. The redshift (`z`) and spectral slope (`alpha`) are also adjustable.

```python
import numpy as np
import matplotlib.pyplot as plt
from QLFmodel.bubble_profiles import tanh_window_mpc
from core.preamble import W

k = np.geomspace(0.01, 10**1.5, 400)
radius = 2.0
for alpha in [2.0, 2.3]:
    window = tanh_window_mpc(k, radius, z=3.0, alpha=alpha)
    plt.semilogx(k, window, label=fr"Tanh, $\alpha={alpha}$")
plt.semilogx(k, W(k, radius), "--", label="Top hat")
plt.xlabel(r"$k$ [Mpc$^{-1}$]")
plt.ylabel(r"$W(k)$")
plt.legend()
plt.show()
```

### Galaxy–electron gas power spectrum

Calculate the original Sorini one-halo plus two-halo gas contribution at redshift 3.5. `VRO` is the bundled ideal magnitude-limited Rubin-like galaxy sample. This example includes halo/profile integrations and is slower than the preceding plots.

```python
import numpy as np
import matplotlib.pyplot as plt
from core.my_units import Mpc
from core.surveyclass import VRO
from core.gasprofile import gas_spectra

k = np.geomspace(1e-3, 10.0, 160)
result = gas_spectra(k / Mpc, np.array([3.5]), VRO)
plt.loglog(k, result["total"][0] / Mpc**3)
plt.xlabel(r"$k$ [Mpc$^{-1}$]")
plt.ylabel(r"$P_{ge}^{\rm gas}$ [Mpc$^3$]")
plt.show()
```

`result` also contains the one-halo and two-halo terms (`one` and `two`), with axes `[redshift, wavenumber]`.

## Forecasts and figures

The [paper figures notebook](test_notebooks/paper%20figures.ipynb) makes the model figures and
uses the original SNR grid. To recompute that grid, run:

```sh
OMP_NUM_THREADS=2 MPLBACKEND=Agg python -m forecasts.snr_grid --workers 1
```

The current published-depth ASO forecast and the two compact paper SNR figures
use saved spectra. Run these in order:

```sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg \
  python -m forecasts.simple_noise_forecast
MPLBACKEND=Agg python -m forecasts.figures.compact_snr_figures
```

The [forecast guide](forecasts/README.md) explains the folders, inputs and
provenance. The saved spectra still reflect the earlier recombination model;
reweighting them does not regenerate the physical model.

For interactive examples, see the [bubble-profile notebook](test_notebooks/bubble_profile_tests.ipynb) and [Sorini gas-profile notebook](test_notebooks/sorini%20reproduction.ipynb).

## Units and inputs

Most functions use the natural units in `core/my_units.py`: multiply physical inputs by constants such as `Mpc` or `MSolar`, and divide outputs by the corresponding constants to convert back. Bubble-profile helpers named `*_mpc` instead take numerical comoving Mpc or Mpc⁻¹ directly. Check function docstrings for shapes and conventions.

Shared cosmological parameters are defined in `core/cosmology.py`. Bundled numerical tables use a fixed cosmology and model parameters; changing those assumptions requires regenerating the affected tables and caches.
