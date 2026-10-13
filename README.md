# Helium reionization and kSZ forecasts

Python tools for modeling quasar-driven helium reionization, ionized bubbles, galaxy–electron power spectra, and kinetic Sunyaev–Zel'dovich (kSZ) signal-to-noise ratios. Use the model functions directly for your own calculations, or explore the notebooks and plotting scripts.

## Repository guide

| Path | What you will find |
| --- | --- |
| [`core/`](core/) | Cosmology, units, CAMB/HMF interfaces, galaxy surveys, gas profiles and kSZ calculations. |
| [`core/cmb/`](core/cmb/) | CMB power-spectrum templates and reference noise curves. |
| [`QLFmodel/`](QLFmodel/) | Quasar luminosity functions, helium ionization histories, bubble distributions and profiles. |
| [`QLFmodel/data_files/`](QLFmodel/data_files/) | Precomputed bubble-distribution tables loaded by `QLF_model`. |
| [`QLFmodel/qc/`](QLFmodel/qc/) | Luminosity-function calculator and tabulated inputs. |
| [`analysis/`](analysis/) | Forecast calculations, plotting helpers and batch drivers. |
| [Plotting notebook](paper%20figures.ipynb) | Luminosity functions, ionization histories, bubble distributions, power spectra and SNR plots. |
| [`sorini_reproduction/`](sorini_reproduction/) | Gas-profile examples and comparisons with the Sorini model. |
| [`figures/`](figures/) | Scientific plots; examples and diagnostics use subfolders. |
| [`output/`](output/) | Numerical results, reusable caches and calculation records. |
| [`tests/`](tests/) | Scientific regression and consistency checks. |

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

These standalone examples adapt calculations from the [plotting notebook](paper%20figures.ipynb) into shorter scripts. Run each in Python from the repository root. They use bundled inputs and compute their results directly.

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
from analysis.gas_completion import top_hat_window

k = np.geomspace(0.01, 10**1.5, 400)
radius = 2.0
for alpha in [2.0, 2.3]:
    window = tanh_window_mpc(k, radius, z=3.0, alpha=alpha)
    plt.semilogx(k, window, label=fr"Tanh, $\alpha={alpha}$")
plt.semilogx(k, top_hat_window(k * radius), "--", label="Top hat")
plt.xlabel(r"$k$ [Mpc$^{-1}$]")
plt.ylabel(r"$W(k)$")
plt.legend()
plt.show()
```

### Galaxy–electron gas power spectrum

Calculate the compensated gas contribution at redshift 3.5 with 1 Mpc smoothing. `VRO` is the bundled ideal magnitude-limited Rubin-like galaxy sample. This example includes halo/profile integrations and is slower than the preceding plots.

```python
import numpy as np
import matplotlib.pyplot as plt
from core.my_units import Mpc
from core.surveyclass import VRO
from analysis.gas_completion import spectra

k = np.geomspace(1e-3, 10.0, 160)
result = spectra(k / Mpc, np.array([3.5]), VRO, radii_mpc=(1.0,))
plt.loglog(k, result["total"][0, 0] / Mpc**3)
plt.xlabel(r"$k$ [Mpc$^{-1}$]")
plt.ylabel(r"$P_{ge}^{\rm gas}$ [Mpc$^3$]")
plt.show()
```

`result` also contains the one-halo and two-halo terms (`one` and `two`), with axes `[smoothing radius, redshift, wavenumber]`.

## Forecasts and further examples

To calculate the bundled SNR parameter grid:

```sh
OMP_NUM_THREADS=2 MPLBACKEND=Agg python -m analysis.snr_grid --workers 1
```

This writes `output/snr_grid_current.json` and reusable caches under `output/snr_grid_cache/`. It is a substantially longer calculation. Specialized SNR plotting drivers require additional calculated results and matching caches; check their input requirements before running the full plotting notebook.

For interactive examples, see the [bubble-profile notebook](QLFmodel/bubble_profile_tests.ipynb) and [Sorini gas-profile notebook](sorini_reproduction/sorini%20reproduction.ipynb).

## Units and inputs

Most functions use the natural units in `core/my_units.py`: multiply physical inputs by constants such as `Mpc` or `MSolar`, and divide outputs by the corresponding constants to convert back. Bubble-profile helpers named `*_mpc` instead take numerical comoving Mpc or Mpc⁻¹ directly. Check function docstrings for shapes and conventions.

Shared cosmological parameters are defined in `core/cosmology.py`. Bundled numerical tables use a fixed cosmology and model parameters; changing those assumptions requires regenerating the affected tables and caches.
