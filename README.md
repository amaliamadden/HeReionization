# Helium reionization and kSZ forecasts

Python tools for modeling quasar-driven helium reionization, ionized bubbles, galaxy–electron power spectra, and kinetic Sunyaev–Zel'dovich (kSZ) signal-to-noise ratios.

## Getting started

Run the code from the repository root using Python 3.11. The example below was checked with these dependency versions:

```sh
git clone https://github.com/amaliamadden/HeReionization.git
cd HeReionization
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==1.26.4 scipy==1.12.0 matplotlib==3.8.0 \
    astropy==6.0.0 camb==1.5.4 hmf==3.4.4 pandas==2.1.4 \
    xarray==2023.6.0 ipython==8.20.0
```

Jupyter is optional for exploring the notebooks. Initial imports perform cosmological calculations and may take a little time.

## Example: helium ionization history

Run this in Python from the repository root:

```python
import numpy as np
import matplotlib.pyplot as plt
from QLFmodel.qlf_functions import x_HeIII_capped

z, fraction = x_HeIII_capped(
    C=3, z_values=np.linspace(6, 2, 100), sed_alpha=1.7
)
plt.plot(z, fraction)
plt.xlabel("Redshift")
plt.ylabel("Doubly ionized helium fraction")
plt.show()
```

Change `C` (clumping factor, 0–5) and `sed_alpha` (ionizing spectral slope) to explore different histories. This function supports redshifts 2–6 and returns them in decreasing order, with the helium fraction between 0 and 1.

## Using the model

- [`QLFmodel/`](QLFmodel/) contains luminosity functions, ionization histories and bubble models. `QLF_model` in `qlf_functions.py` loads the bundled tables in `QLFmodel/data_files/`.
- [`core/`](core/) contains cosmology, survey definitions, gas profiles and kSZ calculations. Cosmological parameters are defined in `core/cosmology.py`.
- [`analysis/`](analysis/) contains forecast and plotting scripts. Some require additional calculated results or caches; check their input paths before running.
- [`sorini_reproduction/sorini reproduction.ipynb`](sorini_reproduction/sorini%20reproduction.ipynb) and [`QLFmodel/bubble_profile_tests.ipynb`](QLFmodel/bubble_profile_tests.ipynb) provide gas- and bubble-profile examples.

Physical quantities use the natural units in `core/my_units.py`: multiply inputs by constants such as `Mpc` or `MSolar`, and divide outputs by the same constants to convert back. Function docstrings describe array shapes and conventions.
