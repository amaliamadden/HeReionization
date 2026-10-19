# Helium reionization and kSZ forecasts

Python tools for modeling quasar-driven helium reionization, ionized bubbles, galaxy–electron power spectra, and kinetic Sunyaev–Zel'dovich (kSZ) signal-to-noise ratios. Use the model functions directly for your own calculations, or explore the notebooks and plotting scripts.

## Main manuscript

The Fisher manuscript is now the main draft in `paper/draft new.tex`. The `paper/` directory is a separate Git repository synced to Overleaf. The previous manuscript is preserved in `paper/old notes/draft pre-fisher.tex`; `paper/draft fisher.tex` is a compatibility entry point. Build from `paper/` with `latexmk -pdf -jobname=helium_reionization_ksz_draft "draft new.tex"`.

The 19 October recombination correction makes individual episodes use the same evolving mean electron density as the global history (Eqs. 6 and 8). The generation code and manuscript now implement this common mean-density approximation. **The bundled bubble CSVs and saved forecast figures/SNRs still use the earlier fixed pre-HeIII density and have not been regenerated.** Regenerate the bubble tables with `python -m QLFmodel.regenerate_bubble_data`, then refresh the dependent spectra and forecasts before treating those outputs as predictions of the revised model. The matched-source continuous-equation check and fresh finite-grid moment diagnostics are recorded separately in `output/recombination_consistency/validation.json`; the latter still show numerical integration residuals.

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
from analysis.profile_windows import top_hat_window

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

Calculate the original Sorini one-halo plus two-halo gas contribution at redshift 3.5. `VRO` is the bundled ideal magnitude-limited Rubin-like galaxy sample. This example includes halo/profile integrations and is slower than the preceding plots.

```python
import numpy as np
import matplotlib.pyplot as plt
from core.my_units import Mpc
from core.surveyclass import VRO
from analysis.sorini_gas import spectra

k = np.geomspace(1e-3, 10.0, 160)
result = spectra(k / Mpc, np.array([3.5]), VRO)
plt.loglog(k, result["total"][0] / Mpc**3)
plt.xlabel(r"$k$ [Mpc$^{-1}$]")
plt.ylabel(r"$P_{ge}^{\rm gas}$ [Mpc$^3$]")
plt.show()
```

`result` also contains the one-halo and two-halo terms (`one` and `two`), with axes `[redshift, wavenumber]`.

## Forecasts and further examples

To calculate the bundled SNR parameter grid:

```sh
OMP_NUM_THREADS=2 MPLBACKEND=Agg python -m analysis.snr_grid --workers 1
```

This writes `output/snr_grid_current.json` and reusable caches under `output/snr_grid_cache/`. It is a substantially longer calculation. Specialized SNR plotting drivers require additional calculated results and matching caches; check their input requirements before running the full plotting notebook.

The main Fisher draft uses the ASO Table 1 goal specifications and VRO Gaussian photo-z scatter `sigma_z = 0.03 * (1 + z)`. Its calculations are in `analysis/aso_photoz_forecasts.py` (`weights`, `bands`, and `scan` modes), with inputs from `analysis/aso_goal_forecasts.py`. The photo-z integral damps both galaxy legs and leaves Poisson noise unchanged; MegaMapper retains the spectroscopic approximation. Results and reusable model spectra are saved under `output/aso_goal_photoz/`. These assumptions belong to this draft's analysis pipeline; the original `analysis.snr_grid` command above retains its original instrument and zero-photo-z settings.

The Fisher draft now adds a simple analytic foreground covariance: fixed thermal SZ, clustered and Poisson CIB, and radio-source templates combined with standard minimum-variance ILC weights. Both surveys also use the shared angular covariance in `analysis/photoz_forecast.py`, with survey inputs prepared by `analysis/redshift_covariance.py`. Linear Kaiser RSD modifies the long galaxy-velocity spectrum and coherent two-halo galaxy covariance; one-halo and Poisson terms receive no Kaiser enhancement, and short modes retain the nearly transverse approximation. VRO retains its Gaussian photo-z window and MegaMapper uses zero radial scatter. Run `python -m analysis.foreground_forecasts` to reweight the saved spectra, then `python -m analysis.aso_goal_figures --foregrounds` to render the updated figures. Results are in `output/aso_foregrounds/`; foreground assumptions and template provenance are in [analysis/data/foregrounds/README.md](analysis/data/foregrounds/README.md). This includes residual foreground variance and the instrumental cost of cleaning, without new foreground nuisance parameters or a map simulation.

Next run `python -m analysis.model_scan_fisher` and `python -m analysis.model_scan_fisher_figures`. These fit a separate helium amplitude and the gas nuisance amplitudes for every scanned quasar model, using that model's helium spectrum and kSZ coefficient. The new `output/aso_foregrounds/scan_fisher_*.json` files preserve the original known-gas results and add all five Fisher scenarios. Two figures compare known gas with independent one- and two-halo gas amplitudes in six redshift bins: the lifetime and allowed-history scans each use survey columns and matching axes for the two gas assumptions. Shading spans sampled physical models, not a confidence interval; lines connect computed values in log host mass. The existing cumulative Fisher figure shows the intermediate gas freedoms for the optimistic model.

Run `python -m analysis.halo_component_snr` for the optimistic benchmark's separate helium-bubble one- and two-halo SNRs, including a joint amplitude fit and a comparison that frees only the ordinary-gas one-halo amplitude. Its current foreground/photo-z/RSD inputs and results are recorded in `output/halo_component_snr/`. Next run `python -m analysis.halo_component_scan` to recompute both bubble components and the gas-one-halo-only case for the 36 sampled lifetime/host-mass models, then `python -m analysis.halo_component_figures` to render the projection curves. The component figure compares conditional and joint fits; the gas figure expands the original lifetime comparison to three rows (known gas, free gas 1h, free gas 1h+2h), using the same survey panels, lifetime envelopes, and host-mass interval. The paper omits the former two-row history-scan figure; its computations and generated artifacts remain available. The retained projections use plain gray host-mass shading, with ASO goal sensitivity specified in captions rather than panel titles. These fixed-history calculations distinguish bubble-template detection from the additional mean-ionization information in the full kSZ normalization; they do not forecast physical history parameters.

Run `python -m analysis.halo_history_scan` and then `python -m analysis.halo_history_figures` for companion component and three-row gas projections at fixed `t_q=1e4` years. These vary `(alpha,C)` over `(2,2)`, `(2,3)`, `(2,4)`, `(2,5)`, `(2.3,1)`, and `(2.3,2)`, with seven host masses per history. The solid reference is `(2.3,2)`; colored bands span the six models satisfying `2.5 <= z_end <= 3.0`, not confidence intervals. The new history reports and figure manifest are separate from the unchanged lifetime outputs.

After those calculations, `python -m analysis.build_fisher_draft` updates the main manuscript, `paper/draft new.tex`, from the archived `paper/old notes/draft pre-fisher.tex`, verifying the halo-component report before adding its figures and interpretation. Build that source with LaTeX, then run `python -m analysis.build_fisher_draft --package` to update the editable source archive. Matching instrument-only forecasts with RSD are recorded as `no_foreground_rsd` in `output/aso_foregrounds/results.json`; `no_rsd` records the foreground calculation with RSD disabled. The earlier forecasts in `output/aso_goal_photoz/` omit both RSD and frequency-dependent foregrounds. Numerical validation is in `output/aso_foregrounds/rsd_validation.json`, and the saved RSD before/after comparison is in `output/rsd_comparison/`.

For interactive examples, see the [bubble-profile notebook](QLFmodel/bubble_profile_tests.ipynb) and [Sorini gas-profile notebook](sorini_reproduction/sorini%20reproduction.ipynb).

## Units and inputs

Most functions use the natural units in `core/my_units.py`: multiply physical inputs by constants such as `Mpc` or `MSolar`, and divide outputs by the corresponding constants to convert back. Bubble-profile helpers named `*_mpc` instead take numerical comoving Mpc or Mpc⁻¹ directly. Check function docstrings for shapes and conventions.

Shared cosmological parameters are defined in `core/cosmology.py`. Bundled numerical tables use a fixed cosmology and model parameters; changing those assumptions requires regenerating the affected tables and caches.
