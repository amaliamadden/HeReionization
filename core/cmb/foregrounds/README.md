# CMB foreground template

`sz_template_battaglia.csv` gives the shape of the thermal Sunyaev–Zel'dovich (tSZ) foreground. It comes from [szar](https://github.com/nbatta/szar/blob/master/input/sz_template_battaglia.csv).

[core/cmb_foregrounds.py](../../cmb_foregrounds.py) uses this table along with simple models for the cosmic infrared background and radio sources. Its equations and default parameters follow [szar's foreground model](https://github.com/nbatta/szar/blob/master/szar/foregrounds.py). The tSZ shape is held fixed beyond the end of the table.

The paper forecast uses the radio-source model in [core/hotinli_radio.py](../../hotinli_radio.py). It replaces the simple radio model while keeping the other foreground components.

The model does not include atmospheric or Galactic emission, correlations between foreground components, or frequency decorrelation. It follows the foreground treatments discussed in [Dunkley et al. (2013)](https://arxiv.org/abs/1301.0776), [Madhavacheril et al. (2017)](https://arxiv.org/abs/1708.07502), and [Hotinli et al. (2021)](https://arxiv.org/abs/2108.02207).
