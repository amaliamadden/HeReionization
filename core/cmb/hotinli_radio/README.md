# Radio foreground tables

The `.dat` files contain radio-source tables from [orphics](https://github.com/msyriac/orphics/tree/d062f3932c5431393b8964086fd8c6f6e833fd30/data/radio_counts). They use the source-count fits of [Lagache et al. (2020)](https://arxiv.org/abs/1911.09466). The orphics BSD-2-Clause license is included in this folder.

[core/hotinli_radio.py](../../hotinli_radio.py) uses the fit tables and the source-masking limits in [Hotinli et al. (2021)](https://arxiv.org/abs/2108.02207). It uses the closest available fit frequency for each survey channel and leaves out radio power at 225 and 280 GHz. For pairs of channels, it uses the conversion factor for each channel and keeps the result symmetric.
