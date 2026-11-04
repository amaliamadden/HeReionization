# Hotinli / Lagache radio source-count fits

`auto_fit_vals.dat` and `Para_6degPol_XPS_Scut.dat` are fit tables from
https://github.com/msyriac/orphics/tree/d062f3932c5431393b8964086fd8c6f6e833fd30/data/radio_counts
and reproduce the radio-source fits of Lagache et al., A&A 642, A232
(2020), https://arxiv.org/abs/1911.09466, Eqs. 2--3. The BSD-2-Clause
orphics license is included. The analysis uses Hotinli et al.'s masking
thresholds and omits radio power at 225 and 280 GHz, as in Appendix A of
https://arxiv.org/abs/2108.02207. The cross-frequency flux limits are
within the Lagache fit's stated 1 mJy--1 Jy range; CMB-HD's 1 mJy is at
the lower boundary. The nearest available fit frequencies are used, as
in orphics. Cross-band intensity power is converted with the product of
the two band-specific conversion factors.

The published 2021 `orphics.foregrounds.get_radio_power` implementation
(commit cbc954b) uses the first band's conversion factor squared for
cross-spectra and does not swap the fitted flux-cut arguments when the
band order is reversed. Those operations can produce an order-dependent
matrix. We instead use the symmetric cross-band conversion and correctly
ordered flux cuts. Our implementation therefore follows the Lagache fits
and Hotinli thresholds, but is not a byte-for-byte reproduction of that
public implementation.
