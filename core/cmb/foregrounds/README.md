The thermal-SZ D_ell shape is the public Battaglia template distributed with
[szar](https://github.com/nbatta/szar/blob/master/input/sz_template_battaglia.csv),
downloaded 2026-10-15. Model equations and fixed defaults follow
[szar/foregrounds.py](https://github.com/nbatta/szar/blob/master/szar/foregrounds.py).

At 150 GHz, the amplitude parameters are A_tSZ=5.6, A_CIB,clustered=4.9,
A_CIB,Poisson=6.9 and A_radio=3.1 microkelvin squared, with pivot ell=3000.
The tSZ parameter multiplies the supplied shape without renormalizing it.
Frequency scaling uses the project natural units and canonical CMB temperature;
it therefore differs slightly from the original reference implementation.
Above its ell~10020 endpoint, D_ell is held fixed up to the existing
forecast limit ell~10815; this avoids a negative extrapolated template.
CIB has D_ell proportional to ell^0.8 (clustered) or ell^2 (Poisson), with
a modified blackbody of T=24 K and beta=1.2; radio has D_ell proportional
to ell^2 and intensity spectral index -0.5. Each component is coherent
across frequency. Cross-component correlations are set to zero.

This is a deliberately simple fixed-foreground forecast. In particular,
the radio prescription is the szar analytic power law, not the
flux-cut-dependent Lagache source-count model used by Hotinli et al.
(2021), Appendix A. No experiment-specific source-mask optimization,
frequency decorrelation, atmosphere, Galactic emission, or additional
foreground deprojection is included. Existing CMB and kSZ spectra are
added once after the ILC noise is computed.

References: Dunkley et al. (2013), arXiv:1301.0776;
Madhavacheril et al. (2017), arXiv:1708.07502;
Hotinli et al. (2021), arXiv:2108.02207, Appendix A.
