"""Replace the benchmark table with the full component-scan comparison."""
import json
from analysis.snr_grid import ROOT, digest
from analysis.fisher_review_manuscript import replace_once
from analysis.forecast_structure_manuscript import _float


def adopt_three_row_components(text):
    path=ROOT/'output/three_row_components/results.json'
    report=json.loads(path.read_text());assert report['complete']
    assert digest(ROOT/report['generator'])==report['generator_sha256']
    for name,value in report['inputs'].items():assert digest(ROOT/name)==value,name
    for name,value in report['files'].items():
        assert digest(path.parent/name)==value,name
        if name.endswith('.pdf'):assert digest(ROOT/'paper/figures'/name)==value
    text=replace_once(text,_float(text,'table','tab:gas_fisher'),'')
    text=replace_once(text,'''MegaMapper/ASO goal; the benchmark table also includes VRO/SO and
VRO/ASO baseline.''','MegaMapper/ASO goal.')
    text=replace_once(text,r'''and is reported in the last two rows of Table~\ref{tab:gas_fisher}.
For the combined-signal forecasts in its first two rows, we impose''',r'''and is shown in the bottom rows of Figs.~\ref{fig:halo_components}
and \ref{fig:halo_components_history}.
For the combined-signal forecasts, we impose''')
    text=replace_once(text,r'at its fiducial value (Table~\ref{tab:gas_fisher}).',r'at its fiducial value (Fig.~\ref{fig:gas_twohalo_retained}).')
    text=replace_once(text,r'''two-halo term (the last two rows of Table~\ref{tab:gas_fisher}).
The fixed-background rows also show the effect of fixing or marginalizing
over the other helium amplitude, matching the conditional and joint
forecasts of Fig.~\ref{fig:halo_components}.''',r'''two-halo term (the bottom row of Fig.~\ref{fig:halo_components}).''')
    text=replace_once(text,r'''isolate the correlations between the two bubble components across quasar
models by holding the background fixed. In these figures, the conditional
SNR $\sqrt{F_{hh}}$ fixes the other bubble amplitude, while the joint SNR
$1/\sqrt{(F^{-1})_{hh}}$ marginalizes over it, using the corresponding
two-parameter Fisher matrix with $h\in\{\mathrm{1h},\mathrm{2h}\}$.
Because the templates are correlated, their conditional SNRs do not
add in quadrature; tying their amplitudes gives
${\rm SNR}^2=F_{\rm 1h,1h}+2F_{\rm 1h,2h}+F_{\rm 2h,2h}$.''',r'''show the effect of successively freeing the other helium amplitude
and the background amplitude. The top row gives the conditional SNR
$\sqrt{F_{hh}}$, with both other amplitudes fixed. The middle row
marginalizes over the other helium amplitude with the background fixed;
the bottom row marginalizes over both other amplitudes. The marginalized
SNR is $1/\sqrt{(F^{-1})_{hh}}$, using the two- or three-parameter
Fisher matrix appropriate to the row, with $h\in\{\mathrm{1h},\mathrm{2h}\}$.
Because the templates are correlated, their conditional SNRs do not
add in quadrature; with the background fixed, tying the helium amplitudes gives
${\rm SNR}^2=F_{\rm 1h,1h}+2F_{\rm 1h,2h}+F_{\rm 2h,2h}$.''')
    text=replace_once(text,'with gas fixed and $\\alpha=2.3$, $\\bar C=2$. Columns show',
                          'with $\\alpha=2.3$, $\\bar C=2$. Columns show')
    text=replace_once(text,'''rows show conditional and joint SNRs. Solid and dashed curves use''',r'''the top row fixes the other helium amplitude and the background,
the middle row frees the other helium amplitude with the background fixed,
and the bottom row frees both. Each SNR marginalizes over the other
free amplitudes. The free background has one common amplitude across
scale and redshift. Solid and dashed curves use''')
    text=replace_once(text,'''fixed $t_q=10^4$ yr, with gas fixed. Columns, component colors,
conditional and joint rows, gray shading, and interpolation follow''',r'''fixed $t_q=10^4$ yr. Top: each helium component is measured with the
other helium amplitude fixed at one (the blue curve fixes the two-halo
amplitude; the orange curve fixes the one-halo amplitude). Middle: both
helium amplitudes are fitted simultaneously, and each component's SNR
marginalizes over the other. The ordinary-gas background is fixed in
both rows. Bottom: the background amplitude is also fitted, and each
helium SNR marginalizes over both other amplitudes. Columns, component
colors, gray shading, and interpolation follow''')
    text=text.replace('figures/SNR_helium_halo_components.pdf','figures/SNR_components_three_rows_lifetime.pdf')
    text=text.replace('figures/SNR_helium_halo_components_history.pdf','figures/SNR_components_three_rows_history.pdf')
    text=replace_once(text,r'is fitted (Table~\ref{tab:gas_fisher}).',r'is fitted (Fig.~\ref{fig:gas_twohalo_retained}).')
    text=replace_once(text, 'Across both scans, freeing the single background amplitude reduces\nthe SNR by less than', 'Across both scans, freeing the single background amplitude reduces\nthe combined helium SNR by less than')
    assert 'tab:gas_fisher' not in text
    return text
