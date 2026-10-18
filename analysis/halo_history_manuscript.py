"""Add the fixed-lifetime history companions to the component projections."""
import json

from analysis.snr_grid import ROOT, digest
from analysis.halo_component_manuscript import replace_once


FIGURE_MANIFEST = ROOT / 'output/halo_component_snr/history_figure_manifest.json'


def verify_history_figures():
    manifest = json.loads(FIGURE_MANIFEST.read_text())
    assert manifest['complete']
    assert digest(ROOT / manifest['generator']) == manifest['generator_sha256']
    for path, expected in manifest['inputs'].items():
        assert digest(ROOT / path) == expected, path
    report = 'output/halo_component_snr/history_scan_results.json'
    assert manifest['inputs'][report] == digest(ROOT / report)
    for stem in ('SNR_helium_halo_components_history', 'SNR_gas_twohalo_comparison_history'):
        name = stem + '.pdf'
        assert digest(ROOT / 'paper/figures' / name) == manifest['outputs'][name], name


SECTION = r'''\begin{separationchanges}
Figures~\ref{fig:halo_components_history} and \ref{fig:gas_twohalo_history}
show the corresponding history dependence at fixed $t_q=10^4$ yr.
We vary the spectral slope and clumping factor over the six sampled
$(\alpha,\bar C)$ pairs that complete reionization at
$2.5\le z_{\rm end}\le3.0$:
$(2,2)$, $(2,3)$, $(2,4)$, $(2,5)$, $(2.3,1)$, and $(2.3,2)$.
For the adopted luminosity function, this completion criterion depends
on $\alpha$ and $\bar C$, independently of $t_q$ and $M_e$;
the latter parameters change the bubble population.
The solid curves retain the reference $\alpha=2.3$, $\bar C=2$;
the bands span these histories at each host mass.
Each model has its own bubble spectra, kSZ coefficient, and Fisher fit.
Thus the bands show how template sensitivity changes with the assumed
history, rather than uncertainties obtained by fitting $\alpha$ or $\bar C$.
At $M_e=10^{12}M_\odot$, the reference history maximizes the known-gas
combined bubble SNR within this sampled set for all three surveys, but other histories
give higher SNRs when both gas amplitudes are free. The relative
detectability of these histories therefore depends on the gas treatment.
\end{separationchanges}

\begin{figure}[htbp]
\centering
\includegraphics[width=\linewidth]{figures/SNR_helium_halo_components_history.pdf}
\caption{\seprev{History dependence of the separate helium-bubble SNRs
at fixed $t_q=10^4$ yr, with ordinary gas fixed. Columns show
MegaMapper/CMB-HD, VRO/ASO, and MegaMapper/ASO; ASO uses goal sensitivity.
Blue and orange denote the one- and two-halo bubble terms.
The upper row fixes the other bubble amplitude; the lower row
marginalizes over it in a joint two-amplitude fit, as in
Fig.~\ref{fig:halo_components}. Solid curves use $\alpha=2.3$, $\bar C=2$.
Colored bands span the six $(\alpha,\bar C)$ pairs listed in the text,
all satisfying $2.5\le z_{\rm end}\le3.0$; they are sampled model ranges,
not statistical confidence intervals. Gray shading marks
$10^{12}\le M_e/M_\odot\le10^{13}$. Lines connect the seven sampled
host masses linearly in $\log_{10}M_e$; the rows share axes within each
column. The mode range and foreground, photo-$z$, and redshift-space
covariance follow Fig.~\ref{fig:halo_components}, with the kSZ coefficient
updated for each model. The history is held fixed within each amplitude fit.}}
\label{fig:halo_components_history}
\end{figure}

\begin{figure}[htbp]
\centering
\includegraphics[width=\linewidth]{figures/SNR_gas_twohalo_comparison_history.pdf}
\caption{\seprev{History dependence of the combined helium-bubble SNR
at fixed $t_q=10^4$ yr under the three gas assumptions of
Fig.~\ref{fig:gas_twohalo_retained}. Columns show MegaMapper/CMB-HD,
VRO/ASO, and MegaMapper/ASO; ASO uses goal sensitivity.
From top to bottom: gas fixed; six free gas one-halo amplitudes with
gas two-halo fixed; and 12 free amplitudes allowing both gas terms
to vary independently in six $\Delta z=0.5$ bins.
Each panel fits one common amplitude multiplying the sum of the bubble terms.
Solid curves use $\alpha=2.3$, $\bar C=2$; colored bands span the same
six histories as Fig.~\ref{fig:halo_components_history}, with
$2.5\le z_{\rm end}\le3.0$. Gray shading, interpolation, mode range,
and covariance match that figure. Each column shares axes across its
three rows. Every model has its own Fisher fit with its physical
history fixed; the bands are model ranges, not confidence intervals.}}
\label{fig:gas_twohalo_history}
\end{figure}

'''


def adopt_halo_histories(text):
    from analysis.halo_history_scan import verified_history_report
    report = verified_history_report()
    assert len(report['results']) == 42
    assert all(row['log10_tq_yr'] == 4 for row in report['results'])
    verify_history_figures()
    anchor = '\\begin{separationchanges}\nFor comparison, Table~\\ref{tab:total_snr}'
    text = replace_once(text, anchor, SECTION + anchor)
    text = replace_once(text,
        'the lifetime and host-mass scans. The latter allows independent one- and two-halo',
        'the lifetime, host-mass, and history scans. The latter allows independent one- and two-halo')
    text = replace_once(text,
        'gas amplitudes in six $\\Delta z=0.5$ bins; the middle row of\n'
        r'Fig.~\ref{fig:SNR} additionally isolates gas one-halo freedom.',
        'gas amplitudes in six $\\Delta z=0.5$ bins; the middle rows of\n'
        r'Figs.~\ref{fig:SNR} and \ref{fig:gas_twohalo_history} isolate gas one-halo freedom.')
    text = replace_once(text,
        'The bottom row of Fig.~\\ref{fig:SNR}\n'
        'gives the conservative bubble-separation test of',
        'The bottom rows of Figs.~\\ref{fig:SNR} and \\ref{fig:gas_twohalo_history}\n'
        'give the conservative bubble-separation test of')
    text = replace_once(text,
        'Across the sampled mass grid, the conditional two-halo SNR is larger',
        'In the lifetime scan at $\\alpha=2.3$, $\\bar C=2$, the conditional\n'
        'two-halo SNR is larger')
    text = replace_once(text,
        'The penalty depends strongly on host mass: at the sampled thresholds',
        'In this lifetime scan at $\\alpha=2.3$, $\\bar C=2$, the penalty\n'
        'depends strongly on host mass: at the sampled thresholds')
    text = replace_once(text,
        'The forecasts with both gas amplitudes free appear in the bottom row of\n'
        r'Fig.~\ref{fig:SNR}; a large total SNR',
        'The forecasts with both gas amplitudes free appear in the bottom rows of\n'
        r'Figs.~\ref{fig:SNR} and \ref{fig:gas_twohalo_history}; a large total SNR')
    text = replace_once(text,
        'Figure~\\ref{fig:SNR} extends the known-gas and binned-gas comparison\n'
        'across the lifetime and host-mass scans, recomputing',
        'Figures~\\ref{fig:SNR} and \\ref{fig:gas_twohalo_history} extend the\n'
        'known-gas and binned-gas comparison across the lifetime, host-mass,\n'
        'and history scans, recomputing')
    return text
