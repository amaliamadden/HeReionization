"""Add verified halo-component forecasts and their physical interpretation.

Applied after the model-scan manuscript transformation. Numerical entries
are read from the current foreground/photo-z/RSD halo-component report.
"""
import json

from analysis.snr_grid import ROOT, digest, source_provenance


REPORT = ROOT / 'output/halo_component_snr/results.json'
FIGURE_MANIFEST = REPORT.parent / 'figure_manifest.json'


def verified_report():
    report = json.loads(REPORT.read_text())
    assert report['complete'] and report['source_sha256'] == source_provenance()
    assert report['rsd']['enabled']
    for field in ('input_sha256', 'analysis_sha256'):
        for path, expected in report[field].items():
            assert digest(ROOT / path) == expected, path
    for name, expected in report['files'].items():
        assert digest(REPORT.parent / name) == expected, name
    return report


def verify_figures():
    manifest = json.loads(FIGURE_MANIFEST.read_text())
    assert manifest['complete']
    assert digest(ROOT / manifest['generator']) == manifest['generator_sha256']
    for path, expected in manifest['inputs'].items():
        assert digest(ROOT / path) == expected, path
    scan_path = 'output/halo_component_snr/scan_results.json'
    assert manifest['inputs'][scan_path] == digest(ROOT / scan_path)
    for name in ('SNR_helium_halo_components.pdf', 'SNR_gas_twohalo_comparison.pdf'):
        assert digest(ROOT / 'paper/figures' / name) == manifest['outputs'][name], name


SECTION = r'''\begingroup
\clubpenalty=10000
\widowpenalty=10000
\subsection{Separate halo contributions and mean ionization}
\label{sec:halo_components}

\begin{separationchanges}
To distinguish the two bubble contributions, we write
$R_i=R_i^{\rm 1h}+R_i^{\rm 2h}$ and replace $A_{\rm He}R_i$ in
Eq.~\ref{eq:fisher_gas_model} by
$A_{\rm 1h}R_i^{\rm 1h}+A_{\rm 2h}R_i^{\rm 2h}$.
Each amplitude has fiducial value one and is shared across wavenumber
and redshift. Figure~\ref{fig:halo_components} follows the host-mass
and lifetime dependence of both components, holding ordinary gas fixed.
It gives two measures of sensitivity: the conditional SNR fixes the
other bubble amplitude, whereas the joint SNR marginalizes over it.
For the corresponding two-parameter Fisher matrix of
Eq.~\ref{eq:fisher_gas_matrix}, these are $\sqrt{F_{hh}}$ and
$1/\sqrt{(F^{-1})_{hh}}$, respectively, with $h\in\{\mathrm{1h},\mathrm{2h}\}$.
We recompute the component templates and Fisher fits at every sampled
model, retaining its own kSZ coefficient. The physical parameters
and ionization history are held fixed within each amplitude fit.
For the optimistic benchmark, $t_q=10^4$ yr and
$M_e=10^{12}M_\odot$ at $\alpha=2.3$, $\bar C=2$, the one-halo
bubble contribution dominates: for MegaMapper/CMB-HD the conditional
one- and two-halo SNRs are $@@MM_ONE_COND@@$ and $@@MM_TWO_COND@@$,
and the joint values are $@@MM_ONE_JOINT@@$ and $@@MM_TWO_JOINT@@$.
Across the sampled mass grid, the conditional two-halo SNR is larger
at $M_e\le10^{11}M_\odot$, while the one-halo SNR is larger at
$M_e\ge5\times10^{11}M_\odot$, for all five lifetimes and three surveys.
The two templates are correlated, so their
conditional SNRs cannot be added in quadrature: tying their amplitudes
gives ${\rm SNR}^2=F_{\rm 1h,1h}+2F_{\rm 1h,2h}+F_{\rm 2h,2h}$.
\end{separationchanges}

\begin{figure}[htbp]
\centering
\includegraphics[width=\linewidth]{figures/SNR_helium_halo_components.pdf}
\caption{\seprev{Separate helium-bubble SNRs versus minimum quasar host
mass for MegaMapper/CMB-HD, VRO/ASO, and MegaMapper/ASO
(columns), with ordinary gas fixed and $\alpha=2.3$, $\bar C=2$.
ASO uses goal sensitivity.
Blue and orange show the bubble one- and two-halo components.
The upper row fixes the other bubble amplitude (conditional SNR);
the lower row marginalizes over it in a joint two-amplitude fit.
Solid and dashed curves show $t_q=10^4$ and $10^6$ yr; colored bands
span five sampled lifetimes from $10^4$ to $10^8$ yr, not statistical
confidence intervals. Gray shading marks
$10^{12}\le M_e/M_\odot\le10^{13}$. Lines connect computed samples
linearly in $\log_{10}M_e$; the two rows share axes within each column.
Each model has its own component Fisher fit over $2\le z\le5$ and
$0.01\le k_S\le3\,{\rm Mpc}^{-1}$ with the foreground, photo-$z$,
and redshift-space covariance of Eq.~\ref{eq:photoz_weight}.
These are fixed-history template forecasts, not mean-ionization constraints.}}
\label{fig:halo_components}
\end{figure}

\begin{separationchanges}
The ordinary-density two-halo contribution, proportional to $P_{\rm lin}$,
acquires a mean-ionization dependence through the kSZ normalization
$K_T\propto\bxtot e^{-\tau}$ \cite{Hotinli:2022jna}.
Allowing its amplitude to vary freely with redshift can therefore absorb
information about the mean ionization history.
Treating this amplitude solely as a nuisance is therefore conservative
with respect to the information potentially available from helium
reionization. Our independent-gas-amplitude forecasts test separation
of a specified bubble template within the adopted gas family; they
do not quantify all of the helium-reionization information.

We isolate the effect of this nuisance choice across the same lifetime
and host-mass models in Fig.~\ref{fig:gas_twohalo_retained}.
The intermediate case varies
only the ordinary-gas one-halo amplitude in each of six
$\Delta z=0.5$ bins, retaining the fiducial gas two-halo amplitude.
At the optimistic benchmark, the MegaMapper/ASO goal combined bubble SNR changes from
$@@ASO_FIXED@@$ with known gas to $@@ASO_ONE@@$ with only gas one-halo
freedom, compared with $@@ASO_SPLIT@@$ when both gas amplitudes are free.
Most of the reduction for this benchmark thus comes from gas two-halo
freedom. This comparison quantifies bubble-template degeneracy at fixed history.
The penalty depends strongly on host mass: at the sampled thresholds
$M_e\ge5\times10^{12}M_\odot$, freeing both gas amplitudes reduces
the combined SNR by less than $2\%$ for every sampled lifetime and survey.

Retaining the gas two-halo amplitude assumes its normalization is
calibrated. A forecast of the mean ionization history would instead
vary the full observable $K_T(z)P_{ge}(k,z)$, including the change in
the mean electron density and the bubble contributions, while treating
uncertainties in gas, galaxy bias, and velocity normalization with
explicit nuisance parameters or priors. We leave that joint physical
forecast to future work; the component and gas comparisons here keep
the history, covariance, and velocity normalization fixed.
\end{separationchanges}

\begin{figure}[htbp]
\centering
\includegraphics[width=\linewidth]{figures/SNR_gas_twohalo_comparison.pdf}
\caption{\seprev{Combined helium-bubble SNR versus minimum quasar host
mass under three ordinary-gas assumptions. Columns show
MegaMapper/CMB-HD, VRO/ASO, and MegaMapper/ASO; ASO uses goal sensitivity.
From top to bottom: gas fixed; six free gas one-halo amplitudes with
gas two-halo fixed; and 12 free amplitudes, allowing both gas terms
to vary independently in six $\Delta z=0.5$ bins. Every panel fits
one common amplitude multiplying the sum of the two bubble terms.
Solid and dashed curves show $t_q=10^4$ and $10^6$ yr at
$\alpha=2.3$, $\bar C=2$; colored bands span the five sampled
lifetimes $10^4$--$10^8$ yr. Gray shading, interpolation, mode range,
and covariance match Fig.~\ref{fig:halo_components}. Each column
shares the same axes across its three rows, and every model point
uses its own Fisher fit. Bands are sampled model ranges, not
confidence intervals; these fits keep the physical history fixed.}}
\label{fig:gas_twohalo_retained}
\label{fig:SNR}
\end{figure}

'''


def replace_once(text, old, new):
    assert text.count(old) == 1, old[:100]
    return text.replace(old, new, 1)


def adopt_halo_components(text):
    report = verified_report()
    from analysis.halo_component_scan import verified_scan_report
    verified_scan_report()
    verify_figures()
    values = {}
    for short, scenario in [('FIXED', 'fixed'), ('ONE', 'binned_one'), ('SPLIT', 'binned_split')]:
        values[f'ASO_{short}'] = f"{report['cases']['mm_aso']['helium'][scenario]['tied_amplitude_snr']:.2f}"
    for mode, label in [('conditional_snr', 'COND'), ('joint_snr', 'JOINT')]:
        for component, short in [('one', 'ONE'), ('two', 'TWO')]:
            values[f'MM_{short}_{label}'] = f"{report['cases']['mm_hd']['helium']['fixed'][mode][component]:.2f}"
    section = SECTION
    for key, value in values.items():
        section = section.replace('@@' + key + '@@', value)
    assert '@@' not in section
    # The expanded three-row gas comparison includes the original lifetime
    # figure's two gas assumptions, so keep one copy of those projections.
    graphic = text.index(r'\includegraphics[width=\linewidth]{figures/SNR_lifetime_gas_comparison.pdf}')
    start = text.rfind(r'\begin{figure}', 0, graphic)
    end = text.index(r'\end{figure}', graphic) + len(r'\end{figure}')
    assert start >= 0 and r'\label{fig:SNR}' in text[start:end]
    text = text[:start] + text[end:]
    # Omit the history comparison and its figure-specific model choices.
    # The preceding paragraph retains the motivation for the plotted
    # alpha=2.3, C=2 benchmark used by the lifetime and host-mass scans.
    graphic = text.index(r'\includegraphics[width=\linewidth]{figures/SNR_history_gas_comparison.pdf}')
    start = text.rfind(r'\begin{figure}', 0, graphic)
    end = text.index(r'\end{figure}', graphic) + len(r'\end{figure}')
    assert start >= 0 and r'\label{fig:snr_history}' in text[start:end]
    narrative = text.index(r'\begin{separationchanges}', end)
    assert not text[end:narrative].strip()
    assert text[narrative:].startswith(
        '\\begin{separationchanges}\nFigure~\\ref{fig:snr_history} compares histories')
    end = text.index(r'\end{separationchanges}', narrative) + len(r'\end{separationchanges}')
    text = text[:start] + text[end:]
    text = replace_once(text,
        r'The large-scale power spectrum $P_{gv}(k_L)$ was previously proposed for constraining the global ionization fraction',
        r'The redshift-dependent normalization of the reconstructed velocity--galaxy correlation was previously proposed for constraining the global ionization fraction')
    anchor = r'\subsection{Helium detectability across quasar models}'
    text = replace_once(text, anchor, section + anchor)
    text = replace_once(text,
        r'it is not a forecast of a quasar lifetime or host-mass uncertainty.',
        r'it is not a forecast of a quasar lifetime, host-mass, or mean-ionization uncertainty. '
        r'Section~\ref{sec:halo_components} separates the bubble one- and two-halo '
        r'SNRs and examines the role of the gas two-halo amplitude.')
    text = replace_once(text,
        'lifetime, host mass, or reionization history.\n\\end{separationchanges}',
        'lifetime, host mass, or reionization history.\n'
        r'The bottom row of Fig.~\ref{fig:SNR}' '\n'
        r'gives the conservative bubble-separation test of' '\n'
        r'Sec.~\ref{sec:halo_components}, with the ordinary-density two-halo' '\n'
        r'amplitude treated as a nuisance.' '\n\\end{separationchanges}')
    text = replace_once(text,
        r'We compare two assumptions about the ordinary-gas contribution throughout',
        r'We compare the known-gas and fully gas-marginalized assumptions throughout')
    text = replace_once(text,
        'the quasar-model scans: a known gas spectrum and independent one- and\n'
        'two-halo gas amplitudes in six $\\Delta z=0.5$ bins. Both forecasts measure',
        'the lifetime and host-mass scans. The latter allows independent one- and two-halo\n'
        'gas amplitudes in six $\\Delta z=0.5$ bins; the middle row of\n'
        'Fig.~\\ref{fig:SNR} additionally isolates gas one-halo freedom.\n'
        'These forecasts measure')
    text = replace_once(text,
        'the lower panels are\ncomputed independently at every model point.',
        'the marginalized panels are\ncomputed independently at every model point.')
    # Keep the lifetime interpretation from starting with a lone line below
    # the expanded figure and the scan-definition paragraph.
    text = replace_once(text,
        '\\begin{separationchanges}\nFigure~\\ref{fig:SNR} separates the lifetime dependence',
        '\\pagebreak[4]\n\\begin{separationchanges}\n'
        'Figure~\\ref{fig:SNR} separates the lifetime dependence')
    text = replace_once(text,
        'the known-gas\nand marginalized SNRs are',
        'the top- and bottom-row\nSNRs are')
    text = replace_once(text,
        'after gas marginalization the factors are',
        'after marginalizing both gas amplitudes in six redshift bins the factors are')
    text = replace_once(text,
        'Gas-marginalized helium SNRs appear in the lower rows of\n'
        r'Figs.~\ref{fig:SNR} and \ref{fig:snr_history}; a large total SNR',
        'The forecasts with both gas amplitudes free appear in the bottom row of\n'
        r'Fig.~\ref{fig:SNR}; a large total SNR')
    text = replace_once(text,
        'These are conditional helium-amplitude forecasts with fixed\n'
        'gas-profile and reionization-template shapes.',
        'These helium-amplitude forecasts hold the gas-profile and\n'
        'reionization-template shapes fixed.')
    text = replace_once(text,
        'Figures~\\ref{fig:SNR} and\n'
        '\\ref{fig:snr_history} extend the known-gas and binned-gas comparison\n'
        'across the lifetime, host-mass, and allowed-history scans, recomputing',
        'Figure~\\ref{fig:SNR} extends the known-gas and binned-gas comparison\n'
        'across the lifetime and host-mass scans, recomputing')
    text = replace_once(text,
        r'This calculation retains the fiducial shapes of both gas terms and does not marginalize over the physical quasar parameters.',
        r'This calculation retains the fiducial shapes of both gas terms and does not marginalize over the physical quasar parameters. '
        r'It tests the specified bubble signal; the separate halo contributions and '
        r'the mean-ionization information associated with the ordinary-density '
        r'term are discussed in Sec.~\ref{sec:halo_components}.')
    text = replace_once(text,
        r'We predict a helium-reionization contribution to the small-scale galaxy--electron power spectrum, $P_{ge}$, which can be probed through kSZ tomography with upcoming galaxy surveys and CMB experiments. Its detectability depends on quasar properties and on the separation of reionization from ordinary gas. We first examine the observational constraints on the quasar parameters, then discuss the gas contribution.',
        r'We predict a helium-reionization contribution to the small-scale galaxy--electron power spectrum, $P_{ge}$, which can be probed through kSZ tomography with upcoming galaxy surveys and CMB experiments. A crucial point of discussion is how sensitively our forecasts depend on quasar parameters and how realistic our adopted parameter choices are:')
    anchor = r'\section{Acknowledgements}'
    discussion = r'''\seprev{The component forecasts also clarify the distinction between
bubble structure and mean ionization. Figure~\ref{fig:halo_components} shows that the one-halo
bubble term dominates our optimistic benchmark. Retaining the
ordinary-gas two-halo amplitude while marginalizing only gas one-halo
preserves most of its combined bubble SNR
(Fig.~\ref{fig:gas_twohalo_retained}). An arbitrary density amplitude
proportional to $P_{\rm lin}$ can also absorb a response to the mean
electron fraction, so the fully marginalized bubble forecast should
not be interpreted as the total sensitivity to helium reionization.
Jointly exploiting its mean history and spatial structure requires
varying the full kSZ normalization and spectra with the physical
history and accounting for their shared calibration uncertainties.}
\par\endgroup

'''
    text = replace_once(text, anchor, discussion + anchor)
    assert 'fig:snr_history' not in text
    assert 'figures/SNR_history_gas_comparison.pdf' not in text
    return text
