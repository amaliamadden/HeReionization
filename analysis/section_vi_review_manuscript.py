"""Restrained flow and wording pass, confined to the Forecasts section."""
from analysis.fisher_review_manuscript import replace_once
from analysis.forecast_structure_manuscript import _float


def review_section_vi(text):
    start = text.index(r'\section{Forecasts}')
    end = text.index(r'\section{Discussion}', start)
    section = text[start:end]
    section = replace_once(section, '''We adopt ASO goal for the VRO figures and also consider MegaMapper
paired with ASO goal.''', '''Our main comparisons use VRO/ASO goal, MegaMapper/CMB-HD, and
MegaMapper/ASO goal; the benchmark table also includes VRO/SO and
VRO/ASO baseline.''')
    # Keep the foreground sensitivity result with the benchmark results.
    first = section.index('For the optimistic benchmark in Sec.')
    last = section.index('results.', first) + len('results.')
    foreground = section[first:last]
    section = section[:first].rstrip() + '\n' + section[last:]
    foreground = foreground.replace(r'For the optimistic benchmark in Sec.~\ref{sec:gas_fisher}, omitting',
                                    'For comparison, omitting')
    foreground = foreground.replace('\nTable~\\ref{tab:gas_fisher} gives the foreground-inclusive results.', '')
    section = replace_once(section, '''The complete-selection assumption omits detection and color-selection
losses and contamination.''', '''The complete-selection assumption omits detection and color-selection
losses; we also neglect contamination.''')
    section = replace_once(section, '''This construction describes one fixed UV magnitude threshold; it does not
interpolate densities from different dropout selections.

''', '')
    section = replace_once(section, r'''Other parameters and averaging match Fig.~\ref{fig:Pge_grid}.''',
                           r'''Other parameters match Fig.~\ref{fig:Pge_grid}; averages use the
inverse-variance weights of Sec.~\ref{sec:exp_params}.''')
    section = replace_once(section, r'''We integrate over $2\le z\le5$ without first averaging the spectra
over redshift. We impose no external priors on the fitted amplitudes.''', r'''We integrate over $2\le z\le5$ and $0.01\le k_S\le3\,{\rm Mpc}^{-1}$
without first averaging the spectra over redshift. We impose no external
priors or positivity bounds on the fitted amplitudes.''')
    section = replace_once(section, r'''multiplies $R_i$. This restricted fit has two free parameters,
$(A_{\rm He},A_{\rm bg})$. Its helium SNR is $1/\sigma(A_{\rm He})$
after marginalizing over $A_{\rm bg}$: only the part of the helium
template that cannot be absorbed by rescaling the background contributes
\cite{TaylorKitching2010}.

The first two rows compare this fit with $A_{\rm bg}=1$, the
known-background case. For the optimistic
benchmark, marginalizing over the background leaves the helium SNRs''', r'''multiplies $R_i$. We either fix $A_{\rm bg}=1$ (the known-background
case) or fit $(A_{\rm He},A_{\rm bg})$ jointly. In the latter case,
the helium SNR is $1/\sigma(A_{\rm He})$ after marginalizing over
$A_{\rm bg}$: only the part of the helium template that cannot be
absorbed by rescaling the background contributes \cite{TaylorKitching2010}.

For the optimistic benchmark, marginalizing over the background leaves the helium SNRs''')
    section = replace_once(section, '''the total cross-power alone would not establish helium separation.
''', '''the total cross-power alone would not establish helium separation.

''' + foreground + '\n')
    section = replace_once(section, r'''With all three amplitudes free, each bubble SNR in the last two rows of
Table~\ref{tab:gas_fisher} marginalizes over the other bubble amplitude
and the common background amplitude.
The one-halo bubble term dominates this optimistic benchmark.''', r'''When the two helium amplitudes vary independently along with the
background, the one-halo bubble term remains more detectable than the
two-halo term (the last two rows of Table~\ref{tab:gas_fisher}).''')
    section = replace_once(section, r'''$\bx_{\rm He}\ll1$ (Sec.~\ref{sec:halo_model}); it is sourced by the mean
ionization, weighted by the bubble bias, and vanishes at completion.''', r'''$\bx_{\rm He}\ll1$ (Sec.~\ref{sec:halo_model}). It describes correlated
ionization fluctuations, whose amplitude depends on the mean ionized
fraction and bubble bias, and vanishes at completion.''')
    # Move the component scans and their definitions into the model-scan subsection.
    first = section.index(r'Figures~\ref{fig:halo_components} and \ref{fig:halo_components_history}')
    last = section.index(r'\end{separationchanges}', first)
    scan_method = section[first:last]
    section = section[:first].rstrip() + '\n' + section[last:]
    figure = _float(section, 'figure', 'fig:halo_components')
    section = replace_once(section, figure + '\n\n', '')
    anchor = '\\label{sec:snr}\n\n'
    section = replace_once(section, anchor, anchor + r'''\begin{separationchanges}
We now vary the physical quasar model, retaining its predicted shapes
and history within each amplitude fit. ''' + scan_method + r'''\end{separationchanges}

''' + figure + '\n\n')
    section = replace_once(section, r'''Figure~\ref{fig:gas_twohalo_retained} tests helium--background separation
across the lifetime and host-mass scan, fitting one combined helium
amplitude and one background amplitude for each model.''', r'''Figure~\ref{fig:gas_twohalo_retained} gives the corresponding combined
helium SNR across the lifetime and host-mass scan, comparing a fixed
background with one free background amplitude.''')
    section = replace_once(section, '''Each point uses its own templates and kSZ coefficient, with the
physical parameters held fixed within each amplitude fit.''', '''Each point uses its own templates and kSZ coefficient.''')
    section = section.replace('\n\n\\end{separationchanges}\n\n\\begin{separationchanges}\nThe full kSZ', '\n\nThe full kSZ')
    # Keep related results and their interpretation in developed paragraphs.
    section = replace_once(section,
        r'two-halo term (the last two rows of Table~\ref{tab:gas_fisher}).' + '\n\nThe one-halo term',
        r'two-halo term (the last two rows of Table~\ref{tab:gas_fisher}).' + '\nThe one-halo term')
    first = section.index('For comparison, omitting')
    last = section.index('holding the redshift responses fixed and fitting one background amplitude.', first)
    last += len('holding the redshift responses fixed and fitting one background amplitude.')
    comparison = section[first:last]
    section = section[:first] + section[last:]
    section = replace_once(section,
        'The adopted helium signal therefore cannot be closely reproduced by a',
        comparison + '\nThe adopted helium signal therefore cannot be closely reproduced by a')
    section = replace_once(section,
        'The temperature noise power spectrum is given by\n\n',
        'The temperature noise power spectrum is given by\n')
    section = replace_once(section,
        r'\theta^2_{\rm FWHM}}{8\ln2}\right]\,, \end{equation}' + '\n\nwhere',
        r'\theta^2_{\rm FWHM}}{8\ln2}\right]\,, \end{equation}' + '\nwhere')
    section = replace_once(section,
        'For the optimistic benchmark, marginalizing over the background leaves the helium SNRs\nnearly unchanged, at',
        'For the optimistic benchmark, marginalizing over the background leaves the helium SNRs\n'
        'nearly unchanged relative to holding the ordinary-gas background fixed\n'
        r'at its fiducial value (Table~\ref{tab:gas_fisher}). The marginalized SNRs are')
    section = merge_forecast_results(section)
    return text[:start] + section + text[end:]


def component_comparison_table():
    """Match Figure 9's fixed-background fits and retain the full fit."""
    import json
    import numpy as np
    from analysis.bubble_background_forecast import verified_report, ROOT
    report = verified_report()
    foreground = json.loads((ROOT/'output/aso_foregrounds/results.json').read_text())
    cases = ['vro_so', 'vro_aso_baseline', 'vro_aso', 'mm_hd', 'mm_aso']
    rows = [r'\multicolumn{8}{l}{\textbf{One shared helium amplitude (1h + 2h)}} \\']
    for label, scenario in [('Fixed', 'fixed'), ('Free', 'shared_total')]:
        values = [foreground['cases'][c]['forecasts'][scenario]['snr'] for c in cases]
        rows.append(' & '.join(['1h + 2h', 'Tied', label, *[f'{v:.1f}' for v in values]]) + r' \\')
    rows += [r'\midrule', r'\multicolumn{8}{l}{\textbf{Separate helium 1h and 2h amplitudes}} \\']
    for other, bg in [('Fixed', 'Fixed'), ('Free', 'Fixed'), ('Free', 'Free')]:
        for h, component, name in [(0, 'one', '1h'), (1, 'two', '2h')]:
            values = []
            for c in cases:
                result = report['cases'][c]
                fisher = np.array(result['free_background']['fisher'])
                if other == 'Fixed':
                    value = np.sqrt(fisher[h,h])
                elif bg == 'Fixed':
                    value = 1/np.sqrt(np.linalg.inv(fisher[:2,:2])[h,h])
                    np.testing.assert_allclose(value, result['fixed_background']['joint_snr'][component], rtol=1e-10)
                else:
                    value = 1/np.sqrt(np.linalg.inv(fisher)[h,h])
                    np.testing.assert_allclose(value, result['free_background']['joint_snr'][component], rtol=1e-10)
                values.append(value)
            rows.append(' & '.join([name, other, bg, *[f'{v:.1f}' for v in values]]) + r' \\')
        rows.append(r'\addlinespace[2pt]')
    return r'''\begin{table}[htbp]
\centering
\color{separationrevision}
\setlength{\tabcolsep}{4pt}
\renewcommand{\arraystretch}{1.12}
\begin{tabular}{lllrrrrr}
\toprule
 & & & \multicolumn{3}{c}{VRO} & \multicolumn{2}{c}{MegaMapper} \\
\cmidrule(lr){4-6}\cmidrule(lr){7-8}
Helium signal & \shortstack{Other helium\\amplitude} & Background & SO & ASO baseline & ASO goal & CMB-HD & ASO goal \\
\midrule
''' + '\n'.join(rows) + r'''
\bottomrule
\end{tabular}
\caption{\seprev{Helium-reionization SNRs for the optimistic benchmark
of Fig.~\ref{fig:Pge_grid}, using Eq.~\ref{eq:fisher_gas_model}.
The upper block ties the helium amplitudes, so one amplitude scales
$R^{\rm 1h}+R^{\rm 2h}$. In the lower block, each row fits the indicated
helium component; the next two columns specify whether the other helium
amplitude and the ordinary-gas background amplitude are fixed at one
or free. The first four rows of this block give the conditional and joint
fits shown in Fig.~\ref{fig:halo_components}, with the background fixed.
The last two rows fit all three amplitudes simultaneously.
Each SNR marginalizes over all other free amplitudes. Fits cover
$2\le z\le5$ and $0.01\le k_S\le3\,{\rm Mpc}^{-1}$ with the
assumptions of Sec.~\ref{sec:exp_params}.}}
\label{tab:gas_fisher}
\end{table}'''


def merge_forecast_results(section):
    section = replace_once(section, _float(section, 'table', 'tab:gas_fisher'), component_comparison_table())
    section = replace_once(section,
        r'\subsection{Separating helium reionization from ordinary gas}' + '\n' + r'\label{sec:gas_fisher}',
        r'\subsection{Helium detectability and separation from ordinary gas}' + '\n' + r'\label{sec:gas_fisher}' + '\n' + r'\label{sec:snr}')
    section = replace_once(section, r'''\Needspace{6\baselineskip}
\subsection{Helium detectability across quasar models}
\label{sec:snr}

''', '')
    # End with the scope of the template forecasts, after benchmark and scans.
    start = section.index(r'\begin{separationchanges}' + '\nThe full kSZ observable')
    end = section.index(r'\end{separationchanges}', start) + len(r'\end{separationchanges}')
    mean = section[start:end]
    section = section[:start] + section[end:]
    section = section.rstrip() + '\n\n' + mean + '\n\n'
    section = replace_once(section,
        r'two-halo term (the last two rows of Table~\ref{tab:gas_fisher}).',
        r'''two-halo term (the last two rows of Table~\ref{tab:gas_fisher}).
The fixed-background rows also show the effect of fixing or marginalizing
over the other helium amplitude, matching the conditional and joint
forecasts of Fig.~\ref{fig:halo_components}.''')
    return section
