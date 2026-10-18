"""Consolidate the Fisher draft's forecasts without changing their inputs."""
import re

from analysis.fisher_review_manuscript import replace_once


def _float(text, kind, label):
    """Return the complete figure/table containing an observed label."""
    anchor = text.index(r'\label{' + label + '}')
    start = text.rindex(r'\begin{' + kind + '}', 0, anchor)
    end = text.index(r'\end{' + kind + '}', anchor) + len(r'\end{' + kind + '}')
    return text[start:end]


def consolidate_forecasts(text):
    text = replace_once(text, r'\subsection{Experiment Parameters}',
                        r'\subsection{Survey specifications and forecast assumptions}')

    # Give the spectra and Fisher calculation a common scientific purpose.
    start = text.index(r'  \subsection{Galaxy-Electron power spectrum $P_{ge}$}')
    end = text.index(r'\begin{separationchanges}', text.index(r'\label{sec:gas_fisher}', start))
    old_intro = text[start:end]
    spectra = _float(old_intro, 'figure', 'fig:Pge_grid')
    aso = _float(old_intro, 'figure', 'fig:mm_aso_pge')
    aso_panels = re.findall(r'\\begin\{subfigure\}.*?\\end\{subfigure\}', aso, re.S)
    assert len(aso_panels) == 2
    spectra = spectra.replace('  % Row 1: CMBSO\n', '').replace('  % Row 2: CMBHD\n', '')
    caption = spectra.index(r'  \caption{')
    spectra = spectra[:caption] + '\n'.join(aso_panels) + r'''

\caption{\seprev{One- and two-halo contributions to $P_{ge}$ for the
optimistic benchmark, $\alpha=2.3$, $\bar C=2$, $t_q=10^4$ yr, and
$M_e=10^{12}M_\odot$, averaged over $3.1<z<4.1$.
Rows show VRO/ASO goal, MegaMapper/CMB-HD, and MegaMapper/ASO goal.
Left: reionization alone. Right: gas plus reionization (solid) and gas
alone (dashed), using the gas templates of App.~\ref{App:pgetot}.
Horizontal bars give band edges; vertical bars give $1\sigma$ forecast
errors from Eq.~\ref{eq:Pge_error}, including the foreground and
redshift responses of Sec.~\ref{sec:exp_params}.}}
\label{fig:Pge_grid}
\end{figure}'''
    redshift = r'''\begin{figure}[htbp]
\centering
\begin{subfigure}{0.45\textwidth}
\includegraphics[width=\linewidth]{figures/pge_z_vro_aso_goal_fg.pdf}
\caption{VRO / ASO goal}
\end{subfigure}
\begin{subfigure}{0.45\textwidth}
\includegraphics[width=\linewidth]{figures/pge_z_mm_hd_fg.pdf}
\caption{MegaMapper / CMB-HD}
\end{subfigure}
\par\medskip
\begin{subfigure}{0.45\textwidth}
\includegraphics[width=\linewidth]{figures/pge_z_mm_aso_goal_fg.pdf}
\caption{MegaMapper / ASO goal}
\end{subfigure}
\caption{\seprev{Redshift dependence of the reionization signal,
averaged over $0.3<k<0.6\,\mathrm{Mpc}^{-1}$ for $\alpha=2.0$ and $2.3$.
Other parameters and averaging match Fig.~\ref{fig:Pge_grid}.
Horizontal bars give the redshift bins $2.1<z<3.1$, $3.1<z<4.1$,
and $4.1<z<5.0$; vertical bars give $1\sigma$ forecast errors.
Epochs after reionization contribute zero signal but retain their
statistical weight.}}
\label{fig:pge_z_sweep}
\end{figure}'''
    intro = r'''\subsection{Separating helium reionization from ordinary gas}
\label{sec:gas_fisher}

\seprev{Figures~\ref{fig:Pge_grid} and \ref{fig:pge_z_sweep} show the
scale and redshift dependence of the reionization signal for our three
main survey combinations. Reionization can enhance or suppress the
cross-power relative to ordinary gas: the oscillating Fourier transforms
of the bubble profiles allow $P_{ge}^{\rm reion}$ to change sign.
A negative contribution reduces the total cross-power without necessarily
making it negative. We assess the distinguishability of this signal by
allowing the ordinary-gas amplitudes to vary.}

'''
    text = text[:start] + intro + spectra + '\n\n' + redshift + '\n\n' + text[end:]
    text = replace_once(text, '''We forecast the amplitude of the helium-reionization contribution while
marginalizing over ordinary-gas amplitudes. Let $R_i(z)$ denote the fiducial''',
                        '''Let $R_i(z)$ denote the fiducial''')
    text = replace_once(text, '''in wavenumber bin $i$. Our model is''', r'''in wavenumber bin $i$. The gas templates use the normalized profile shapes
of Sorini et al.~\cite{Sorini:2024qkh}, weighted by $M/\bar\rho_m$ and
the survey HOD within the halo-mass window of App.~\ref{App:pgetot};
they do not adopt the fitted gas-retention normalization. Our model is''')
    text = replace_once(text, ' Section~\\ref{sec:halo_components} separates the bubble one- and two-halo SNRs and examines the role of the gas two-halo amplitude.', '')
    text = replace_once(text, r'''We retain the survey assumptions of Sec.~\ref{sec:exp_params}, including
the shared redshift-space and photo-$z$ covariance of Eq.~\ref{eq:photoz_weight}.
''', '')
    text = replace_once(text, r'''We use the same wavenumber bins, redshift samples, and quadrature as
the headline forecast over $2\le z\le5$.
The spectra are not averaged over redshift before forming $F$.''',
                        r'''\begin{samepage}
We form $F$ on the forecast grid over $2\le z\le5$, without first
averaging the spectra over redshift.''')
    text = replace_once(text, 'No external gas-amplitude priors or positivity bounds are imposed.',
                        'No external gas-amplitude priors or positivity bounds are imposed.\n'
                        r'\par\end{samepage}')
    text = replace_once(text, r'''These freedoms allow the relative strength
and redshift evolution of the two gas terms to vary.''', '')

    # Merge the overlapping result tables, preserving every reported SNR.
    primary = _float(text, 'table', 'tab:gas_fisher')
    comparison = _float(text, 'table', 'tab:aso_fisher')
    def rows(table):
        return [[part.strip() for part in row.split('&')]
                for row in re.findall(r'^([^\n]+&[^\n]+)\\\\', table, re.M)
                if row.startswith(('Fixed &', 'One shared', 'Separate 1h', 'One amplitude'))]
    main_rows, aso_rows = rows(primary), rows(comparison)
    assert len(main_rows) == len(aso_rows) == 5
    joined = []
    for main, extra in zip(main_rows, aso_rows):
        assert main[:2] == extra[:2] and main[4] == extra[4]
        joined.append(' & '.join(main[:2] + extra[2:5] + [main[2], extra[5]]) + r' \\')
    table = r'''\begin{table}[htbp]
\centering
\color{separationrevision}
\setlength{\tabcolsep}{4pt}
\renewcommand{\arraystretch}{1.12}
\begin{tabular}{lcrrrrr}
\toprule
 & & \multicolumn{3}{c}{VRO} & \multicolumn{2}{c}{MegaMapper} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-7}
Gas-amplitude freedom & $N_{\rm gas}$ & SO & ASO baseline & ASO goal & CMB-HD & ASO goal \\
\midrule
''' + '\n'.join(joined) + r'''
\bottomrule
\end{tabular}
\caption{\seprev{Helium-amplitude Fisher SNR, $1/\sigma(A_{\rm He})$,
for the optimistic benchmark of Fig.~\ref{fig:Pge_grid}, over
$2\le z\le5$ and $0.01\le k_S\le3\,{\rm Mpc}^{-1}$.
$N_{\rm gas}$ counts the free gas amplitudes; all rows also fit $A_{\rm He}$.
Shared amplitudes are common to all redshifts; bin-dependent amplitudes
vary independently in six $\Delta z=0.5$ bins. Gas-template shapes and
the fiducial covariance are fixed, using the survey, foreground, and
redshift assumptions of Sec.~\ref{sec:exp_params}.}}
\label{tab:gas_fisher}
\end{table}'''
    text = replace_once(text, primary, table)
    text = replace_once(text, comparison, '')
    text = text.replace(r'Tables~\ref{tab:gas_fisher} and \ref{tab:aso_fisher}',
                        r'Table~\ref{tab:gas_fisher}')

    start = text.index('Table~\\ref{tab:gas_fisher} gives the results for the optimistic model')
    end = text.index('The chosen redshift freedom', start)
    text = text[:start] + r'''Table~\ref{tab:gas_fisher} compares the optimistic benchmark across
all survey combinations. Freeing both gas amplitudes in six redshift bins
reduces the SNR from $8.66$ to $6.34$ for MegaMapper/CMB-HD,
from $2.32$ to $1.19$ for VRO/ASO goal, and from $5.64$ to $2.96$
for MegaMapper/ASO goal. A single gas amplitude per redshift bin,
or separate one- and two-halo amplitudes shared across redshift,
has a smaller effect. Combining both freedoms lets the gas spectrum's
wavenumber dependence change with redshift and absorb more of the
helium signal. Figure~\ref{fig:gas_fisher} shows how the information
accumulates with the maximum included wavenumber, refitting the nuisance
parameters at each cutoff.

For the same VRO sample, ASO goal improves on SO by about $16\%$
with gas fixed and $32\%$ with both gas amplitudes free in each bin;
ASO baseline gives intermediate sensitivity (Table~\ref{tab:gas_fisher}).

''' + text[end:]
    # The finer-redshift comparison applies to only the original two pairings.
    text = replace_once(text, r'''$\Delta z=0.25$, the SNRs become $6.14$ and $1.09$.''',
                        r'''$\Delta z=0.25$, the MegaMapper/CMB-HD and VRO/ASO goal SNRs
become $6.14$ and $1.09$, respectively.''')

    # Put the foreground comparison beside its covariance prescription.
    start = text.index(r'\subsubsection{Advanced Simons Observatory}')
    end = text.index(r'\end{separationchanges}', start) + len(r'\end{separationchanges}')
    text = text[:start] + text[end:]
    foreground_anchor = 'not a reproduction of official survey noise curves.'
    text = replace_once(text, foreground_anchor, foreground_anchor + r'''

For the optimistic benchmark in Sec.~\ref{sec:gas_fisher}, omitting
the foreground covariance would give known-gas (gas-marginalized) SNRs
of $3.39$ ($1.83$) for VRO/ASO goal and $8.33$ ($4.57$) for
MegaMapper/ASO goal, holding the redshift responses fixed. Here the
marginalized case frees both gas amplitudes in six $\Delta z=0.5$ bins;
Table~\ref{tab:gas_fisher} gives the corresponding foreground-inclusive
results.''')
    text = replace_once(text, r'''Endpoints correspond to Table~\ref{tab:gas_fisher}. VRO includes $\sigma_z=0.03(1+z)$.''',
                        r'''Endpoints correspond to Table~\ref{tab:gas_fisher}.''')

    # Avoid reintroducing the benchmark and fit assumptions in every subsection.
    text = replace_once(text, r'''For the optimistic benchmark, $t_q=10^4$ yr and
$M_e=10^{12}M_\odot$ at $\alpha=2.3$, $\bar C=2$, the one-halo
bubble contribution dominates:''',
                        'For the optimistic benchmark, the one-halo bubble contribution dominates:')
    text = replace_once(text, r'''Our independent-gas-amplitude forecasts test separation
of a specified bubble template within the adopted gas family; they
do not quantify all of the helium-reionization information.''', '')
    text = replace_once(text, 'Treating this amplitude solely as a nuisance is therefore conservative',
                        'Marginalizing this amplitude is conservative')
    text = replace_once(text, r'''Each point in the lifetime, host-mass, and history scans uses its own
fixed-history helium template and kSZ coefficient, with the Fisher
construction and gas treatment defined in Sec.~\ref{sec:gas_fisher}.
The rows of Figs.~\ref{fig:SNR} and \ref{fig:gas_twohalo_history}
compare known gas, free gas one-halo amplitudes, and free amplitudes
for both gas terms, as described in Sec.~\ref{sec:halo_components}.
In the lifetime scan,''', r'''Using the fits of Secs.~\ref{sec:gas_fisher} and \ref{sec:halo_components},
we now compare detectability across the quasar models.
In the lifetime scan,''')
    text = replace_once(text, r'''We retain $\alpha=2.3$, $\bar C=2$, $M_e=10^{12}M_\odot$, and
$t_q=10^4$ yr as the optimistic benchmark used in
Table~\ref{tab:gas_fisher}.
Its selection uses''', r'''The optimistic benchmark in Fig.~\ref{fig:Pge_grid} was selected using''')
    # Keep the scientific interpretation in the Discussion, without repeating
    # the full three-survey numerical comparison just presented in the results.
    text = replace_once(text, r'''properties are allowed to vary. For the optimistic benchmark, allowing
independent one- and two-halo amplitudes in six $\Delta z=0.5$ bins
reduces the SNR from $8.66$ to $6.34$ for MegaMapper/CMB-HD,
from $2.32$ to $1.19$ for VRO/ASO goal, and from
$5.64$ to $2.96$ for MegaMapper/ASO goal.''', r'''properties are allowed to vary (Table~\ref{tab:gas_fisher}).''')

    text = replace_once(text, r'''Extending these template forecasts to physical-parameter
constraints requires the joint analysis described in
Sec.~\ref{sec:halo_components}.}''', r'''Extending these template forecasts to physical-parameter
constraints requires the joint analysis described in
Sec.~\ref{sec:halo_components}.
Our forecasts indicate potentially detectable helium-reionization contributions
for favorable quasar parameters, provided the ordinary-gas contribution
can be sufficiently constrained.}''')

    assert all(anchor not in text for anchor in
               ['sec:aso_fisher', 'tab:aso_fisher', 'fig:mm_aso_pge', 'fig:mm_aso_z'])
    start = text.index(r'\section{Forecasts}')
    end = text.index(r'\section{Discussion}', start)
    forecasts = re.sub(r'[ \t]+\n', '\n', text[start:end])
    forecasts = re.sub(r'\n[ \t]*\n(?:[ \t]*\n)+', '\n\n', forecasts)
    return streamline_lifetime_prose(text[:start] + forecasts + text[end:])


def streamline_lifetime_prose(text):
    """Keep the concise lifetime discussion alongside its restored figure."""
    figure = _float(text, 'figure', 'fig:gas_twohalo_retained')
    assert r'\label{fig:SNR}' in figure
    text = replace_once(text, r'''We isolate the effect of this nuisance choice across the same lifetime
and host-mass models in Fig.~\ref{fig:gas_twohalo_retained}.
The intermediate case varies
only the ordinary-gas one-halo amplitude in each of six''',
                        r'''To isolate the effect of this nuisance choice, we also vary only the
ordinary-gas one-halo amplitude in each of six''')
    text = replace_once(text, r'''For example, at $M_e=10^{12}M_\odot$ and $t_q=10^6$ yr, the top- and bottom-row
SNRs are''',
                        r'''For example, at $M_e=10^{12}M_\odot$ and $t_q=10^6$ yr, the known-gas
and gas-marginalized SNRs are''')
    text = replace_once(text, r'''at fixed $t_q=10^4$ yr under the three gas assumptions of
Fig.~\ref{fig:gas_twohalo_retained}. Columns show MegaMapper/CMB-HD,''',
                        r'''at fixed $t_q=10^4$ yr under three ordinary-gas assumptions.
Columns show MegaMapper/CMB-HD,''')
    text = replace_once(text, r'''Eq.~\ref{eq:photoz_weight}. The covariance and mode coverage match
Fig.~\ref{fig:SNR}.''',
                        r'''Eq.~\ref{eq:photoz_weight}, with the mode coverage of
Sec.~\ref{sec:gas_fisher}.''')
    text = replace_once(text, r'''The forecasts with both gas amplitudes free appear in the bottom rows of
Figs.~\ref{fig:SNR} and \ref{fig:gas_twohalo_history}; a large total SNR
does not establish helium--gas separation.''',
                        r'''The forecasts with both gas amplitudes free appear in
Table~\ref{tab:gas_fisher} and the bottom row of Fig.~\ref{fig:gas_twohalo_history};
a large total SNR does not establish helium--gas separation.''')
    text = replace_once(text,
                        r'Figure~\ref{fig:SNR} illustrates how lifetime sensitivity depends on the bubble population, survey weighting, and gas treatment. ', '')
    text = replace_once(text,
                        r'In the known-gas panels of Fig.~\ref{fig:SNR}, the optimistic curves for MegaMapper/CMB-HD and VRO/ASO goal peak at the sampled threshold',
                        r'For the optimistic history and lifetime, the known-gas SNRs for MegaMapper/CMB-HD and VRO/ASO goal peak at the sampled threshold')
    text = replace_once(text, r'''preserves most of its combined bubble SNR (Fig.~\ref{fig:gas_twohalo_retained}).
The model dependence in Figs.~\ref{fig:SNR} and \ref{fig:gas_twohalo_history}
shows why a single suppression factor cannot describe gas uncertainty
across the scans.''',
                        r'''preserves most of its combined bubble SNR (Sec.~\ref{sec:halo_components}).
The lifetime and history scans show why a single suppression factor cannot
describe gas uncertainty across the quasar models.''')
    assert text.count(r'\label{fig:gas_twohalo_retained}') == 1
    return text
