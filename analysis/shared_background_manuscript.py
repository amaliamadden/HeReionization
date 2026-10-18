"""Present helium--background separation with one ordinary-gas amplitude."""
import json
import re
from pathlib import Path

from analysis.fisher_review_manuscript import replace_once
from analysis.forecast_structure_manuscript import _float
from analysis.snr_grid import digest

ROOT = Path(__file__).resolve().parents[1]


def _caption(figure, caption):
    start = figure.index(r'\caption{')
    end = figure.index(r'\label{', start)
    return figure[:start] + r'\caption{\seprev{' + caption + '}}\n' + figure[end:]


def forecast_table(foreground):
    """Combine tied and independent bubble amplitudes without mixing their fits."""
    from analysis.bubble_background_forecast import verified_report
    report = verified_report()
    cases = ['vro_so', 'vro_aso_baseline', 'vro_aso', 'mm_hd', 'mm_aso']
    rows = [r'\multicolumn{7}{l}{\textbf{One shared helium amplitude (1h + 2h)}} \\',
            r'\addlinespace[2pt]']
    for label, scenario in [('Fixed', 'fixed'), ('Free', 'shared_total')]:
        values = [foreground['cases'][c]['forecasts'][scenario]['snr'] for c in cases]
        rows.append(' & '.join(['1h + 2h', label,
                               *[f'{v:.1f}' for v in values]]) + r' \\')
    rows += [r'\addlinespace[3pt]', r'\midrule',
             r'\multicolumn{7}{l}{\textbf{Separate helium 1h and 2h amplitudes}} \\',
             r'\addlinespace[2pt]']
    for component, name in [('one', '1h'), ('two', '2h')]:
        values = [report['cases'][c]['free_background']['joint_snr'][component]
                  for c in cases]
        rows.append(' & '.join([name, 'Free', *[f'{v:.1f}' for v in values]]) + r' \\')
    return r'''\begin{table}[htbp]
\centering
\color{separationrevision}
\setlength{\tabcolsep}{6pt}
\renewcommand{\arraystretch}{1.12}
\begin{tabular}{llrrrrr}
\toprule
 & & \multicolumn{3}{c}{VRO} & \multicolumn{2}{c}{MegaMapper} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-7}
Helium signal & Background & SO & ASO baseline & ASO goal & CMB-HD & ASO goal \\
\midrule
''' + '\n'.join(rows) + r'''
\bottomrule
\end{tabular}
\caption{\seprev{Helium-reionization SNRs for the optimistic benchmark
of Fig.~\ref{fig:Pge_grid}, using Eq.~\ref{eq:fisher_gas_model}.
In the first two rows, one amplitude scales the sum of the 1h and 2h
helium terms. In the last two rows, $A_{\rm He,1h}$,
$A_{\rm He,2h}$, and $A_{\rm bg}$ are fitted simultaneously.
The background column specifies $A_{\rm bg}=1$ (fixed) or one free
amplitude for the full ordinary-gas template. Each SNR marginalizes over
all other free amplitudes. Fits cover $2\le z\le5$ and
$0.01\le k_S\le3\,{\rm Mpc}^{-1}$ with the assumptions of
Sec.~\ref{sec:exp_params}.}}
\label{tab:gas_fisher}
\end{table}'''


METHOD = r'''\begin{separationchanges}
Let
$R_i=R_i^{\rm 1h}+R_i^{\rm 2h}$ denote the full reionization template and
$G_i=G_i^{\rm 1h}+G_i^{\rm 2h}$ the full ordinary-gas background in
wavenumber bin $i$. We fit
\begin{equation}
 \mu_i(z)=A_{\rm He,1h}R_i^{\rm 1h}(z)
          +A_{\rm He,2h}R_i^{\rm 2h}(z)+A_{\rm bg}G_i(z).
 \label{eq:fisher_gas_model}
\end{equation}
The three amplitudes have fiducial value one and are common to all
wavenumbers and redshifts. $A_{\rm He,1h}$ and $A_{\rm He,2h}$ allow the
two reionization components to vary independently. $A_{\rm bg}$ rescales
the entire ordinary-gas background, preserving the relative strengths
of its one- and two-halo terms.
The background uses the normalized Sorini et al.~\cite{Sorini:2024qkh}
profile shapes, halo weights, and mass window of App.~\ref{App:pgetot}.
The spectral shapes and their redshift evolution, reionization history,
cosmology, galaxy occupation, and velocity normalization remain fixed.
This is a test of template distinguishability, not a forecast of the
underlying physical parameters.

We use a Gaussian likelihood with the fixed fiducial covariance of
Eqs.~\ref{eq:Pge_error} and \ref{eq:photoz_weight}.
The weights per unit redshift are
$W_i(z)=A K_T^2(z)\mathcal I_i(z)/[12\pi^3 H(z)]$;
the corresponding Fisher matrix is
@@MATRIX@@
We integrate over $2\le z\le5$ without first averaging the spectra
over redshift. We impose no external priors on the fitted amplitudes.
The full fit varies
$\boldsymbol\theta=(A_{\rm He,1h},A_{\rm He,2h},A_{\rm bg})$
and is reported in the last two rows of Table~\ref{tab:gas_fisher}.
For the combined-signal forecasts in its first two rows, we impose
$A_{\rm He,1h}=A_{\rm He,2h}\equiv A_{\rm He}$, so that one amplitude
multiplies $R_i$. This restricted fit has two free parameters,
$(A_{\rm He},A_{\rm bg})$. Its helium SNR is $1/\sigma(A_{\rm He})$
after marginalizing over $A_{\rm bg}$: only the part of the helium
template that cannot be absorbed by rescaling the background contributes
\cite{TaylorKitching2010}.

The first two rows compare this fit with $A_{\rm bg}=1$, the
known-background case. For the optimistic
benchmark, marginalizing over the background leaves the helium SNRs
nearly unchanged, at $@@MM@@$, $@@VRO@@$, and $@@ASO@@$ for
MegaMapper/CMB-HD, VRO/ASO goal, and MegaMapper/ASO goal.
The adopted helium signal therefore cannot be closely reproduced by a
common rescaling of the background. This conclusion assumes the
background's scale and redshift dependence are known; a detection of
the total cross-power alone would not establish helium separation.
\end{separationchanges}
'''

MEAN = r'''\begin{separationchanges}
The full kSZ observable also carries mean-ionization information.
On large scales,
$K_TP_{ge}^{\rm 2h}\propto e^{-\tau}\beta_g(\bxtot\beta_e+\epsilon\beta_{\rm He})P_{\rm lin}$,
including the ordinary-density response through
$K_T\propto\bxtot e^{-\tau}$ \cite{Hotinli:2022jna}.
Our template fits hold the history and $K_T$ fixed and do not count this
additional response as signal. Extracting it would require varying the
full observable $K_T(z)P_{ge}(k,z)$ with physical reionization parameters
and uncertainties in gas, galaxy bias, and velocity normalization.
We leave that joint analysis to future work.
\end{separationchanges}
'''

SCANS = r'''\Needspace{6\baselineskip}
\subsection{Helium detectability across quasar models}
\label{sec:snr}

\begin{separationchanges}
Figure~\ref{fig:gas_twohalo_retained} tests helium--background separation
across the lifetime and host-mass scan, fitting one combined helium
amplitude and one background amplitude for each model.
Shorter episodes can enhance small-scale power through the bubble-size
distribution (Fig.~\ref{fig:pbR}). For $t_q=10^6$ yr,
$M_e=10^{12}M_\odot$, $\alpha=2.3$, and $\bar C=2$, marginalizing
over the background gives SNRs of $@@T6_MM@@$, $@@T6_VRO@@$, and
$@@T6_ASO@@$ for MegaMapper/CMB-HD, VRO/ASO goal, and MegaMapper/ASO goal.
The observational motivation for these parameters is discussed in
Sec.~\ref{sec:discussion}.
\end{separationchanges}

@@LIFETIME_FIG@@

\begin{separationchanges}
Figures~\ref{fig:halo_components_history} and \ref{fig:gas_twohalo_history}
vary the history at fixed $t_q=10^4$ yr over six sampled
$(\alpha,\bar C)$ pairs: $(2,2)$, $(2,3)$, $(2,4)$, $(2,5)$,
$(2.3,1)$, and $(2.3,2)$. These complete reionization at
$2.5\le z_{\rm end}\le3.0$, bracketing the He\,II forest result
\cite{Worseck2011}. For the adopted luminosity function, completion
depends on $\alpha$ and $\bar C$, independently of $t_q$ and $M_e$.
At $M_e=10^{12}M_\odot$, the reference history $(2.3,2)$ maximizes
the combined helium SNR within this set for all three surveys, with
the background either fixed or marginalized.
Across both scans, freeing the single background amplitude reduces
the SNR by less than $6\%$ for every sampled model and survey.
Each point uses its own templates and kSZ coefficient, with the
physical parameters held fixed within each amplitude fit.
\end{separationchanges}

@@HISTORY_COMPONENT_FIG@@

@@HISTORY_GAS_FIG@@
'''


def adopt_shared_background(text):
    path = ROOT / 'output/shared_background/results.json'
    report = json.loads(path.read_text())
    assert report['complete'] and digest(ROOT/report['generator']) == report['generator_sha256']
    for name, value in report['inputs'].items():
        assert digest(ROOT/name) == value, name
    for name, value in report['files'].items():
        assert digest(path.parent/name) == value, name
        if name.endswith('.pdf'):
            assert digest(ROOT/'paper/figures'/name) == value
    foreground = json.loads((ROOT/'output/aso_foregrounds/results.json').read_text())
    rows = report['results']['lifetime']
    row = lambda t: next(r for r in rows if r['log10_tq_yr'] == t and r['mass_msun'] == 1e12)
    f = lambda value: f'{value:.1f}'
    tokens = {}
    for case, short in [('mm_hd', 'MM'), ('vro_aso', 'VRO'), ('mm_aso', 'ASO')]:
        tokens[short] = f(row(4)['forecasts'][case]['shared_total'])
        tokens['T6_'+short] = f(row(6)['forecasts'][case]['shared_total'])
        for r in report['results']['lifetime'] + report['results']['history']:
            assert r['forecasts'][case]['shared_total'] > .94*r['forecasts'][case]['fixed']
        selected = [r for r in report['results']['history'] if r['mass_msun'] == 1e12]
        for scenario in ('fixed', 'shared_total'):
            best = max(selected, key=lambda r: r['forecasts'][case][scenario])
            assert (best['alpha'], best['C']) == (2.3, 2)
    tokens['MATRIX'] = replace_once(
        _float(text, 'equation', 'eq:fisher_gas_matrix'),
        r'\sigma(A_{\rm He})=\sqrt{(F^{-1})_{A_{\rm He}A_{\rm He}}}',
        r'\sigma(\theta_\alpha)=\sqrt{(F^{-1})_{\alpha\alpha}}')

    table = forecast_table(foreground)

    # Separate the three-amplitude table from the fixed-background scan figures.
    start = text.index(r'\begingroup', text.index(r'\label{tab:gas_fisher}'))
    figure = _float(text, 'figure', 'fig:halo_components')
    end = text.index(figure, start) + len(figure)
    components = text[start:end]
    model_start = components.index('To distinguish the bubble components, we replace')
    model_end = components.index('The one-halo term arises', model_start)
    components = components[:model_start] + r'''With all three amplitudes free, each bubble SNR in the last two rows of
Table~\ref{tab:gas_fisher} marginalizes over the other bubble amplitude
and the common background amplitude.
The one-halo bubble term dominates this optimistic benchmark.

''' + components[model_end:]
    components = replace_once(components, r'''\Needspace{12\baselineskip}
\subsection{Separate halo contributions and mean ionization}
\label{sec:halo_components}
''', '')
    components = components.replace('vanishes at completion.\n', 'vanishes at completion.\n\n')
    summary_start = components.index('With ordinary gas fixed, the conditional SNR')
    summary_end = components.index('Because the templates are correlated', summary_start)
    components = components[:summary_start] + r'''Figures~\ref{fig:halo_components} and \ref{fig:halo_components_history}
isolate the correlations between the two bubble components across quasar
models by holding the background fixed. In these figures, the conditional
SNR $\sqrt{F_{hh}}$ fixes the other bubble amplitude, while the joint SNR
$1/\sqrt{(F^{-1})_{hh}}$ marginalizes over it, using the corresponding
two-parameter Fisher matrix with $h\in\{\mathrm{1h},\mathrm{2h}\}$.
''' + components[summary_end:]
    components = replace_once(components, figure, figure.replace('[htbp]', '[!htbp]', 1))
    lifetime = _float(text, 'figure', 'fig:gas_twohalo_retained')
    lifetime = lifetime.replace('SNR_gas_twohalo_comparison.pdf', 'SNR_shared_background_lifetime.pdf')
    tokens['LIFETIME_FIG'] = _caption(lifetime, r'''Combined helium-reionization SNR versus minimum quasar host
mass, for the lifetime scan at $\alpha=2.3$, $\bar C=2$.
Columns show MegaMapper/CMB-HD, VRO/ASO goal, and MegaMapper/ASO goal.
The upper row fixes the ordinary-gas background; the lower row
marginalizes over one amplitude multiplying its full one- plus two-halo
template, common across scale and redshift. Both rows fit one amplitude
for the combined reionization template. Solid and dashed curves show
$t_q=10^4$ and $10^6$ yr; bands span five sampled lifetimes
$10^4$--$10^8$ yr, not confidence intervals. Gray shading, interpolation,
modes, and covariance follow Fig.~\ref{fig:halo_components}.''')
    tokens['HISTORY_COMPONENT_FIG'] = _float(text, 'figure', 'fig:halo_components_history')
    history = _float(text, 'figure', 'fig:gas_twohalo_history')
    history = history.replace('SNR_gas_twohalo_comparison_history.pdf', 'SNR_shared_background_history.pdf')
    tokens['HISTORY_GAS_FIG'] = _caption(history, r'''History dependence of the combined helium-reionization SNR
at fixed $t_q=10^4$ yr. As in Fig.~\ref{fig:gas_twohalo_retained},
the upper row fixes the ordinary-gas background and the lower row
marginalizes over its single common amplitude. The reionization
one- and two-halo terms share one fitted amplitude in both rows.
Solid curves and bands use the reference and six sampled histories of
Fig.~\ref{fig:halo_components_history}; bands are model ranges,
not confidence intervals. Other settings match that figure.''')

    start = text.index(r'\begin{separationchanges}', text.index(r'\label{fig:pge_z_sweep}'))
    end = text.index(r'\section{Discussion}', start)
    section = METHOD + '\n' + table + '\n\n' + components + '\n\n' + MEAN + '\n' + SCANS + '\n'
    for token, value in tokens.items():
        section = section.replace('@@'+token+'@@', value)
    assert '@@' not in section
    text = text[:start] + section + text[end:]
    text = replace_once(text, 'allowing the ordinary-gas amplitudes to vary.',
                        'allowing the normalization of the ordinary-gas background to vary.')

    # Keep every summary consistent with the shared-background fit.
    start = text.index(r'\seprev{For the most optimistic models here consistent with existing')
    end = text.index('held fixed.}', start) + len('held fixed.}')
    text = text[:start] + r'''\seprev{For the most optimistic models here consistent with existing
observations of quasars, marginalizing over one common amplitude of the
ordinary-gas background gives ${\rm SNR}\simeq''' + tokens['MM'] + r'''$
for CMB-HD+MegaMapper and $''' + tokens['VRO'] + r'''$ for Advanced SO+VRO,
with the reionization and background spectral shapes and their redshift
evolution held fixed.}''' + text[end:]
    start = text.index(r'\seprev{We quantify gas uncertainty with a Fisher forecast')
    end = text.index('\n\n', start)
    text = text[:start] + r'''\seprev{These sensitivities remain nearly unchanged when we fit a
single unknown normalization of the ordinary-gas background alongside the
helium amplitude. This tests whether the two specified templates can be
distinguished, keeping their scale and redshift dependence fixed.
The reionization one- and two-halo contributions share one amplitude
in this fit. Their separate detectability with both bubble amplitudes and
the background amplitude free, and
the additional mean-ionization information are discussed in
Sec.~\ref{sec:halo_components}.}''' + text[end:]
    start = text.index('For the longer episodic lifetime $t_q=10^6$ yr,')
    end = text.index('\n\n', start)
    def span(case):
        vals = [r['forecasts'][case]['shared_total'] for r in rows
                if r['log10_tq_yr'] == 6 and 1e12 <= r['mass_msun'] <= 1e13]
        return f'${min(vals):.1f}$--${max(vals):.1f}$'
    text = text[:start] + r'''For the longer episodic lifetime $t_q=10^6$ yr, motivated by proximity-zone
measurements, exploring $10^{12}\le M_e/M_\odot\le10^{13}$ at the same
spectral slope and clumping factor gives background-marginalized SNRs of
''' + span('mm_hd') + ' for MegaMapper/CMB-HD and ' + span('vro_aso') + ' for VRO/ASO goal.' + text[end:]
    start = text.index('For the optimistic benchmark in Sec.')
    end = text.index('results.', start) + len('results.')
    nofg = foreground['no_foreground_rsd']
    text = text[:start] + r'''For the optimistic benchmark in Sec.~\ref{sec:gas_fisher}, omitting
the foreground covariance would give background-marginalized SNRs of
$''' + f(nofg['vro_aso']['forecasts']['shared_total']['snr']) + r'''$ for VRO/ASO goal and $''' + f(nofg['mm_aso']['forecasts']['shared_total']['snr']) + r'''$ for MegaMapper/ASO goal,
holding the redshift responses fixed and fitting one background amplitude.
Table~\ref{tab:gas_fisher} gives the foreground-inclusive results.''' + text[end:]
    start = text.index('after marginalizing both gas amplitudes in six redshift bins the factors are')
    end = text.index('respectively.', start) + len('respectively.')
    ratio = lambda c: f(row(4)['forecasts'][c]['shared_total']/row(7)['forecasts'][c]['shared_total'])
    text = text[:start] + 'after marginalizing over the single background amplitude the factors are $' + ratio('mm_hd') + '$ and $' + ratio('vro_aso') + '$, respectively.' + text[end:]
    start = text.index(r'\seprev{Separating reionization from ordinary gas depends')
    end = text.index(r'\par\endgroup', start)
    text = text[:start] + r'''\seprev{The helium-reionization template retains nearly all of its
detectability when one common normalization of the ordinary-gas background
is fitted (Table~\ref{tab:gas_fisher}). The one-halo bubble contribution
dominates the optimistic benchmark (Fig.~\ref{fig:halo_components}).
These separation tests assume known spectral shapes and redshift evolution;
uncertainties that change those shapes require additional modeling.
Mean-ionization information in the full kSZ observable could supplement
the bubble-template sensitivity quantified here, through the physical
analysis described in Sec.~\ref{sec:halo_components}.
Our forecasts indicate potentially detectable helium-reionization contributions
for favorable quasar parameters, provided the ordinary-gas contribution
can be sufficiently constrained.}
''' + text[end:]
    assert all(phrase not in text for phrase in ['both gas amplitudes', 'freeing only gas one-halo',
        'conservative bound', 'gas amplitudes in six', 'gas one-halo amplitude in each',
        'SNR_gas_twohalo_comparison.pdf', 'SNR_gas_twohalo_comparison_history.pdf'])
    text = text.replace(r'\ref{sec:halo_components}', r'\ref{sec:gas_fisher}')
    assert 'tab:helium_components' not in text and 'sec:halo_components' not in text
    return text
