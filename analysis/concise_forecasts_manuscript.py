"""Shorten the forecast narrative and round displayed SNRs from raw results."""
import json
import re
from pathlib import Path

from analysis.fisher_review_manuscript import replace_once
from analysis.forecast_structure_manuscript import _float

ROOT = Path(__file__).resolve().parents[1]


def _read(path):
    return json.loads((ROOT / path).read_text())


def _caption(figure, caption):
    start = figure.index(r'\caption{')
    end = figure.index(r'\label{', start)
    return figure[:start] + r'\caption{\seprev{' + caption + '}}\n' + figure[end:]


METHOD = r'''\begin{separationchanges}
We fit the fiducial bubble spectrum $R_i(z)$, including both halo terms,
alongside the ordinary-gas templates $G_i^{\rm 1h}(z)$ and $G_i^{\rm 2h}(z)$:
@@MODEL@@
The gas templates use the normalized Sorini et al.~\cite{Sorini:2024qkh}
profile shapes with the halo weights and mass window of
App.~\ref{App:pgetot}. All amplitudes have fiducial value one;
$A_{\rm He}$ is shared across wavenumber and redshift. We either fix
both gas amplitudes, tie them together, or vary them independently.
The reionization history, spectral shapes, cosmology, galaxy occupation,
and velocity normalization remain fixed, so $A_{\rm He}$ measures
sensitivity to a specified bubble template rather than a physical
quasar parameter or the mean ionization history.

We use a Gaussian likelihood with the fixed fiducial covariance of
Eqs.~\ref{eq:Pge_error} and \ref{eq:photoz_weight}.
The weights per unit redshift are
$W_i(z)=A K_T^2(z)\mathcal I_i(z)/[12\pi^3 H(z)]$;
the corresponding Fisher matrix is
@@MATRIX@@
We integrate over $2\le z\le5$ without first averaging the spectra
over redshift, and impose no external gas-amplitude priors or positivity
bounds. The marginalized SNR is $1/\sigma(A_{\rm He})$: it retains
the information that cannot be absorbed by the free gas amplitudes
\cite{TaylorKitching2010}. With gas fixed, it reduces to the helium-only SNR.

Gas amplitudes are either shared across redshift or independent in six
$\Delta z=0.5$ bins with edges $z=2,2.5,\ldots,5$.
Each amplitude rescales its template while preserving its shape and
fiducial evolution within the bin. Freeing both terms in every bin
therefore introduces 12 gas nuisance parameters.

\begin{samepage}
For the optimistic benchmark, this freedom reduces the SNR from
$@@MM_FIXED@@$ to $@@MM_MARG@@$ for MegaMapper/CMB-HD,
$@@VRO_FIXED@@$ to $@@VRO_MARG@@$ for VRO/ASO goal, and
$@@ASO_FIXED@@$ to $@@ASO_MARG@@$ for MegaMapper/ASO goal
(Table~\ref{tab:gas_fisher}).\footnote{With both gas amplitudes free
in $\Delta z=0.25$ bins or at every redshift sample, the MegaMapper/CMB-HD
and VRO/ASO goal SNRs round to $@@MM_FINE@@$ and $@@VRO_FINE@@$,
respectively.}
Varying only a common gas amplitude per bin, or separate halo amplitudes
shared across redshift, has a smaller effect. Combining these freedoms
allows the gas spectrum's scale dependence to change with redshift,
absorbing more of the helium signal. A significant detection of the
total gas-plus-reionization cross-power alone does not establish this separation.
\par\end{samepage}
\end{separationchanges}
'''

COMPONENTS = r'''\begingroup
\clubpenalty=10000
\widowpenalty=10000
\Needspace{12\baselineskip}
\subsection{Separate halo contributions and mean ionization}
\label{sec:halo_components}

\begin{separationchanges}
To distinguish the bubble components, we replace $A_{\rm He}R_i$ in
Eq.~\ref{eq:fisher_gas_model} by
$A_{\rm 1h}R_i^{\rm 1h}+A_{\rm 2h}R_i^{\rm 2h}$, with both amplitudes
equal to one fiducially and shared across wavenumber and redshift.
With ordinary gas fixed, the conditional SNR $\sqrt{F_{hh}}$ fixes
the other bubble amplitude; the joint SNR $1/\sqrt{(F^{-1})_{hh}}$
marginalizes over it, for $h\in\{\mathrm{1h},\mathrm{2h}\}$.
Figure~\ref{fig:halo_components} shows both measures across host masses
and lifetimes. The one-halo term dominates the optimistic benchmark:
for MegaMapper/CMB-HD, the conditional one- and two-halo SNRs are
$@@ONE_COND@@$ and $@@TWO_COND@@$, and the joint values are
$@@ONE_JOINT@@$ and $@@TWO_JOINT@@$.
Because the templates are correlated, their conditional SNRs do not
add in quadrature; tying their amplitudes gives
${\rm SNR}^2=F_{\rm 1h,1h}+2F_{\rm 1h,2h}+F_{\rm 2h,2h}$.
\end{separationchanges}

@@COMPONENT_FIG@@

\Needspace{11\baselineskip}
\begin{separationchanges}
Figure~\ref{fig:gas_twohalo_retained} isolates the effect of freeing
only gas one-halo amplitudes in the six redshift bins. For the optimistic
benchmark, the MegaMapper/ASO goal combined bubble SNR changes from
$@@ASO_FIXED@@$ to $@@ASO_ONE@@$, compared with $@@ASO_MARG@@$ when
both gas terms are free. Most of this benchmark's loss therefore comes
from gas two-halo freedom.

The ordinary-density two-halo signal also carries mean-ionization
information through $K_T\propto\bxtot e^{-\tau}$ \cite{Hotinli:2022jna},
which a freely varying gas amplitude can absorb. Calibrating this
amplitude could recover that information. A physical-parameter forecast
would vary the full observable $K_T(z)P_{ge}(k,z)$, including both the
mean electron density and bubble contributions, with explicit nuisance
parameters or priors for gas, galaxy bias, and velocity normalization.
We leave this joint analysis to future work.
\end{separationchanges}

@@LIFETIME_FIG@@
'''

SCANS = r'''\Needspace{6\baselineskip}
\subsection{Helium detectability across quasar models}
\label{sec:snr}

\begin{separationchanges}
Shorter episodes can enhance small-scale power through the bubble-size
distribution (Fig.~\ref{fig:pbR}), but the part distinguishable from
gas depends on the quasar model and survey
(Fig.~\ref{fig:gas_twohalo_retained}). For $t_q=10^6$ yr,
$M_e=10^{12}M_\odot$, $\alpha=2.3$, and $\bar C=2$, the known-gas
SNRs are $@@T6_MM_FIXED@@$, $@@T6_VRO_FIXED@@$, and $@@T6_ASO_FIXED@@$
for MegaMapper/CMB-HD, VRO/ASO goal, and MegaMapper/ASO goal.
Freeing both gas amplitudes in each redshift bin reduces these to
$@@T6_MM_MARG@@$, $@@T6_VRO_MARG@@$, and $@@T6_ASO_MARG@@$.
The observational motivation for the lifetime and host-mass choices
is discussed in Sec.~\ref{sec:discussion}.

Figures~\ref{fig:halo_components_history} and \ref{fig:gas_twohalo_history}
vary the history at fixed $t_q=10^4$ yr over six sampled
$(\alpha,\bar C)$ pairs: $(2,2)$, $(2,3)$, $(2,4)$, $(2,5)$,
$(2.3,1)$, and $(2.3,2)$. These complete reionization at
$2.5\le z_{\rm end}\le3.0$, bracketing the He\,II forest result
\cite{Worseck2011}. For the adopted luminosity function, completion
depends on $\alpha$ and $\bar C$, independently of $t_q$ and $M_e$.
At $M_e=10^{12}M_\odot$, the reference history $(2.3,2)$ maximizes
the known-gas combined bubble SNR within this set for all three
surveys, whereas other histories give higher SNRs when both gas terms
are free. Each point uses its own templates and kSZ coefficient;
the physical parameters remain fixed within each amplitude fit.
\end{separationchanges}

@@HISTORY_COMPONENT_FIG@@

@@HISTORY_GAS_FIG@@
'''


def shorten_forecasts(text):
    foreground = _read('output/aso_foregrounds/results.json')
    halo = _read('output/halo_component_snr/results.json')
    grid = _read('output/aso_foregrounds/scan_fisher_grid.json')['results']
    fiducial = _read('output/aso_foregrounds/scan_fisher_fiducial.json')['results']
    t6 = [r for r in grid if r['log10_tq_yr'] == 6
          and abs(r['mass_msun'] / 1e12 - 1) < 1e-10]
    assert len(t6) == 1
    tokens = {}
    for case, short in [('mm_hd', 'MM'), ('vro_aso', 'VRO'), ('mm_aso', 'ASO')]:
        for scenario, label in [('fixed', 'FIXED'), ('binned_split', 'MARG')]:
            tokens[f'{short}_{label}'] = f"{foreground['cases'][case]['forecasts'][scenario]['snr']:.1f}"
            tokens[f'T6_{short}_{label}'] = f"{t6[0]['fisher'][case][scenario]['snr']:.1f}"
    for case, short in [('mm_hd', 'MM'), ('vro_aso', 'VRO')]:
        for binning, label in [('0.25', 'FINE'), ('each_redshift_node', 'NODE')]:
            tokens[f'{short}_{label}'] = f"{foreground['cases'][case]['redshift_bin_sensitivity'][binning]['snr']:.1f}"
        assert tokens[f'{short}_FINE'] == tokens[f'{short}_NODE']
    for component, short in [('one', 'ONE'), ('two', 'TWO')]:
        for scenario, label in [('conditional_snr', 'COND'), ('joint_snr', 'JOINT')]:
            tokens[f'{short}_{label}'] = f"{halo['cases']['mm_hd']['helium']['fixed'][scenario][component]:.1f}"
    tokens['ASO_ONE'] = f"{halo['cases']['mm_aso']['helium']['binned_one']['tied_amplitude_snr']:.1f}"
    for label, token in [('eq:fisher_gas_model', 'MODEL'), ('eq:fisher_gas_matrix', 'MATRIX')]:
        tokens[token] = _float(text, 'equation', label)

    component = _float(text, 'figure', 'fig:halo_components')
    tokens['COMPONENT_FIG'] = _caption(component, r'''Separate helium-bubble SNRs versus minimum quasar host mass,
with gas fixed and $\alpha=2.3$, $\bar C=2$. Columns show
MegaMapper/CMB-HD, VRO/ASO goal, and MegaMapper/ASO goal.
Blue and orange denote the one- and two-halo bubble terms;
rows show conditional and joint SNRs. Solid and dashed curves use
$t_q=10^4$ and $10^6$ yr; bands span five sampled lifetimes
$10^4$--$10^8$ yr and are model ranges, not confidence intervals.
Gray shading marks $10^{12}\le M_e/M_\odot\le10^{13}$.
Lines connect samples linearly in $\log_{10}M_e$.
All fits use the modes and covariance of Sec.~\ref{sec:gas_fisher}.''')
    lifetime = _float(text, 'figure', 'fig:gas_twohalo_retained')
    tokens['LIFETIME_FIG'] = _caption(lifetime, r'''Combined helium-bubble SNR versus minimum quasar host mass.
Columns and lifetime curves follow Fig.~\ref{fig:halo_components}.
Rows show gas fixed; six free gas one-halo amplitudes with gas two-halo
fixed; and 12 free amplitudes for both gas terms in six $\Delta z=0.5$
bins. Each panel fits one amplitude multiplying the sum of the bubble
terms. Bands span the five sampled lifetimes, not statistical
confidence intervals. Shading, interpolation, modes, and covariance
match Fig.~\ref{fig:halo_components}; each column shares axes across rows.''')
    history = _float(text, 'figure', 'fig:halo_components_history')
    tokens['HISTORY_COMPONENT_FIG'] = _caption(history, r'''History dependence of the separate helium-bubble SNRs at
fixed $t_q=10^4$ yr, with gas fixed. Columns, component colors,
conditional and joint rows, gray shading, and interpolation follow
Fig.~\ref{fig:halo_components}. Solid curves use $\alpha=2.3$, $\bar C=2$;
bands span the six completion-compatible histories listed in the text,
not statistical confidence intervals. Each model uses its own templates
and kSZ coefficient with the modes and covariance of Sec.~\ref{sec:gas_fisher}.''')
    history_gas = _float(text, 'figure', 'fig:gas_twohalo_history')
    tokens['HISTORY_GAS_FIG'] = _caption(history_gas, r'''History dependence of the combined helium-bubble SNR at
fixed $t_q=10^4$ yr. Columns and gas freedoms follow
Fig.~\ref{fig:gas_twohalo_retained}: gas fixed (top), gas one-halo
amplitudes free (middle), and both gas amplitudes free (bottom),
independently in six $\Delta z=0.5$ bins. Each panel fits one combined
bubble amplitude. Solid curves and bands use the same reference and
six histories as Fig.~\ref{fig:halo_components_history}; bands are
model ranges, not confidence intervals. Other settings match that figure.''')

    table = _float(text, 'table', 'tab:gas_fisher')
    table = replace_once(table, r'\setlength{\tabcolsep}{4pt}', r'\setlength{\tabcolsep}{6pt}')
    scenarios = ['fixed', 'shared_total', 'shared_split', 'binned_total', 'binned_split']
    cases = ['vro_so', 'vro_aso_baseline', 'vro_aso', 'mm_hd', 'mm_aso']
    rows = re.findall(r'^([^\n]+&[^\n]+)\\\\', table, re.M)
    rows = [r for r in rows if r.startswith(('Fixed &', 'One shared', 'Separate 1h', 'One amplitude'))]
    assert len(rows) == len(scenarios)
    for row, scenario in zip(rows, scenarios):
        cells = [c.strip() for c in row.split('&')]
        values = [foreground['cases'][c]['forecasts'][scenario]['snr'] for c in cases]
        assert cells[2:] == [f'{v:.2f}' for v in values]
        table = replace_once(table, row, ' & '.join(cells[:2] + [f'{v:.1f}' for v in values]) + ' ')

    start = text.index(r'\subsection{Separating helium reionization from ordinary gas}')
    method_start = text.index(r'\begin{separationchanges}', start)
    end = text.index(r'\section{Discussion}', start)
    section = text[start:method_start] + METHOD + '\n' + table + '\n\n' + COMPONENTS + '\n' + SCANS + '\n'
    for name, value in tokens.items():
        section = section.replace('@@' + name + '@@', value)
    assert '@@' not in section
    text = text[:start] + section + text[end:]

    # Round earlier quoted SNRs directly from the same full-precision reports.
    start = text.index('For the longer episodic lifetime $t_q=10^6$ yr,')
    end = text.index('\n\n', start)
    intro = text[start:end]
    for case in ['mm_hd', 'vro_aso']:
        for scenario in ['fixed', 'binned_split']:
            values = [r['fisher'][case][scenario]['snr'] for r in grid + fiducial
                      if r['log10_tq_yr'] == 6 and 1e12 <= r['mass_msun'] <= 1e13]
            old = f'${min(values):.2f}$--${max(values):.2f}$'
            new = f'${min(values):.1f}$--${max(values):.1f}$'
            intro = replace_once(intro, old, new)
    text = text[:start] + intro + text[end:]
    start = text.index('For the optimistic benchmark in Sec.')
    end = text.index('results.', start) + len('results.')
    paragraph = text[start:end]
    for case in ['vro_aso', 'mm_aso']:
        for scenario in ['fixed', 'binned_split']:
            value = foreground['no_foreground_rsd'][case]['forecasts'][scenario]['snr']
            paragraph = replace_once(paragraph, f'${value:.2f}$', f'${value:.1f}$')
    text = text[:start] + paragraph + text[end:]
    assert all(label not in text for label in ['fig:gas_fisher', 'tab:total_snr',
               'eq:fisher_gas_likelihood', 'eq:fisher_gas_schur'])
    assert text.count(r'\label{fig:gas_twohalo_retained}') == 1
    return text
