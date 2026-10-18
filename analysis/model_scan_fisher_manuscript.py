"""Present known-gas and marginalized helium forecasts across quasar models.

This is the final manuscript transformation, after ``adopt_foregrounds``.
All quotations come from the per-model Fisher reports used by the figures.
"""
import json

from analysis.snr_grid import ROOT, digest, source_provenance


OUT = ROOT / 'output/aso_foregrounds'
SERIES = ('grid', 'fiducial', 'allowed', 'rounded')
CASES = ('mm_hd', 'vro_aso', 'mm_aso')


def verified_reports():
    """Require current model calculations and the matching plotted PDFs."""
    sources = source_provenance()
    reports = {}
    for series in SERIES:
        report = json.loads((OUT / f'scan_fisher_{series}.json').read_text())
        assert report['complete'] and report['source_sha256'] == sources
        assert report['foregrounds'] and report['rsd']['enabled']
        assert report['fisher_setup']['comparison_scenario'] == 'binned_split'
        for field in ('fisher_analysis_sha256', 'fisher_input_sha256'):
            for path, expected in report[field].items():
                assert digest(ROOT / path) == expected, path
        for row in report['results']:
            path = row['fisher_raw_spectra_file']
            assert digest(ROOT / path) == row['fisher_raw_spectra_sha256'], path
            for case in CASES:
                fixed = row['fisher'][case]['fixed']['snr']
                marginalized = row['fisher'][case]['binned_split']['snr']
                assert abs(fixed / row['snr'][case] - 1) < 1e-8
                assert 0 <= marginalized <= fixed * (1 + 1e-8)
        reports[series] = report
    manifest = json.loads((OUT / 'model_scan_figure_manifest.json').read_text())
    assert digest(ROOT / manifest['generator']) == manifest['generator_sha256']
    for path, expected in manifest['inputs'].items():
        assert digest(ROOT / path) == expected, path
    for name, expected in manifest['outputs'].items():
        assert digest(ROOT / 'paper/figures' / name) == expected, name
    for name in ('SNR_lifetime_gas_comparison.pdf', 'SNR_history_gas_comparison.pdf'):
        assert name in manifest['outputs'], name
    return reports


SCAN_SECTION = r'''\subsection{Helium detectability across quasar models}
\label{sec:snr}

\begin{separationchanges}
We compare two assumptions about the ordinary-gas contribution throughout
the quasar-model scans: a known gas spectrum and independent one- and
two-halo gas amplitudes in six $\Delta z=0.5$ bins. Both forecasts measure
the amplitude of the specified helium template,
${\rm SNR}=1/\sigma(A_{\rm He})$, using the Fisher construction in
Sec.~\ref{sec:gas_fisher}. At each model point we recompute the helium
template and its Fisher projection against the same Sorini gas templates,
retaining the model-dependent kSZ coefficient in the inverse-variance
weights. The gas amplitudes have no external priors. The quasar parameters,
the helium-template shape, and the gas-profile shapes are held fixed
within each fit; these curves do not forecast uncertainties in quasar
lifetime, host mass, or reionization history.
\end{separationchanges}

\begin{figure}[htbp]
\centering
\includegraphics[width=\linewidth]{figures/SNR_lifetime_gas_comparison.pdf}
\caption{\seprev{Helium-amplitude SNR versus minimum quasar host mass
for MegaMapper/CMB-HD, VRO/ASO goal, and MegaMapper/ASO goal (columns).
The upper row assumes known ordinary gas; the lower row marginalizes
over independent one- and two-halo gas amplitudes in six
$\Delta z=0.5$ bins. Both rows use $\alpha=2.3$ and $\bar C=2$.
Solid and dashed curves show $t_q=10^4$ and $10^6$ yr, respectively;
colored bands span the five sampled lifetimes from $10^4$ to $10^8$ yr.
Gray diagonal hatching marks $10^{12}\le M_e/M_\odot\le10^{13}$.
Each survey column has the same axes in both rows. Lines connect the
computed model samples linearly in $\log_{10}M_e$. The bands span
sampled models, not statistical confidence intervals.
All panels use $2\le z\le5$, $0.01\le k_S\le3\,{\rm Mpc}^{-1}$,
and the covariance of Eq.~\ref{eq:photoz_weight}, including
the foreground ILC and long-mode Kaiser correction;
VRO includes $\sigma_z=0.03(1+z)$.}}
\label{fig:SNR}
\end{figure}

\begin{separationchanges}
Figure~\ref{fig:SNR} separates the lifetime dependence from the effect
of gas uncertainty. Shorter episodes can enhance small-scale power
by changing the bubble-size distribution (Fig.~\ref{fig:pbR}), while
gas marginalization removes the part of that signal that can be mimicked
by changing the gas amplitudes. The fractional loss therefore depends
on the quasar model as well as on the survey; the lower panels are
computed independently at every model point.
For example, at $M_e=10^{12}M_\odot$ and $t_q=10^6$ yr, the known-gas
and marginalized SNRs are $@@T6_MM_FIXED@@$ and $@@T6_MM_MARG@@$ for
MegaMapper/CMB-HD, $@@T6_VRO_FIXED@@$ and $@@T6_VRO_MARG@@$ for VRO/ASO goal,
and $@@T6_ASO_FIXED@@$ and $@@T6_ASO_MARG@@$ for MegaMapper/ASO goal.
This lifetime is a rounded choice motivated by the median episode
duration inferred from He\,II proximity zones \cite{Khrykin2021};
its observational interpretation is discussed in Sec.~\ref{sec:discussion}.

We retain $\alpha=2.3$, $\bar C=2$, $M_e=10^{12}M_\odot$, and
$t_q=10^4$ yr as the optimistic benchmark used in
Tables~\ref{tab:gas_fisher} and \ref{tab:aso_fisher}.
Its selection uses completion at $2.5\le z_{\rm end}\le3.0$,
bracketing the He\,II Ly$\alpha$ forest result \cite{Worseck2011};
$\alpha$ within $1\sigma$ of Ref.~\cite{Lusso_2015};
$1\le\bar C\le5$; and the illustrative host-threshold range
$10^{12}\le M_e/M_\odot\le10^{13}$.
The shortest lifetime in our grid gives the largest known-gas SNR
at this host threshold for the adopted history.
For host thresholds well above the characteristic galaxy mass,
fewer survey galaxies reside in quasar-host halos and repeated episodes
are concentrated into larger bubbles, reducing the small-scale signal.
At low thresholds, the quasar contribution is diluted relative to
the galaxy field.
\end{separationchanges}

\begin{figure}[htbp]
\centering
\includegraphics[width=\linewidth]{figures/SNR_history_gas_comparison.pdf}
\caption{\seprev{Dependence of the helium-amplitude SNR on reionization
history at $t_q=10^6$ yr. Survey columns, gas assumptions in the two rows,
axis matching, covariance, and hatched host-mass interval are the same as
in Fig.~\ref{fig:SNR}. Solid curves use $\alpha=2$, $\bar C=4.5$
($z_{\rm end}\simeq2.7$). Colored bands span the six sampled
$(\alpha,\bar C)$ histories satisfying $2.5\le z_{\rm end}\le3.0$;
they are model ranges, not statistical confidence intervals.
Every point in the lower panels uses its own helium template and
gas-amplitude Fisher fit.}}
\label{fig:snr_history}
\end{figure}

\begin{separationchanges}
Figure~\ref{fig:snr_history} compares histories that satisfy the same
completion-redshift criterion. From the sampled grid
$\alpha\in\{1.4,1.7,2.0,2.3\}$ and $\bar C\in\{1,2,3,4,5\}$,
the retained $(\alpha,\bar C)$ pairs are
$(2,2)$, $(2,3)$, $(2,4)$, $(2,5)$, $(2.3,1)$, and $(2.3,2)$.
The solid curve uses a rounded reference slope $\alpha=2$ and
$\bar C=4.5$, chosen to give $z_{\rm end}\simeq2.7$ in our model;
this pair is a reference history, not a joint best-fit estimate.
Changing the spectral slope and clumping
factor changes the helium spectrum and its redshift evolution, including
its overlap with the gas templates. The history with the largest
known-gas SNR need not give the largest marginalized SNR.
Neither set of bands
marginalizes over the physical parameters spanning the band.
\end{separationchanges}

'''


DISCUSSION = r'''\seprev{Separating reionization from ordinary gas depends on which gas
properties are allowed to vary. For the optimistic benchmark, allowing
independent one- and two-halo amplitudes in six $\Delta z=0.5$ bins
reduces the SNR from $@@MM_FIXED@@$ to $@@MM_MARG@@$ for MegaMapper/CMB-HD,
from $@@VRO_FIXED@@$ to $@@VRO_MARG@@$ for VRO/ASO goal, and from
$@@ASO_FIXED@@$ to $@@ASO_MARG@@$ for MegaMapper/ASO goal.
The intermediate gas assumptions and finer redshift freedoms are shown
in Sec.~\ref{sec:gas_fisher}. Figures~\ref{fig:SNR} and
\ref{fig:snr_history} extend the known-gas and binned-gas comparison
across the lifetime, host-mass, and allowed-history scans, recomputing
the Fisher projection for every model. A single suppression factor
from the optimistic benchmark would not capture this dependence.
These are conditional helium-amplitude forecasts with fixed
gas-profile and reionization-template shapes. Changes to gas-profile
shapes, galaxy occupations, velocity normalization, and the physical
quasar parameters would require additional nuisance directions or a joint
physical-parameter analysis.}

'''


def adopt_model_scan_fisher(text):
    """Replace fixed-gas-only scans with the validated per-model comparison."""
    reports = verified_reports()
    rows = reports['grid']['results']

    def row_at(lifetime, mass=1e12):
        selected = [row for row in rows if row['log10_tq_yr'] == lifetime
                    and abs(row['mass_msun'] / mass - 1) < 1e-10]
        assert len(selected) == 1
        return selected[0]

    def sn(row, case, scenario):
        return row['fisher'][case][scenario]['snr']

    tokens = {}
    for case, short in zip(CASES, ('MM', 'VRO', 'ASO')):
        for scenario, label in [('fixed', 'FIXED'), ('binned_split', 'MARG')]:
            tokens[f'{short}_{label}'] = f'{sn(row_at(4), case, scenario):.2f}'
            tokens[f'T6_{short}_{label}'] = f'{sn(row_at(6), case, scenario):.2f}'

    def fill(value):
        for name, replacement in tokens.items():
            value = value.replace('@@' + name + '@@', replacement)
        assert '@@' not in value
        return value

    start = text.index(r'\subsection{Fixed-gas SNR across quasar models}')
    end = text.index('\\begin{separationchanges}\nFor comparison, Table', start)
    text = text[:start] + fill(SCAN_SECTION) + text[end:]
    text = text.replace(r'\ref{fig:mm_aso_snr}', r'\ref{fig:snr_history}')

    # State both gas assumptions for the lifetime range quoted up front.
    def span(case, scenario):
        lifetime_rows = rows + reports['fiducial']['results']
        values = [sn(row, case, scenario) for row in lifetime_rows
                  if row['log10_tq_yr'] == 6 and 1e12 <= row['mass_msun'] <= 1e13]
        return f'${min(values):.2f}$--${max(values):.2f}$'

    start = text.index('For the longer episodic lifetime $t_q=10^6$ yr,')
    end = text.index(' These forecasts use primary-source galaxy prescriptions', start)
    intro = (
        r'For the longer episodic lifetime $t_q=10^6$ yr, motivated by proximity-zone '
        r'measurements, exploring $10^{12}\le M_e/M_\odot\le10^{13}$ at the same '
        r'spectral slope and clumping factor gives known-gas SNRs of '
        + span('mm_hd', 'fixed') + ' for MegaMapper/CMB-HD and '
        + span('vro_aso', 'fixed') + ' for VRO/ASO goal. The corresponding '
        r'gas-marginalized ranges are ' + span('mm_hd', 'binned_split') + ' and '
        + span('vro_aso', 'binned_split') + ', respectively.'
    )
    text = text[:start] + intro + text[end:]

    # The combined-signal table is a separate detection benchmark.
    old = ('The helium-only\nSNR instead measures the added reionization contribution relative to a known\n'
           'gas baseline. Neither quantity marginalizes over gas-model parameters.')
    new = (r'The helium-only column assumes known gas.' '\n'
           r'Gas-marginalized helium SNRs appear in the lower rows of' '\n'
           r'Figs.~\ref{fig:SNR} and \ref{fig:snr_history}; a large total SNR' '\n'
           r'does not establish helium--gas separation.')
    assert old in text
    text = text.replace(old, new)
    old = 'Survey combination & Gas only & Helium only & Total'
    assert old in text
    text = text.replace(old, 'Survey combination & Gas only & Helium (known gas) & Total')
    old = ('The gas spectrum is the Sorini one- plus two-halo model of\n'
           'App.~\\ref{App:pgetot}.')
    assert old in text
    text = text.replace(old, 'All amplitudes are fixed; no column marginalizes over gas parameters.\n' + old)

    start = text.index(r'\seprev{Separating reionization from ordinary gas depends on which gas')
    end = text.index(r'\section{Acknowledgements}', start)
    text = text[:start] + fill(DISCUSSION) + text[end:]

    # Repeated lifetime and host-mass discussion now identifies the gas treatment.
    start = text.index(r'Figure~\ref{fig:SNR} illustrates how lifetime sensitivity depends')
    end = text.index('\n', start)
    ratios = {}
    for case, label in [('mm_hd', 'MM'), ('vro_aso', 'VRO')]:
        for scenario, short in [('fixed', 'FIXED'), ('binned_split', 'MARG')]:
            ratios[f'{label}_{short}'] = sn(row_at(4), case, scenario) / sn(row_at(7), case, scenario)
    paragraph = (
        r'Figure~\ref{fig:SNR} illustrates how lifetime sensitivity depends on the bubble '
        r'population, survey weighting, and gas treatment. Larger bubbles suppress '
        r'small-scale power through the window function. At $M_e=10^{12}M_\odot$, '
        r'reducing the episodic lifetime from $10^7$ to $10^4$ yr raises the known-gas '
        f'SNR by factors of ${ratios["MM_FIXED"]:.1f}$ for MegaMapper/CMB-HD and '
        f'${ratios["VRO_FIXED"]:.1f}$ for VRO/ASO goal; after gas marginalization '
        f'the factors are ${ratios["MM_MARG"]:.1f}$ and ${ratios["VRO_MARG"]:.1f}$, respectively.'
    )
    text = text[:start] + paragraph + text[end:]
    text = text.replace(
        r'In Fig.~\ref{fig:SNR}, both optimistic curves peak at the sampled threshold',
        r'In the known-gas panels of Fig.~\ref{fig:SNR}, the optimistic curves for '
        r'MegaMapper/CMB-HD and VRO/ASO goal peak at the sampled threshold')
    for stale in ('have not been extrapolated to other quasar models',
                  'not extrapolated to these other quasar models',
                  'continue to assume a known gas contribution',
                  'Fixed-gas SNR across quasar models'):
        assert stale not in text, stale
    return text
