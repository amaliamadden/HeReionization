"""Insert the verified Advanced SO comparison in the separate Fisher draft."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'output/advanced_so_comparison/results.json'

ASO_BIB = r'''@article{SimonsObservatory2025EnhancedLAT,
  author = {Abitbol, M. and others},
  collaboration = {Simons Observatory},
  title = {The Simons Observatory: science goals and forecasts for the enhanced Large Aperture Telescope},
  journal = {JCAP},
  volume = {08},
  pages = {034},
  year = {2025},
  doi = {10.1088/1475-7516/2025/08/034},
  eprint = {2503.00636},
  archivePrefix = {arXiv},
  primaryClass = {astro-ph.IM}
}
'''

SPECS = r'''
\begin{separationchanges}
We also consider Advanced SO (ASO), the enhanced Large Aperture Telescope
survey described in Ref.~\cite{SimonsObservatory2025EnhancedLAT}.
We adopt the baseline and goal temperature depths in its Table~1,
reproduced in Table~\ref{tab:aso_noise}. These describe the completed
survey through 2034, combining three years with the nominal receiver
and six years with the expanded receiver.
For each configuration we combine channels as
$N_\ell^{\rm eff}=(\sum_\nu N_{\ell,\nu}^{-1})^{-1}$ and retain the
same lensed-primary-CMB and kSZ contributions to $C_\ell^{TT}$.
The ASO comparison holds the galaxy sample and overlap
$f_{\rm sky}=0.5$ fixed, so the improvement comes from the changed
instrumental noise. As in our SO calculation, we omit atmospheric
noise and residual foregrounds after component separation.
The results therefore quantify the sensitivity gain within our
noise model; the reference's cosmological forecasts use
foreground-cleaned SO and Planck spectra.
\end{separationchanges}

\begin{table}[htbp]
\centering
\color{separationrevision}
\begin{tabular}{rrrr}
\toprule
Frequency [GHz] & FWHM [arcmin] & \multicolumn{2}{c}{$\Delta_T$ [$\mu{\rm K}\,{\rm arcmin}$]} \\
 & & ASO baseline & ASO goal \\
\midrule
@@NOISE_ROWS@@
\bottomrule
\end{tabular}
\caption{\seprev{Advanced SO channel specifications adopted from
Table~1 of Ref.~\cite{SimonsObservatory2025EnhancedLAT} for the
completed enhanced-LAT survey. Both sensitivity cases use the same beams.}}
\label{tab:aso_noise}
\end{table}

'''

COMPARISON = r'''
\subsubsection{Advanced Simons Observatory}
\label{sec:aso_fisher}

\begin{separationchanges}
We repeat the Fisher calculation for VRO with the ASO specifications
of Table~\ref{tab:aso_noise}, retaining the optimistic helium template,
the full range $2\le z\le5$, and all 56 wavenumber bins.
Only the short-mode temperature covariance changes; the galaxy spectra,
long-mode weights, and gas nuisance templates remain fixed.
These are our helium-reionization forecasts using the instrumental
specifications of Ref.~\cite{SimonsObservatory2025EnhancedLAT}.

Table~\ref{tab:aso_fisher} compares the three CMB configurations.
With ordinary gas fixed, the SNR increases from $@@SO_FIXED@@$ to
$@@ASO_BASE_FIXED@@$--$@@ASO_GOAL_FIXED@@$, a gain of
$@@FIXED_GAIN_MIN@@$--$@@FIXED_GAIN_MAX@@\%$; the corresponding
amplitude errors are $@@ASO_BASE_FIXED_SIGMA@@$--$@@ASO_GOAL_FIXED_SIGMA@@$.
With independent one- and two-halo gas amplitudes in each
$\Delta z=0.5$ bin, the SNR increases from $@@SO_BIN@@$ to
$@@ASO_BASE_BIN@@$--$@@ASO_GOAL_BIN@@$, and
$\sigma(A_{\rm He})$ decreases from $@@SO_BIN_SIGMA@@$ to
$@@ASO_BASE_BIN_SIGMA@@$--$@@ASO_GOAL_BIN_SIGMA@@$.
The relative improvement depends on scale because primary CMB and
kSZ fluctuations remain in the covariance when instrumental noise is
reduced. For example, at $z=3.6$ the ASO goal improves the sensitivity
per mode by about $8\%$ at $k_S=0.42\,{\rm Mpc}^{-1}$ and by a factor
of $2.1$ at $k_S=0.85\,{\rm Mpc}^{-1}$.
The larger improvement after gas marginalization reflects the extra
information available to distinguish the helium and gas templates.
\end{separationchanges}

\begin{table}[htbp]
\centering
\color{separationrevision}
\setlength{\tabcolsep}{5pt}
\renewcommand{\arraystretch}{1.12}
\begin{tabular}{lcrrr}
\toprule
 & & \multicolumn{3}{c}{VRO helium-amplitude SNR} \\
\cmidrule(lr){3-5}
Gas-amplitude freedom & $N_{\rm gas}$ & SO & ASO baseline & ASO goal \\
\midrule
@@FISHER_ROWS@@
\bottomrule
\end{tabular}
\caption{\seprev{Effect of the Advanced SO instrumental sensitivities on
the optimistic-model Fisher forecast over $2\le z\le5$ and
$0.01\le k_S\le3\,{\rm Mpc}^{-1}$, with the same VRO sample and
sky overlap in every column. Gas-amplitude freedoms are those of
Table~\ref{tab:gas_fisher}; redshift-dependent amplitudes use six
$\Delta z=0.5$ bins. Entries give $1/\sigma(A_{\rm He})$.
ASO baseline and goal use Table~\ref{tab:aso_noise}; atmospheric noise
and foreground residuals are omitted in all three configurations.}}
\label{tab:aso_fisher}
\end{table}

'''


def add_advanced_so(text):
    """Insert only the ASO material, preserving the surrounding manuscript."""
    report = json.loads(REPORT.read_text())
    assert report['complete'] and report['verification']['current_so_short_max_relative_difference'] == 0
    for field in ('source_sha256', 'analysis_sha256', 'input_sha256'):
        for path, expected in report[field].items():
            assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest() == expected, path
    assert 'sec:aso_fisher' not in text
    cases = ('so_current', 'aso_baseline', 'aso_goal')
    forecasts = report['gas_marginalization']
    noise_rows = []
    for i, frequency in enumerate(report['frequency_ghz']):
        noise_rows.append(' & '.join(f'{v:g}' for v in (
            frequency, report['aso_beam_arcmin'][i],
            report['aso_depth_uk_arcmin']['aso_baseline'][i],
            report['aso_depth_uk_arcmin']['aso_goal'][i])) + r' \\')
    rows = []
    for label, scenario in [
        ('Fixed', 'fixed'), ('One shared amplitude', 'shared_total'),
        ('Separate 1h and 2h, shared', 'shared_split'),
        ('One amplitude per redshift bin', 'binned_total'),
        ('Separate 1h and 2h per redshift bin', 'binned_split')]:
        values = [forecasts[name][scenario] for name in cases]
        rows.append(f"{label} & {values[0]['nuisance_count']} & " +
                    ' & '.join(f"{v['snr']:.2f}" for v in values) + r' \\')
    tokens = {'FISHER_ROWS': '\n'.join(rows)}
    for prefix, case in zip(('SO', 'ASO_BASE', 'ASO_GOAL'), cases):
        for label, scenario in [('FIXED', 'fixed'), ('BIN', 'binned_split')]:
            item = forecasts[case][scenario]
            tokens[f'{prefix}_{label}'] = f"{item['snr']:.2f}"
            tokens[f'{prefix}_{label}_SIGMA'] = f"{item['sigma_A_He']:.3f}"
    for bound, case in [('MIN', 'aso_baseline'), ('MAX', 'aso_goal')]:
        tokens[f'FIXED_GAIN_{bound}'] = f"{100*(report['total'][case]['helium_snr_gain']-1):.0f}"
    comparison = COMPARISON
    for key, value in tokens.items():
        comparison = comparison.replace(f'@@{key}@@', value)
    specs = SPECS.replace('@@NOISE_ROWS@@', '\n'.join(noise_rows))
    assert '@@' not in comparison + specs
    noise_end = '\\label{tab:CMBnoise}\n\\end{table}\n'
    scan_start = r'\subsection{Fixed-gas SNR across quasar models}'
    assert text.count(noise_end) == text.count(scan_start) == 1
    text = text.replace(noise_end, noise_end + specs, 1)
    text = text.replace(scan_start, comparison + scan_start, 1)
    abstract_end = 'with the gas-profile and reionization shapes held fixed.}'
    assert text.count(abstract_end) == 1
    text = text.replace(abstract_end,
        'with the gas-profile and reionization shapes held fixed. '
        'The baseline and goal sensitivities of Advanced SO raise the '
        r'VRO gas-marginalized forecast to ${\rm SNR}\simeq3.3$--$4.2$ '
        'under the same instrumental-noise model.}', 1)
    discussion_anchor = 'MegaMapper/CMB-HD and from $5.81$ to $2.64$ for VRO/CMB-SO.\n'
    assert text.count(discussion_anchor) == 1
    text = text.replace(discussion_anchor, discussion_anchor +
        r'Using the enhanced-LAT sensitivities of Advanced SO raises the VRO '
        '\n' + r'gas-marginalized SNR to $3.33$--$4.17$ '
        '\n' + r'(Sec.~\ref{sec:aso_fisher}), with the same overlap and gas freedoms.' + '\n', 1)
    text = text.replace('Finer redshift freedom reduces these values further\n',
        'For the original CMB-HD and SO configurations, finer redshift freedom\n'
        'reduces the SNR further\n', 1)
    return text
