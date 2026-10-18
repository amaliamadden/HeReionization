"""Build the main Fisher manuscript from the archived pre-Fisher source.

Run after analysis.foreground_forecasts and analysis.aso_goal_figures
--foregrounds (which reuse the earlier validated forecasts). Build paper/draft new.tex with latexmk, then
use --package to snapshot its complete editable TeX sources.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import zipfile

from analysis.advanced_so_manuscript import ASO_BIB, add_advanced_so

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT/'paper'
OUT = ROOT/'output/fisher_forecast'
SOURCE = PAPER/'old notes/draft pre-fisher.tex'
TARGET = PAPER/'draft new.tex'

SECTION = r'''
\subsection{Fisher forecasts with uncertain ordinary gas}
\label{sec:gas_fisher}

\begin{separationchanges}
We forecast the amplitude of the helium-reionization contribution while
marginalizing over ordinary-gas amplitudes. Let $R_i(z)$ denote the fiducial
reionization spectrum, including its one- and two-halo terms, and let
$G_i^{\rm 1h}(z)$ and $G_i^{\rm 2h}(z)$ denote the original Sorini gas terms
in wavenumber bin $i$. Our model is
\begin{equation}
 \mu_i(z)=A_{\rm He}R_i(z)
       +a_{\rm 1h}(z)G_i^{\rm 1h}(z)+a_{\rm 2h}(z)G_i^{\rm 2h}(z).
 \label{eq:fisher_gas_model}
\end{equation}
All amplitudes have fiducial value one. The single-amplitude model ties
$a_{\rm 1h}=a_{\rm 2h}=a_g$; the fixed-gas model holds both at one.
$A_{\rm He}$ is a single amplitude across wavenumber and redshift.
The reionization history and spectral shape, cosmology, galaxy occupation,
large-scale velocity normalization, and gas-profile shapes are held fixed.
Thus $A_{\rm He}$ tests the presence of a specified reionization spectrum;
it is not a forecast of a quasar lifetime or host-mass uncertainty.

We use a Gaussian likelihood with the fiducial covariance of
Eqs.~\ref{eq:SNR} and \ref{eq:Pge_error}, held fixed as the amplitudes vary:
\begin{equation}
 -2\ln\mathcal L=(\boldsymbol d-\boldsymbol\mu)^T
 \mathbf C^{-1}(\boldsymbol d-\boldsymbol\mu)+{\rm const}.
 \label{eq:fisher_gas_likelihood}
\end{equation}
Writing $W_i(z)$ for the inverse-variance density multiplying
$(P_{ge}^{\rm fid})^2$ in Eq.~\ref{eq:SNR}, the Fisher matrix is
\begin{equation}
 F_{\alpha\beta}=\sum_i\int dz\,W_i(z)
 \frac{\partial\mu_i(z)}{\partial\theta_\alpha}
 \frac{\partial\mu_i(z)}{\partial\theta_\beta},\qquad
 \sigma(A_{\rm He})=\sqrt{(F^{-1})_{A_{\rm He}A_{\rm He}}}.
 \label{eq:fisher_gas_matrix}
\end{equation}
We use the same wavenumber bins, redshift samples, and quadrature as
the headline forecast over $2\le z\le5$.
The spectra are not averaged over redshift before forming $F$.
No external gas-amplitude priors or positivity bounds are imposed.
We retain the survey assumptions of Sec.~\ref{sec:exp_params}, including
the neglect of photometric-redshift errors for VRO.

For fiducial $A_{\rm He}=1$, the marginalized SNR is
$1/\sigma(A_{\rm He})$. Equivalently, writing $\boldsymbol\eta$ for the
free gas amplitudes, analytic marginalization gives
\begin{equation}
 {\rm SNR}_{\rm marg}^2=F_{AA}
 -F_{A\eta}F_{\eta\eta}^{-1}F_{\eta A},\qquad A\equiv A_{\rm He}.
 \label{eq:fisher_gas_schur}
\end{equation}
This is the information left after projecting the reionization template
away from the gas-amplitude directions in the inverse-covariance metric
\cite{TaylorKitching2010}. With linear amplitude parameters and fixed
Gaussian covariance, this projection and the joint Fisher calculation
give the same uncertainty. In the fixed-gas limit, $F_{AA}$ reproduces
the original helium-only SNR squared in Eq.~\ref{eq:SNR}.

We compare amplitudes shared over the full redshift range with amplitudes
that vary independently in six bins of width $\Delta z=0.5$, with edges
$z=2,2.5,\ldots,5$. Within each bin an amplitude rescales its fiducial
Sorini term at every redshift sample; the term's shape and its predicted
evolution within the bin are retained. The model with independent
one- and two-halo amplitudes in every bin has 12 gas nuisance parameters,
in addition to $A_{\rm He}$. These freedoms allow the relative strength
and redshift evolution of the two gas terms to vary.

Table~\ref{tab:gas_fisher} gives the results for the optimistic model
($M_e=10^{12}M_\odot$, $t_q=10^4$ yr, $\alpha=2.3$, $\bar C=2$).
The fixed-gas values are $@@MM_FIXED@@$ for MegaMapper/CMB-HD and
$@@VRO_FIXED@@$ for VRO/CMB-SO. A single shared gas amplitude changes
these to $@@MM_TOTAL@@$ and $@@VRO_TOTAL@@$; allowing separate shared
one- and two-halo amplitudes gives $@@MM_SPLIT@@$ and $@@VRO_SPLIT@@$.
These models retain the fiducial gas evolution across the full redshift
range. Allowing the two amplitudes to vary independently in each
redshift bin gives $@@MM_BIN@@$ and $@@VRO_BIN@@$, corresponding to
$\sigma(A_{\rm He})=@@MM_SIGMA@@$ and $@@VRO_SIGMA@@$.
Figure~\ref{fig:gas_fisher} shows how the information accumulates with
the maximum included wavenumber, refitting the nuisance parameters
at each cutoff.

The chosen redshift freedom is part of the forecast assumption.
For independent one- and two-halo amplitudes in bins of width
$\Delta z=0.25$, the SNRs become $@@MM_FINE@@$ and $@@VRO_FINE@@$.
Allowing a separate pair at each original redshift sample gives
$@@MM_NODE@@$ and $@@VRO_NODE@@$. Gas-amplitude marginalization therefore
has a stronger effect for VRO/CMB-SO in this model.
These calculations quantify uncertainty within the specified gas-template
family; they do not include arbitrary changes to the profiles or
wavenumber dependence, or a joint fit of the physical quasar parameters.
\end{separationchanges}

\begin{table}[htbp]
\centering
\color{separationrevision}
\setlength{\tabcolsep}{5pt}
\renewcommand{\arraystretch}{1.12}
\begin{tabular}{lcrrrr}
\toprule
 & & \multicolumn{2}{c}{MegaMapper/CMB-HD} & \multicolumn{2}{c}{VRO/CMB-SO} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
Gas-amplitude freedom & $N_{\rm gas}$ & SNR & $\sigma(A_{\rm He})$ & SNR & $\sigma(A_{\rm He})$ \\
\midrule
@@TABLE_ROWS@@
\bottomrule
\end{tabular}
\caption{\seprev{Fisher forecasts for the amplitude of the optimistic
helium-reionization template using the full headline mode range,
$2\le z\le5$ and $0.01\le k_S\le3\,{\rm Mpc}^{-1}$.
$N_{\rm gas}$ is the number of free gas amplitudes; all cases also fit
$A_{\rm He}$. Shared amplitudes are common to all redshifts.
The bin-dependent cases use six $\Delta z=0.5$ bins. The original Sorini
one- and two-halo spectra and the fiducial covariance are the same in
every row. The quoted SNR is $1/\sigma(A_{\rm He})$, not the significance
of the total gas-plus-reionization spectrum.}}
\label{tab:gas_fisher}
\end{table}

\begin{figure}[htbp]
 \centering
 \sepfigure{figures/fisher_gas_forecast.pdf}
 \caption{\seprev{Cumulative Fisher SNR for the helium-reionization amplitude
in MegaMapper/CMB-HD (left) and VRO/CMB-SO (right), using the optimistic
model and the full redshift range $2\le z\le5$. Each point includes
all wavenumber bins from $k_S=0.01\,{\rm Mpc}^{-1}$ to the indicated
upper bin edge, with gas amplitudes marginalized using those same modes.
Black holds the gas fixed. Blue varies a common amplitude for the
Sorini sum; orange varies its one- and two-halo amplitudes independently.
Solid colored curves share amplitudes across redshift; dashed curves
allow independent amplitudes in each $\Delta z=0.5$ bin.
Endpoints correspond to Table~\ref{tab:gas_fisher}.}}
 \label{fig:gas_fisher}
\end{figure}

'''

BIB = r'''@article{TaylorKitching2010,
  author = {Taylor, A. N. and Kitching, T. D.},
  title = {Analytic methods for cosmological likelihoods},
  journal = {Mon. Not. Roy. Astron. Soc.},
  volume = {408},
  pages = {865--875},
  year = {2010},
  doi = {10.1111/j.1365-2966.2010.17201.x},
  eprint = {1003.1136},
  archivePrefix = {arXiv},
  primaryClass = {astro-ph.CO}
}
'''


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def replace_once(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f'Expected exactly one occurrence: {before[:100]}')
    return text.replace(before, after, 1)


def build():
    report = json.loads((OUT/'results.json').read_text())
    assert report['complete']
    original = {str(p.relative_to(ROOT)): digest(p) for p in
                [SOURCE, PAPER/'main.bib']}
    mm, vro = [report['cases'][c]['forecasts'] for c in ('mm_hd', 'vro_so')]
    values = {}
    for prefix, case, forecasts in [('MM', 'mm_hd', mm), ('VRO', 'vro_so', vro)]:
        for label, scenario in [('FIXED', 'fixed'), ('TOTAL', 'shared_total'), ('SPLIT', 'shared_split'), ('BIN', 'binned_split')]:
            values[f'{prefix}_{label}'] = f"{forecasts[scenario]['snr']:.2f}"
        values[f'{prefix}_SIGMA'] = f"{forecasts['binned_split']['sigma_A_He']:.3f}"
        sensitivity = report['cases'][case]['redshift_bin_sensitivity']
        values[f'{prefix}_FINE'] = f"{sensitivity['0.25']['snr']:.2f}"
        values[f'{prefix}_NODE'] = f"{sensitivity['each_redshift_node']['snr']:.2f}"
    rows = []
    for label, scenario in [('Fixed', 'fixed'), ('One shared amplitude', 'shared_total'),
                            ('Separate 1h and 2h, shared', 'shared_split'),
                            ('One amplitude per redshift bin', 'binned_total'),
                            ('Separate 1h and 2h per redshift bin', 'binned_split')]:
        a, b = mm[scenario], vro[scenario]
        rows.append(f"{label} & {a['nuisance_count']} & {a['snr']:.2f} & {a['sigma_A_He']:.4f} & {b['snr']:.2f} & {b['sigma_A_He']:.4f} " + r'\\')
    values['TABLE_ROWS'] = '\n'.join(rows)
    section = SECTION
    for key, value in values.items():
        section = section.replace(f'@@{key}@@', value)
    assert '@@' not in section
    text = SOURCE.read_text()
    text = replace_once(text, r'\title{Morphology of Helium Reionization via the kSZ Effect}',
        r'\preprint{Fisher forecast draft -- 17 October 2026}'+'\n'+r'\title{Morphology of Helium Reionization via the kSZ Effect}')
    text = replace_once(text,
        r'For the most optimistic models consistent with observational constraints, we forecast that CMB-SO+VRO could reach ${\rm SNR}\sim 6$ and CMB-HD+MegaMapper ${\rm SNR}\sim 11$.',
        r'\seprev{For our optimistic model, a known ordinary-gas contribution gives ${\rm SNR}\simeq11.2$ for CMB-HD+MegaMapper and $5.8$ for CMB-SO+VRO. A Fisher forecast marginalizing over independent Sorini one- and two-halo gas amplitudes in six redshift bins of width $\Delta z=0.5$ gives ${\rm SNR}\simeq9.1$ and $2.6$, respectively, with the gas-profile and reionization shapes held fixed.}')
    # Repair a pre-existing missing space from the archived source.
    text = text.replace('complementingLyman-', 'complementing Lyman-')
    text = replace_once(text,
        'We also examine the separation of these contributions using simple fits to the gas signal.',
        r'\seprev{We quantify gas uncertainty with a Fisher forecast of the reionization amplitude. Marginalizing over independent one- and two-halo Sorini amplitudes in each of six $\Delta z=0.5$ bins gives ${\rm SNR}\simeq9.1$ and $2.6$, respectively, for the optimistic model. This calculation retains the fiducial shapes of both gas terms and does not marginalize over the physical quasar parameters.}')
    start = text.index(r'\seprev{We next examine how effectively the reionization component')
    end = text.index(r'\subsection{Detection SNR}', start)
    text = text[:start]+section+text[end:]
    text = replace_once(text, r'\subsection{Detection SNR}', r'\subsection{Fixed-gas SNR across quasar models}')
    text = replace_once(text, '\\label{sec:snr}\n', '\\label{sec:snr}\n'+r'''
\seprev{We next vary the physical quasar-model parameters while holding the
ordinary-gas contribution fixed. These curves provide a reference for
the gas-marginalized optimistic-model forecast in
Sec.~\ref{sec:gas_fisher}; the marginalized values in
Table~\ref{tab:gas_fisher} have not been extrapolated to other quasar models.}
''')
    start = text.index(r'\seprev{Separating reionization from ordinary gas is an additional challenge.')
    end = text.index(r'\section{Acknowledgements}', start)
    text = text[:start]+r'''\seprev{Separating reionization from ordinary gas depends on which gas
properties are allowed to vary. The Fisher calculation in
Sec.~\ref{sec:gas_fisher} quantifies this dependence for the optimistic
model using the original Sorini one- plus two-halo spectrum.
A single amplitude shared across redshift leaves the headline SNR nearly
unchanged. Allowing independent one- and two-halo amplitudes in each
$\Delta z=0.5$ bin reduces the forecast from $11.22$ to $9.11$ for
MegaMapper/CMB-HD and from $5.81$ to $2.64$ for VRO/CMB-SO.
Finer redshift freedom reduces these values further
(Sec.~\ref{sec:gas_fisher}). These are conditional forecasts for a
specified reionization template and gas-shape family. Changes to gas-profile
shapes, galaxy occupations, velocity normalization, and the physical
quasar parameters would require additional nuisance directions or a joint
physical-parameter analysis. The forecasts for other quasar models in
Fig.~\ref{fig:SNR} continue to assume a known gas contribution.}

'''+text[end:]
    text = add_advanced_so(text)
    from analysis.aso_goal_manuscript import adopt_aso_goal
    text = adopt_aso_goal(text)
    from analysis.foreground_manuscript import adopt_foregrounds, BIB as FOREGROUND_BIB
    text = adopt_foregrounds(text)
    from analysis.model_scan_fisher_manuscript import adopt_model_scan_fisher
    text = adopt_model_scan_fisher(text)
    from analysis.halo_component_manuscript import adopt_halo_components
    text = adopt_halo_components(text)
    from analysis.halo_history_manuscript import adopt_halo_histories
    text = adopt_halo_histories(text)
    from analysis.fisher_review_manuscript import apply_review_corrections
    text = apply_review_corrections(text)
    from analysis.forecast_structure_manuscript import consolidate_forecasts
    text = consolidate_forecasts(text)
    from analysis.concise_forecasts_manuscript import shorten_forecasts
    text = shorten_forecasts(text)
    from analysis.mean_ionization_manuscript import adopt_mean_ionization
    text = adopt_mean_ionization(text)
    from analysis.shared_background_manuscript import adopt_shared_background
    text = adopt_shared_background(text)
    from analysis.section_vi_review_manuscript import review_section_vi
    text = review_section_vi(text)
    from analysis.three_row_components_manuscript import adopt_three_row_components
    text = adopt_three_row_components(text)
    text = replace_once(text, r'\bibliography{main}', r'\bibliography{main,fisher_forecast}')
    assert 'gas_fit_residual' not in text and 'gas_separation_simple' not in text
    TARGET.write_text(text)
    (PAPER/'fisher_forecast.bib').write_text(BIB + '\n' + ASO_BIB + '\n' + FOREGROUND_BIB)
    figure = ROOT/report['figure']
    assert digest(figure) == report['figure_sha256']
    shutil.copy2(figure, PAPER/'figures/fisher_gas_forecast.pdf')
    assert all(digest(ROOT/p) == h for p, h in original.items())
    manifest = dict(base_files_unchanged=original, draft=str(TARGET.relative_to(ROOT)),
                    draft_sha256=digest(TARGET), analysis_sha256=digest(OUT/'results.json'),
                    changes=['Replace illustrative gas-fit residual section and figure with full-range Fisher forecasts.',
                             'Add five gas-amplitude scenarios, cumulative-information figure, and redshift-freedom sensitivity.',
                             'Update abstract, introduction and discussion; preserve fixed-gas model scan and gas appendix.',
                             'Add Advanced SO Table 1 sensitivities, reference, and full-range gas Fisher comparison.'],
                    advanced_so_input='output/advanced_so_comparison/results.json',
                    advanced_so_input_sha256=digest(ROOT/'output/advanced_so_comparison/results.json'))
    manifest['aso_photoz_input']='output/aso_goal_photoz/results.json'
    manifest['aso_photoz_input_sha256']=digest(ROOT/manifest['aso_photoz_input'])
    manifest['foreground_input']='output/aso_foregrounds/results.json'
    manifest['foreground_input_sha256']=digest(ROOT/manifest['foreground_input'])
    manifest['model_scan_fisher_inputs']={
        str(p.relative_to(ROOT)):digest(p)
        for p in sorted((ROOT/'output/aso_foregrounds').glob('scan_fisher_*.json'))}
    manifest['model_scan_figure_manifest']='output/aso_foregrounds/model_scan_figure_manifest.json'
    manifest['model_scan_figure_manifest_sha256']=digest(ROOT/manifest['model_scan_figure_manifest'])
    manifest['halo_component_input']='output/halo_component_snr/results.json'
    manifest['halo_component_input_sha256']=digest(ROOT/manifest['halo_component_input'])
    manifest['halo_component_scan_input']='output/halo_component_snr/scan_results.json'
    manifest['halo_component_scan_input_sha256']=digest(ROOT/manifest['halo_component_scan_input'])
    manifest['halo_component_manuscript']='analysis/halo_component_manuscript.py'
    manifest['halo_component_manuscript_sha256']=digest(ROOT/manifest['halo_component_manuscript'])
    manifest['halo_component_figure_manifest']='output/halo_component_snr/figure_manifest.json'
    manifest['halo_component_figure_manifest_sha256']=digest(ROOT/manifest['halo_component_figure_manifest'])
    manifest['halo_history_input']='output/halo_component_snr/history_scan_results.json'
    manifest['halo_history_input_sha256']=digest(ROOT/manifest['halo_history_input'])
    manifest['halo_history_manuscript']='analysis/halo_history_manuscript.py'
    manifest['halo_history_manuscript_sha256']=digest(ROOT/manifest['halo_history_manuscript'])
    manifest['halo_history_figure_manifest']='output/halo_component_snr/history_figure_manifest.json'
    manifest['halo_history_figure_manifest_sha256']=digest(ROOT/manifest['halo_history_figure_manifest'])
    manifest['review_corrections']='analysis/fisher_review_manuscript.py'
    manifest['review_corrections_sha256']=digest(ROOT/manifest['review_corrections'])
    manifest['forecast_structure']='analysis/forecast_structure_manuscript.py'
    manifest['forecast_structure_sha256']=digest(ROOT/manifest['forecast_structure'])
    manifest['concise_forecasts']='analysis/concise_forecasts_manuscript.py'
    manifest['concise_forecasts_sha256']=digest(ROOT/manifest['concise_forecasts'])
    manifest['mean_ionization']='analysis/mean_ionization_manuscript.py'
    manifest['mean_ionization_sha256']=digest(ROOT/manifest['mean_ionization'])
    manifest['shared_background']='analysis/shared_background_manuscript.py'
    manifest['shared_background_sha256']=digest(ROOT/manifest['shared_background'])
    manifest['shared_background_results']='output/shared_background/results.json'
    manifest['shared_background_results_sha256']=digest(ROOT/manifest['shared_background_results'])
    manifest['bubble_background_results']='output/shared_background/bubble_components.json'
    manifest['bubble_background_results_sha256']=digest(ROOT/manifest['bubble_background_results'])
    manifest['bubble_background_forecast']='analysis/bubble_background_forecast.py'
    manifest['bubble_background_forecast_sha256']=digest(ROOT/manifest['bubble_background_forecast'])
    manifest['section_vi_review']='analysis/section_vi_review_manuscript.py'
    manifest['section_vi_review_sha256']=digest(ROOT/manifest['section_vi_review'])
    manifest['three_row_components']='output/three_row_components/results.json'
    manifest['three_row_components_sha256']=digest(ROOT/manifest['three_row_components'])
    manifest['three_row_manuscript']='analysis/three_row_components_manuscript.py'
    manifest['three_row_manuscript_sha256']=digest(ROOT/manifest['three_row_manuscript'])
    manifest['builder']='analysis/build_fisher_draft.py'
    manifest['builder_sha256']=digest(ROOT/manifest['builder'])
    manifest['changes']=[
        'Use full-range helium-amplitude Fisher forecasts with the full ordinary-gas background fixed or given one common amplitude.',
        'Adopt ASO Table 1 goal for VRO with Gaussian sigma_z=0.03(1+z), citing Hotinli and the bispectrum photo-z treatment.',
        'Regenerate VRO power-spectrum, redshift, cumulative-Fisher and quasar-model SNR figures.',
        'Add MegaMapper/ASO goal power-spectrum, redshift, cumulative-Fisher and model-scan figures.',
        'Update abstract, introduction, comparison tables and discussion to match the new calculations.',
        'Include fixed tSZ, clustered/Poisson CIB and radio templates in a standard minimum-variance ILC for SO, ASO and CMB-HD; regenerate all affected forecasts and figures.',
        'Use one angular covariance calculation for both surveys, with linear Kaiser RSD on coherent long modes and the near-transverse short-mode approximation.',
        'Introduce the mode integral alongside the spectrum-error equation and reference it when defining the observed-mode Fisher weights.',
        'Fit the helium amplitude and gas nuisance amplitudes separately for every scanned quasar model; present the lifetime/host-mass comparison for all three main surveys.',
        'Plot separate conditional and joint helium-bubble 1h/2h SNRs across the lifetime and host-mass grid; show the lifetime background comparison with normalization fixed or free; omit the former two-row tq=1e6 history figure, use plain gray host-mass shading, and specify ASO goal sensitivity in captions.',
        'Add matching component and two-row background projections at fixed tq=1e4 years, spanning six completion-compatible (alpha,C) histories across seven host masses. These replace the former tq=1e6 history comparison with companions to the retained lifetime figures.',
        'Distinguish correlated bubble structure from the mean-ionization response of the density signal; qualify the fully marginalized forecast as a bubble-template separation test.',
        'Resolve the purple-text review: refresh abundance-matched HOD ranges and lifetime naming, correct conditional-field and restricted-kernel equations, specify the mode cuts and the implementation difference from the Smith prescription, and consolidate repeated methods and interpretation.',
        'Merge the spectrum and gas-separation subsections, integrate all survey combinations into the same figures and Fisher table, and remove the standalone ASO subsection and repeated forecast explanations.',
        'Retain a lifetime background-comparison figure and remove the cumulative Fisher figure, updating references and captions.',
        'Shorten Section VI B onward, remove the redundant total-SNR table and repeated derivations, and round displayed SNRs to one decimal directly from full-precision reports.',
        'Restore Figure 8 panels to their original 0.45 text-width size, with two across and the third centered below.',
        'Discuss the separate bubble components and the additional mean-ionization response of the full kSZ observable.',
        'Simplify helium-background separation to one helium amplitude and one common ordinary-gas background amplitude; remove split-background scenarios from the manuscript and replace their plots with verified shared-background fits.',
        'Combine the forecasts in Table VI with bold, plain-language headings for one shared helium amplitude versus separate helium 1h and 2h amplitudes, signal labels in each row, and an explicit background-treatment column.',
        'Define the general three-amplitude model in Equation 89 and its Fisher errors in Equation 90; distinguish the restricted tied-helium fit from the full fit and omit the duplicate component-model equation.',
        'Merge Sections VI B and C into one subsection covering background separation, bubble-component fits and mean ionization; update cross-references and retain the quasar-model scans as the next subsection.']
    (OUT/'draft_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(TARGET)


def package():
    """Snapshot exactly the TeX inputs referenced by the main manuscript."""
    text = TARGET.read_text()
    figures = set(re.findall(r'\\(?:includegraphics(?:\[[^\]]*\])?|sepfigure)\{([^}]+)\}', text))
    # Ignore the macro's placeholder argument; all concrete figure paths exist.
    figures = {p for p in figures if not p.startswith('#')}
    archive = OUT/'helium_reionization_fisher_source.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        z.write(TARGET, 'draft.tex')
        for name in ['main.bib', 'fisher_forecast.bib', 'h-physrev.bst', *sorted(figures)]:
            z.write(PAPER/name, name)
        z.writestr('BUILD.txt', 'Main Fisher-forecast manuscript.\n\nBuild: latexmk -pdf draft.tex\nRequires a TeX installation with REVTeX 4.2 and the packages listed in draft.tex.\n\nThe pre-Fisher manuscript is preserved in old notes/draft pre-fisher.tex. The Fisher section uses the adopted shape-only Sorini gas templates within the stated halo-mass window, the full headline modes, and fixed fiducial covariance. The long-mode cut is kL_min=0.001 Mpc^-1 and kL_max=kS_bin_min/3, with no separate 0.1 Mpc^-1 cap.\nVRO uses ASO Table 1 goal sensitivity and Gaussian photo-z scatter sigma_z=0.03(1+z), following Hotinli et al. (2023). MegaMapper/ASO goal and MegaMapper/CMB-HD retain the spectroscopic approximation.\nBoth surveys include linear Kaiser RSD in the coherent long-mode galaxy covariance and galaxy-velocity spectrum, retaining the nearly transverse short-mode approximation.\nAll survey combinations include fixed tSZ, clustered/Poisson CIB and simple radio foreground templates in a standard minimum-variance ILC. The assumptions and references are given in the manuscript.\nEquation 89 defines independent helium 1h and 2h amplitudes plus A_bg times the full ordinary-gas background. All three amplitudes are shared across all scales and redshifts; neither background halo term is fitted independently. The lifetime and history figures compare background fixed against one free background amplitude in two rows. The benchmark Fisher table is omitted. Both component scan figures now have three rows: other helium and background fixed, other helium free with background fixed, and both other amplitudes free. Section VI B combines benchmark fits, component and model scans, and mean-ionization interpretation. The cumulative-Fisher figure and total-cross-power SNR table are omitted. Quoted SNRs use one decimal place, while calculation reports retain full precision. Each model retains its independent Fisher fit with its physical history fixed.\nThe halo-component figures show conditional and joint bubble 1h/2h SNR curves across 36 lifetime/host-mass models. The former two-row history-scan figure is omitted. Two matching companion figures hold tq=1e4 years fixed and span six completion-compatible (alpha,C) pairs across seven host masses; every point has new component and gas-nuisance forecasts. Plain gray shading marks the illustrative host-mass interval, and ASO goal sensitivity is specified in the captions. The text distinguishes these fixed-history template forecasts from mean-ionization information in the full kSZ normalization.\n')
    manifest = json.loads((OUT/'draft_manifest.json').read_text())
    assert all(digest(ROOT/p) == h for p, h in manifest['base_files_unchanged'].items())
    manifest.update(source_archive=str(archive.relative_to(ROOT)), source_archive_sha256=digest(archive),
                    figure_count=len(figures), draft_sha256=digest(TARGET))
    (OUT/'draft_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(archive)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--package', action='store_true')
    args = parser.parse_args()
    package() if args.package else build()
