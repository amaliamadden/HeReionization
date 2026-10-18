"""Adopt ASO goal and VRO photo-z forecasts in the separate Fisher draft."""
import json
import re
from analysis.aso_goal_forecasts import ROOT, digest, source_provenance
from analysis.aso_photoz_forecasts import OUT

MODE_INTEGRAL = r'''\begin{separationchanges}
For a short-mode bin $i$, let $\mathcal I_i(z)$ denote the product of
the long- and short-mode integrals in Eq.~\ref{eq:SNR}. The measurement
error $\Delta P_{ge,i}=P_{ge}^{\rm fid}/\mathrm{SNR}_i$ is then
\begin{equation}
 \Delta P_{ge,i}=\left[
 A\int\frac{dz}{H(z)}\frac{K_T^2(z)}{12\pi^3}\,
 \mathcal I_i(z)\right]^{-1/2}.
 \label{eq:Pge_error}
\end{equation}
Before including redshift-space distortions or redshift measurement
errors, the mode integral is
\begin{equation}
 \begin{aligned}
 \mathcal I_i(z)={}&
 \left[\int_{k_{L,\min}}^{k_{L,\max,i}}dk_L\,k_L^2
 \frac{P_{gv}^2(k_L,z)}{P_{gg}^{\rm tot}(k_L,z)}\right]\\
 &\times\left[\int_{k_{S,i}^{\min}}^{k_{S,i}^{\max}}dk_S\,k_S
 \frac{1}{P_{gg}^{\rm tot}(k_S,z)C_{k_S\chi(z)}^{TT,\rm tot}}\right].
 \end{aligned}
 \label{eq:mode_integral_no_photoz}
\end{equation}
We impose the squeezed-mode cut $k_{L,\max,i}=k_{S,i}^{\min}/3$
and restrict the short-mode integral to the CMB multipole range used
in the forecast. Larger $\mathcal I_i(z)$ gives greater inverse variance
in Eq.~\ref{eq:Pge_error}.
\end{separationchanges}
'''


def introduce_mode_integral(text):
    """Define the mode integral next to the bandpower error formula."""
    assert r'\label{eq:mode_integral_no_photoz}' not in text
    start = text.index('Similarly, the error bars $\\Delta P_{ge}')
    label = text.index(r'\label{eq:Pge_error}', start)
    end = text.index(r'\end{equation}', label) + len(r'\end{equation}')
    return text[:start] + MODE_INTEGRAL.rstrip() + text[end:]


PHOTOZ = r'''
\begin{separationchanges}
We adopt ASO goal for the VRO figures and also consider MegaMapper
paired with ASO goal. For VRO we now include independent Gaussian
photometric-redshift errors with $\sigma_z=0.03(1+z)$, following
Table~I of Ref.~\cite{Hotinli:2022jna}. The comoving radial scatter is
$\sigma_\chi=c\sigma_z/H(z)$. Following the photo-$z$ treatment in
Sec.~VI of Ref.~\cite{Smith:2018bpn}, define
\begin{align}
 W(k_r,z)&=\exp[-k_r^2\sigma_\chi^2(z)/2],\\
 P_{gg}^{\rm obs}(k,k_r,z)&=W^2(k_r,z)
 [P_{gg}^{\rm tot}(k,z)-1/\bar n_g(z)]+1/\bar n_g(z),\\
 P_{gX}^{\rm obs}(k,k_r,z)&=W(k_r,z)P_{gX}(k,z),\quad X=e,v.
\end{align}
The Poisson shot noise is not damped. In the squeezed triangle,
$k_{Sr}=-k_{Lr}$, so both galaxy legs have the same window with
$k_r=k_L\mu$, where $\mu$ is the long mode's line-of-sight cosine.
For VRO, photometric-redshift scatter generalizes the mode integral
defined in Eq.~\ref{eq:mode_integral_no_photoz}, which enters the
measurement error in Eq.~\ref{eq:Pge_error}, to
\begin{align}
 \mathcal I_i(z)={}&3\int_0^1 d\mu\,\mu^2
 \int^{k_{L,\max,i}}_{k_{L,\min}}dk_L\,k_L^2 P_{gv}^2(k_L,z)
 \int_{k_{S,i}^{\min}}^{k_{S,i}^{\max}}dk_S\,k_S\nonumber\\
 &\times\frac{W^4(k_L\mu,z)}{C_{k_S\chi}^{TT,\rm tot}
 P_{gg}^{\rm obs}(k_L,k_L\mu,z)P_{gg}^{\rm obs}(k_S,k_L\mu,z)}.
 \label{eq:photoz_weight}
\end{align}
The angular normalization recovers Eq.~\ref{eq:mode_integral_no_photoz}
when $\sigma_z=0$. We evaluate this integral at every forecast redshift,
retaining the same squeezed-mode cut and CMB multipole support, and
insert it into Eq.~\ref{eq:Pge_error}. The redshift integrand of
$(\Delta P_{ge,i})^{-2}$ supplies the Fisher inverse-variance density;
integrating it over a redshift bin gives the inverse variance used
in the plotted bandpower averages. Plotted
$P_{ge}$ values refer to the underlying spectrum inferred with this
known window. MegaMapper retains
the spectroscopic, zero-photo-$z$-scatter approximation.
\end{separationchanges}

'''


def main_fisher_section(report):
    from analysis.build_fisher_draft import SECTION
    mm=report['mm_hd'];vro=report['vro_aso'];tokens={}
    for prefix,entry in [('MM',mm),('VRO',vro)]:
        f=entry['forecasts']
        for label,s in [('FIXED','fixed'),('TOTAL','shared_total'),('SPLIT','shared_split'),('BIN','binned_split')]:
            tokens[f'{prefix}_{label}']=f'{f[s]["snr"]:.2f}'
        tokens[f'{prefix}_SIGMA']=f'{f["binned_split"]["sigma_A_He"]:.3f}'
        for label,name in [('FINE','0.25'),('NODE','each_redshift_node')]:
            tokens[f'{prefix}_{label}']=f'{entry["redshift_bin_sensitivity"][name]["snr"]:.2f}'
    labels=[('Fixed','fixed'),('One shared amplitude','shared_total'),('Separate 1h and 2h, shared','shared_split'),('One amplitude per redshift bin','binned_total'),('Separate 1h and 2h per redshift bin','binned_split')]
    rows=[]
    for label,s in labels:
        a,b=mm['forecasts'][s],vro['forecasts'][s]
        rows.append(f'{label} & {a["nuisance_count"]} & {a["snr"]:.2f} & {a["sigma_A_He"]:.4f} & {b["snr"]:.2f} & {b["sigma_A_He"]:.4f} '+r'\\')
    tokens['TABLE_ROWS']='\n'.join(rows);section=SECTION
    for key,value in tokens.items():section=section.replace('@@'+key+'@@',value)
    assert '@@' not in section
    section=section.replace('VRO/CMB-SO','VRO/ASO goal')
    section=section.replace('the neglect of photometric-redshift errors for VRO.',r'the VRO photo-$z$ covariance of Eq.~\ref{eq:photoz_weight}.')
    section=section.replace(
        'Writing $W_i(z)$ for the inverse-variance density multiplying\n'
        '$(P_{ge}^{\\rm fid})^2$ in Eq.~\\ref{eq:SNR}, the Fisher matrix is',
        r'''The weight per unit redshift in Eq.~\ref{eq:Pge_error} is
$W_i(z)=A K_T^2(z)\mathcal I_i(z)/[12\pi^3 H(z)]$.
Using these weights, the Fisher matrix is''')
    section=section.replace('figures/fisher_gas_forecast.pdf','figures/fisher_aso_goal.pdf')
    section=section.replace('in MegaMapper/CMB-HD (left) and VRO/ASO goal (right)',
        'in MegaMapper/CMB-HD (left), VRO/ASO goal (center), and\nMegaMapper/ASO goal (right)')
    section=section.replace(r'Endpoints correspond to Table~\ref{tab:gas_fisher}.',
        r'Endpoints correspond to Tables~\ref{tab:gas_fisher} and \ref{tab:aso_fisher}. VRO includes $\sigma_z=0.03(1+z)$.')
    return section


def comparison_section(cases):
    labels=[('Fixed','fixed'),('One shared amplitude','shared_total'),('Separate 1h and 2h, shared','shared_split'),('One amplitude per redshift bin','binned_total'),('Separate 1h and 2h per redshift bin','binned_split')]
    rows=[]
    for label,s in labels:
        values=[cases[n]['forecasts'][s] for n in ['vro_so','vro_aso_baseline','vro_aso','mm_aso']]
        rows.append(label+' & '+str(values[0]['nuisance_count'])+' & '+' & '.join(f'{v["snr"]:.2f}' for v in values)+r' \\')
    return r'''\subsubsection{Advanced Simons Observatory}
\label{sec:aso_fisher}
\begin{separationchanges}
Table~\ref{tab:aso_fisher} compares SO with the ASO baseline and goal
specifications for the same VRO population and photo-$z$ model.
With gas fixed, the SNR rises from $2.56$ for SO to $2.95$ for ASO
baseline and $3.33$ for ASO goal. With independent one- and two-halo
gas amplitudes in each $\Delta z=0.5$ bin, the corresponding SNRs
are $1.15$, $1.44$, and $1.80$.
Relative to SO, ASO goal therefore raises the SNR by about $30\%$
with gas fixed and $57\%$ with these binned gas freedoms, keeping
the photo-$z$ assumptions fixed.
For ASO goal, including the adopted VRO photo-$z$ scatter reduces the
fixed-gas SNR from $7.59$ to $3.33$ and the binned-gas SNR from $4.17$
to $1.80$. This loss and the instrumental gain are both evaluated
inside the mode and redshift integrals, rather than as uniform
rescalings of the final errors.

MegaMapper/ASO goal gives SNR $8.17$ with gas fixed and $4.49$ after
the same binned gas marginalization. The density, bias, sky overlap,
and spectroscopic assumption are the same as for MegaMapper/CMB-HD;
only the CMB instrumental sensitivity changes. These are our
helium-template forecasts using the ASO channel specifications of
Ref.~\cite{SimonsObservatory2025EnhancedLAT}, under the CMB-noise
assumptions of Sec.~\ref{sec:exp_params}.
\end{separationchanges}
\begin{table}[htbp]
\centering\color{separationrevision}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lcrrrr}
\toprule
 & & \multicolumn{3}{c}{VRO, $\sigma_z=0.03(1+z)$} & MegaMapper \\
Gas-amplitude freedom & $N_{\rm gas}$ & SO & ASO baseline & ASO goal & ASO goal \\
\midrule
'''+ '\n'.join(rows)+r'''
\bottomrule
\end{tabular}
\caption{\seprev{Helium-amplitude Fisher SNR, $1/\sigma(A_{\rm He})$,
for the optimistic model over $2\le z\le5$ and
$0.01\le k_S\le3\,{\rm Mpc}^{-1}$. Gas freedoms match
Table~\ref{tab:gas_fisher}. All VRO columns include the same Gaussian
photo-$z$ scatter; MegaMapper assumes spectroscopic redshifts.
The overlap is $f_{\rm sky}=0.5$ throughout.}}
\label{tab:aso_fisher}
\end{table}

'''


MM_FIGURES=r'''\begin{figure}[htbp]
\centering
\begin{subfigure}{0.44\textwidth}
\includegraphics[width=\linewidth]{figures/pge_reion_mm_aso_goal.pdf}
\end{subfigure}
\begin{subfigure}{0.44\textwidth}
\includegraphics[width=\linewidth]{figures/pge_mm_aso_goal_combined.pdf}
\end{subfigure}
\caption{\seprev{MegaMapper/ASO goal power spectra. Left: reionization
and its one- and two-halo terms. Right: gas plus reionization and gas alone.
Parameters, $3.1<z<4.1$ interval, bins, and inverse-variance averaging
match Fig.~\ref{fig:Pge_grid}. Vertical bars show $1\sigma$ errors.
MegaMapper retains the spectroscopic approximation.}}
\label{fig:mm_aso_pge}
\end{figure}
\begin{figure}[htbp]
\centering
\includegraphics[width=0.45\linewidth]{figures/pge_z_mm_aso_goal.pdf}
\caption{\seprev{Redshift dependence for MegaMapper/ASO goal, with the
two spectral slopes, wavenumber band, and redshift bins of
Fig.~\ref{fig:pge_z_sweep}. Vertical bars show $1\sigma$ errors.}}
\label{fig:mm_aso_z}
\end{figure}
\seprev{Figures~\ref{fig:mm_aso_pge} and \ref{fig:mm_aso_z} give the
corresponding MegaMapper/ASO goal forecasts.}

'''

MM_SCAN=r'''\begin{figure}[htbp]
\centering
\includegraphics[width=\linewidth]{figures/SNR_mm_aso_goal.pdf}
\caption{\seprev{Fixed-gas helium SNR for MegaMapper/ASO goal.
Left: the lifetime scan of the upper panels in Fig.~\ref{fig:SNR}.
Right: the allowed-history scan of its lower panels. The same models
and host-mass samples are recomputed with ASO goal.}}
\label{fig:mm_aso_snr}
\end{figure}
\seprev{Figure~\ref{fig:mm_aso_snr} extends the fixed-gas model scans
to MegaMapper/ASO goal. The marginalized optimistic-model result is
not extrapolated to these other quasar models.}

'''


def adopt_aso_goal(text):
    text = introduce_mode_integral(text)
    report=json.loads((OUT/'results.json').read_text());assert report['complete']
    assert report['sources']==source_provenance()
    assert report['photoz']['sigma_z_over_1pz']==.03
    quoted={'vro_aso':('3.33','1.80'),'vro_so':('2.56','1.15'),
            'vro_aso_baseline':('2.95','1.44'),'mm_aso':('8.17','4.49')}
    for name,expected in quoted.items():
        actual=tuple(f'{report["cases"][name]["forecasts"][s]["snr"]:.2f}' for s in ('fixed','binned_split'))
        assert actual==expected, 'Update the manuscript quotations for changed forecasts: '+name
    for name,h in report['files'].items():assert digest(OUT/name)==h,name
    assert report['photoz_code_sha256']==digest(ROOT/'analysis/photoz_forecast.py')
    figures=json.loads((OUT/'figure_manifest.json').read_text())
    for name,h in figures['outputs'].items():assert digest(ROOT/'paper/figures'/name)==h,name
    cases=report['cases'];cases['mm_hd']=json.loads((ROOT/'output/fisher_forecast/results.json').read_text())['cases']['mm_hd']
    grid=json.loads((OUT/'scan_grid.json').read_text());assert grid['complete'] and grid['source_sha256']==source_provenance()
    def value(t,mass):
        rows=[r for r in grid['results'] if r['log10_tq_yr']==t and abs(r['mass_msun']/mass-1)<1e-10]
        assert len(rows)==1;return rows[0]['snr']['vro_aso']
    lifetime=[r['snr']['vro_aso'] for r in grid['results'] if r['log10_tq_yr']==6 and 1e12<=r['mass_msun']<=1e13]
    span=f'${min(lifetime):.1f}$--${max(lifetime):.1f}$'
    start=text.index(r'\subsection{Fisher forecasts with uncertain ordinary gas}')
    end=text.index(r'\subsection{Fixed-gas SNR across quasar models}',start)
    text=text[:start]+MM_FIGURES+main_fisher_section(cases)+comparison_section(cases)+text[end:]
    text=text.replace('VRO/CMB-SO','VRO/ASO goal').replace('VRO / CMB-SO','VRO / ASO goal')
    for a,b in {'pge_reion_VRO_CMB_SO.pdf':'pge_reion_vro_aso_goal.pdf','pge_VRO_CMB_SO_combined.pdf':'pge_vro_aso_goal_combined.pdf','pge_z_VRO_CMB_SO.pdf':'pge_z_vro_aso_goal.pdf','figures/SNR.pdf':'figures/SNR_aso_goal.pdf'}.items():text=text.replace(a,b)
    start=text.index(r'\seprev{For our optimistic model,');end=text.index(' Such measurements',start)
    text=text[:start]+r'''\seprev{For our optimistic model, a known ordinary-gas contribution
gives ${\rm SNR}\simeq11.2$ for CMB-HD+MegaMapper and $3.3$ for
ASO goal+VRO. Marginalizing over independent Sorini one- and two-halo
gas amplitudes in six $\Delta z=0.5$ bins gives ${\rm SNR}\simeq9.1$
and $1.8$, respectively. The reionization and gas-profile shapes are
held fixed. VRO includes Gaussian photo-$z$ scatter
$\sigma_z=0.03(1+z)$. MegaMapper+ASO goal gives SNR $8.2$ with gas
fixed and $4.5$ after the same gas marginalization.}'''+text[end:]
    text=text.replace(r'Simons Observatory combined with VRO reaches ${\rm SNR}\simeq5.8$',r'Advanced Simons Observatory (ASO), at goal sensitivity, combined with VRO reaches ${\rm SNR}\simeq3.3$')
    text=text.replace('$0.5$--$4.5$, respectively',span+', respectively')
    text=text.replace('neglects photometric-redshift errors',r'includes Gaussian photo-$z$ scatter $\sigma_z=0.03(1+z)$')
    text=text.replace(r'\rev{We neglect redshift-space distortions and photometric-redshift errors.}',r'\rev{We neglect redshift-space distortions. The following spectra are the intrinsic spectra; VRO photometric-redshift errors enter through Eq.~\ref{eq:photoz_weight}.}')
    text=text.replace(r'\rev{This approximation is optimistic for a photometric sample such as VRO; a survey-level forecast should include its redshift-error window and the full angular RSD dependence \cite{Smith:2018bpn}.}',r'\rev{For VRO, we include the Gaussian redshift-error window described below; angular RSD corrections remain omitted \cite{Smith:2018bpn}.}')
    text=text.replace('losses, contamination, and photometric-redshift errors. The VRO forecasts',
        'losses and contamination. We include photometric-redshift scatter\nthrough Eq.~\\ref{eq:photoz_weight}. The VRO forecasts')
    text=text.replace("Modeling VRO's actual selection\nand radial uncertainty remains necessary for a survey-level prediction.",
        "Calibrating VRO's actual selection\nand redshift-error distribution remains necessary for a survey-level prediction.")
    text=text.replace(r'${\rm SNR}\simeq9.1$ and $2.6$, respectively',r'${\rm SNR}\simeq9.1$ and $1.8$, respectively')
    anchor='foreground-cleaned SO and Planck spectra.\n\\end{separationchanges}\n';assert anchor in text
    text=text.replace(anchor,anchor+'\n'+PHOTOZ,1)
    text=text.replace('Rows show VRO/ASO goal and MegaMapper/CMB-HD.','Rows show VRO/ASO goal (including photo-$z$ errors) and MegaMapper/CMB-HD.')
    text=text.replace('Epochs after reionization contribute zero signal but retain their statistical weight.',r'Epochs after reionization contribute zero signal but retain their statistical weight. VRO includes $\sigma_z=0.03(1+z)$.')
    text=text.replace('Columns show MegaMapper/CMB-HD (left) and VRO/ASO goal (right).',r'Columns show MegaMapper/CMB-HD (left) and VRO/ASO goal with $\sigma_z=0.03(1+z)$ (right).')
    text=text.replace('$5.8$ for VRO/ASO goal','$3.3$ for VRO/ASO goal')
    text=text.replace(r'${\rm SNR}\simeq5.8$ for VRO/ASO goal',r'${\rm SNR}\simeq3.3$ for VRO/ASO goal')
    text=text.replace('$4.9$ and $2.7$ for $t_q=10^7$',f'$4.9$ and ${value(7,1e12):.1f}$ for $t_q=10^7$')
    text=text.replace('$1.7$ and $0.85$ for $10^8$',f'$1.7$ and ${value(8,1e12):.2f}$ for $10^8$')
    text=text.replace('$3.1$ and $1.6$ at $5\\times10^{12}',f'$3.1$ and ${value(4,5e12):.1f}$ at $5\\times10^{{12}}')
    text=text.replace('$0.5$--$4.5$\nfor VRO/ASO goal',span+'\nfor VRO/ASO goal')
    text=text.replace('$2.2$ for VRO/ASO goal',f'${value(4,1e12)/value(7,1e12):.1f}$ for VRO/ASO goal')
    anchor='\\begin{separationchanges}\nFor comparison, Table';assert anchor in text
    text=text.replace(anchor,MM_SCAN+anchor,1)
    totalrows=[]
    for name,label in [('vro_aso','VRO/ASO goal'),('mm_aso','MegaMapper/ASO goal')]:
        totalrows.append(label+' & '+' & '.join(f'{cases[name]["total"]["snr"][k]:.0f}' for k in ['gas','helium','total']))
    text=text.replace('VRO/ASO goal & 191 & 6 & 191',totalrows[0]+r' \\'+'\n'+totalrows[1])
    text=text.replace('MegaMapper/CMB-HD and from $5.81$ to $2.64$ for VRO/ASO goal.',
        'MegaMapper/CMB-HD and from $3.33$ to $1.80$ for VRO/ASO goal\nwith the adopted photo-$z$ scatter.')
    start=text.index('Using the enhanced-LAT sensitivities of Advanced SO raises the VRO')
    end=text.index('(Sec.~\\ref{sec:gas_fisher}).',start)
    text=text[:start]+r'''MegaMapper/ASO goal gives $8.17$ and $4.49$ under the same fixed-gas
and binned-gas assumptions (Sec.~\ref{sec:aso_fisher}). Finer redshift
freedom reduces the information further
'''+text[end:]
    assert 'CMB_SO.pdf' not in text and 'figures/SNR.pdf' not in text
    return text
