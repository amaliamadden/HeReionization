"""Update the Fisher draft's noise model, numbers and figures together."""
import json
import re
from analysis.foreground_forecasts import OUT,PHOTO,ROOT,digest,source_provenance
from analysis.aso_goal_manuscript import main_fisher_section,comparison_section

BIB=r'''
@article{Hotinli2021MovingLens,
 author={Hotinli, Selim C. and Smith, Kendrick M. and Madhavacheril, Mathew S. and Kamionkowski, Marc},
 title={Cosmology with the moving lens effect},
 journal={Phys. Rev. D}, volume={104}, pages={083529}, year={2021},
 doi={10.1103/PhysRevD.104.083529}, eprint={2108.02207}, archivePrefix={arXiv}, primaryClass={astro-ph.CO}
}
@article{Dunkley2013Foregrounds,
 author={Dunkley, J. and others},
 title={The Atacama Cosmology Telescope: likelihood for small-scale CMB data},
 year={2013}, eprint={1301.0776}, archivePrefix={arXiv}, primaryClass={astro-ph.CO}
}
@article{Madhavacheril2017Foregrounds,
 author={Madhavacheril, Mathew S. and Battaglia, Nicholas and Miyatake, Hironao},
 title={Fundamental physics from future weak-lensing calibrated Sunyaev-Zel'dovich galaxy cluster counts},
 journal={Phys. Rev. D}, volume={96}, pages={103525}, year={2017},
 doi={10.1103/PhysRevD.96.103525}, eprint={1708.07502}, archivePrefix={arXiv}, primaryClass={astro-ph.CO}
}
'''

NOISE=r'''For all survey combinations we include a simple analytic foreground
covariance and use a standard minimum-variance internal linear combination
(ILC), following the prescription in Appendix~A of
Ref.~\cite{Hotinli2021MovingLens}. Let
$R_{\ell,ij}=\delta_{ij}N_{\ell,i}+F_{\ell,ij}$, where $F$ includes
thermal SZ, clustered and Poisson cosmic infrared background (CIB), and
radio-source power. With $\boldsymbol 1$ denoting unit CMB response,
\begin{equation}
 N_\ell^{\rm ILC}=(\boldsymbol 1^T R_\ell^{-1}\boldsymbol 1)^{-1},
 \qquad C_\ell^{TT,\rm tot}=C_\ell^{TT,\rm lensed}
 +C_\ell^{\rm kSZ,late}+C_\ell^{\rm kSZ,reio}+N_\ell^{\rm ILC}.
 \label{eq:foreground_ilc}
\end{equation}
Thus $N_\ell^{\rm ILC}$ includes both instrumental noise and residual
foreground power; the blackbody CMB and kSZ terms are added only once.
We use the fixed ACT-based templates distributed with \texttt{szar}
\cite{Dunkley2013Foregrounds,Madhavacheril2017Foregrounds}: at 150 GHz
and pivot $\ell=3000$, the tSZ template multiplier and clustered-CIB,
Poisson-CIB, and radio amplitudes are $(5.6,4.9,6.9,3.1)$ in
$\mu{\rm K}^2$. The tSZ shape is the supplied Battaglia template;
$D_\ell\equiv\ell(\ell+1)C_\ell/(2\pi)$ scales as $\ell^{0.8}$
for clustered CIB and $\ell^2$ for both Poisson terms. CIB uses a
modified blackbody with $T_d=24$ K and emissivity index $1.2$; radio
uses intensity spectral index $-0.5$. The tSZ $D_\ell$ is held constant
above the template endpoint $\ell\simeq10020$ up to our existing
CMB support limit $\ell\simeq10815$.
This deliberately simple model uses coherent frequency scaling for each
component, with no tSZ--CIB correlation or extra deprojection constraints.
The radio power law replaces the flux-cut-dependent source counts used
in Ref.~\cite{Hotinli2021MovingLens}; the same fixed foreground model is
used for SO, ASO and CMB-HD. We retain $f_{\rm sky}=0.5$ and omit
atmospheric noise, Galactic emission, and non-Gaussian foreground
covariance or bias. These are approximate foreground-aware forecasts,
not a reproduction of official survey noise curves.
'''


REDSHIFT_SPACE=r'''
\begin{separationchanges}
We adopt ASO goal for the VRO figures and also consider MegaMapper
paired with ASO goal. For VRO we include independent
Gaussian photometric-redshift errors with $\sigma_z=0.03(1+z)$,
following Table~I of Ref.~\cite{Hotinli:2022jna}; for MegaMapper we set
$\sigma_z=0$. The linear Kaiser correction accounts for changes in
apparent galaxy clustering caused by coherent galaxy motions shifting
their observed redshifts. We define the redshift-error window $W$ and
the long-mode Kaiser factor $\mathcal R_L$ by
\begin{align}
 W(k_r,z)&=\exp[-k_r^2\sigma_\chi^2(z)/2],
 \qquad \sigma_\chi=c\sigma_z/H(z),\\
 \mathcal R_L(k_L,\mu,z)&=1+\frac{f(z)}{b_g(k_L,z)}\mu^2,
 \qquad \mu=k_{Lr}/k_L.
\end{align}
Here $f=d\ln D/d\ln a$ is the linear growth rate. We use the same
galaxy bias as in $P_{gv}$: the HOD bias kernel for VRO and the
tabulated large-scale bias for MegaMapper. In the squeezed triangle,
$k_{Sr}=-k_{Lr}$, so both galaxy legs have the same window evaluated at
$k_r=k_L\mu$. The short mode is nearly transverse; we neglect its
redshift-space correction and nonlinear velocity effects. Writing
$N_g(z)=1/\bar n_g(z)$, the observed spectra entering the covariance are
\begin{align}
 P_{gg,L}^{\rm obs}&=W^2[\mathcal R_L^2P_{gg}^{\rm 2h}(k_L,z)
 +P_{gg}^{\rm 1h}(k_L,z)-N_g]+N_g,\\
 P_{gg,S}^{\rm obs}&=W^2[P_{gg}^{\rm tot}(k_S,z)-N_g]+N_g,\\
 P_{gv}^{\rm obs}&=W\mathcal R_L P_{gv}(k_L,z),
 \qquad P_{ge}^{\rm obs}=W P_{ge}(k_S,z).
\end{align}
Here $P_{gg}^{\rm 1h}$ includes $N_g$, as in Eq.~\ref{eq:pgg1h}.
We follow the prescription of Smith et al.~\cite{Smith:2018bpn}, except
that the long-mode Kaiser factor multiplies only the two-halo clustering,
rather than the sum of one- and two-halo clustering in their Eq.~(82).
The redshift-error window
damps both clustering terms. The Poisson
shot noise is neither damped by the redshift-error window nor enhanced
by the Kaiser factor. These corrections generalize the
mode integral defined in Eq.~\ref{eq:mode_integral_no_photoz}, which
enters the measurement error in Eq.~\ref{eq:Pge_error}, to
\begin{align}
 \mathcal I_i(z)={}&3\int_0^1 d\mu\,\mu^2
 \int^{k_{L,\max,i}}_{k_{L,\min}}dk_L\,k_L^2 P_{gv}^2(k_L,z)
 \int_{k_{S,i}^{\min}}^{k_{S,i}^{\max}}dk_S\,k_S\nonumber\\
 &\times\frac{W^4(k_L\mu,z)\mathcal R_L^2(k_L,\mu,z)}
 {C_{k_S\chi}^{TT,\rm tot}P_{gg,L}^{\rm obs}P_{gg,S}^{\rm obs}}.
 \label{eq:photoz_weight}
\end{align}
The angular normalization recovers Eq.~\ref{eq:mode_integral_no_photoz}
when $\mathcal R_L=1$ and $\sigma_z=0$. We evaluate the same expression
for both galaxy surveys at every forecast redshift, retain the same
squeezed-mode cut and CMB multipole support, and insert it into
Eq.~\ref{eq:Pge_error}. We use its redshift-dependent inverse-variance
weights for the Fisher forecasts and for the plotted bandpower means
and uncertainties. Plotted $P_{ge}$ values refer to the underlying
real-space spectrum inferred with these known redshift-space and
redshift-error responses.
\end{separationchanges}

'''


def adopt_redshift_space(text):
    """Apply the shared long-mode RSD model after the historical photo-z stage."""
    from analysis.aso_goal_manuscript import PHOTOZ
    assert text.count(PHOTOZ)==1
    text=text.replace(PHOTOZ,REDSHIFT_SPACE)
    replacements={
        'Assuming that we can take a fixed value of $P_{ge}=P_{ge}^{\\rm fid}$ over a $k_S$ bin, the single bin SNR on $P_{ge}$ is given by:':
        'For intrinsic real-space spectra, assuming a fixed value of $P_{ge}=P_{ge}^{\\rm fid}$ over a $k_S$ bin, the single-bin SNR on $P_{ge}$ is:',
        r'\rev{We neglect redshift-space distortions. The following spectra are the intrinsic spectra; VRO photometric-redshift errors enter through Eq.~\ref{eq:photoz_weight}.}':
        r'\rev{The following spectra are the intrinsic real-space spectra; the long-mode redshift-space correction and photometric-redshift window enter through Eq.~\ref{eq:photoz_weight}.}',
        r'\rev{For VRO, we include the Gaussian redshift-error window described below; angular RSD corrections remain omitted \cite{Smith:2018bpn}.}':
        '',
        r'the VRO photo-$z$ covariance of Eq.~\ref{eq:photoz_weight}.':
        r'the shared redshift-space and photo-$z$ covariance of Eq.~\ref{eq:photoz_weight}.',
        r'Eqs.~\ref{eq:SNR} and \ref{eq:Pge_error}, held fixed as the amplitudes vary:':
        r'Eqs.~\ref{eq:Pge_error} and \ref{eq:photoz_weight}, held fixed as the amplitudes vary:',
        'the original helium-only SNR squared in Eq.~\\ref{eq:SNR}.':
        'the helium-only SNR squared with the same covariance of\nEq.~\\ref{eq:photoz_weight}.',
        r'using Eq.~\ref{eq:SNR}, with the ordinary-gas contribution fixed.':
        r'using Eq.~\ref{eq:SNR} with the mode integral of Eq.~\ref{eq:photoz_weight}, with the ordinary-gas contribution fixed.',
        '$P_{ge}^{\\rm fid}=P_{ge}^{\\rm gas}+P_{ge}^{\\rm reion}$ in Eq.~\\ref{eq:SNR},\nwith the same covariance and mode coverage as Fig.~\\ref{fig:SNR}.':
        '$P_{ge}^{\\rm fid}=P_{ge}^{\\rm gas}+P_{ge}^{\\rm reion}$ in Eq.~\\ref{eq:SNR},\nreplacing its product of mode integrals by $\\mathcal I_i(z)$ from\nEq.~\\ref{eq:photoz_weight}. The covariance and mode coverage match\nFig.~\\ref{fig:SNR}.',
        'photo-$z$ scatter; MegaMapper assumes spectroscopic redshifts.':
        'photo-$z$ scatter; MegaMapper assumes spectroscopic redshifts.\nAll columns include the long-mode Kaiser correction.',
    }
    for old,new in replacements.items():
        assert old in text,old
        text=text.replace(old,new)
    assert 'We neglect redshift-space distortions' not in text
    assert 'angular RSD corrections remain omitted' not in text
    return text


def adopt_foregrounds(text):
    report=json.loads((OUT/'results.json').read_text())
    assert report['complete'] and report['sources']==source_provenance()
    assert report['rsd']['enabled'] is True
    for p,h in report['analysis_sha256'].items():assert digest(ROOT/p)==h,p
    for n,h in report['files'].items():assert digest(OUT/n)==h,n
    figures=json.loads((OUT/'figure_manifest.json').read_text())
    for n,h in figures['outputs'].items():assert digest(ROOT/'paper/figures'/n)==h,n
    c=report['cases']
    def sn(n,s='fixed',digits=2):return f'{c[n]["forecasts"][s]["snr"]:.{digits}f}'
    def nofg_sn(n,s='fixed'):
        return f'{report["no_foreground_rsd"][n]["forecasts"][s]["snr"]:.2f}'
    grid=json.loads((OUT/'scan_grid.json').read_text())
    assert grid['complete'] and grid['foregrounds']
    def value(n,t,m):
        rows=[r for r in grid['results'] if r['log10_tq_yr']==t and abs(r['mass_msun']/m-1)<1e-10]
        assert len(rows)==1;return rows[0]['snr'][n]
    def span(n):
        v=[r['snr'][n] for r in grid['results'] if r['log10_tq_yr']==6 and 1e12<=r['mass_msun']<=1e13]
        return f'${min(v):.1f}$--${max(v):.1f}$'
    for n in ('mm_hd','vro_aso'):
        peak=max((r for r in grid['results'] if r['log10_tq_yr']==4),key=lambda r:r['snr'][n])
        assert peak['mass_msun']==1e12
        assert abs(value(n,4,1e12)/c[n]['forecasts']['fixed']['snr']-1)<1e-9
    # Update the surrounding narrative before inserting newly generated tables.
    for old,new in [('11.2',sn('mm_hd',digits=1)),('3.3',sn('vro_aso',digits=1))]:
        text=text.replace(r'${\rm SNR}\simeq'+old+'$',r'${\rm SNR}\simeq'+new+'$')
    text=text.replace(r'${\rm SNR}\simeq9.1$ and $1.8$, respectively',
                      r'${\rm SNR}\simeq'+sn('mm_hd','binned_split',1)+'$ and $'+sn('vro_aso','binned_split',1)+'$, respectively')
    text=text.replace('0.9$--$7.9$ and $0.3$--$2.6$',span('mm_hd')[1:]+' and '+span('vro_aso'))
    text=text.replace(r'${\rm SNR}\simeq0.9$--$7.9$ for MegaMapper/CMB-HD and $0.3$--$2.6$',
                      r'${\rm SNR}\simeq'+span('mm_hd')[1:]+' for MegaMapper/CMB-HD and '+span('vro_aso'))
    start=text.index(r'\seprev{For our optimistic model,');end=text.index(' Such measurements',start)
    abstract=r'''\seprev{For the most optimistic models here consistent with existing
observations of quasars, we find a known ordinary-gas contribution gives
${\rm SNR}\simeq@@MM@@$ for CMB-HD+MegaMapper
and $@@VRO@@$ for Advanced SO+VRO.
Marginalizing over independent Sorini one- and two-halo gas amplitudes
gives ${\rm SNR}\simeq@@MM_M@@$ and
$@@VRO_M@@$, respectively, with the reionization and gas-profile shapes
held fixed.}'''
    tokens={'MM':sn('mm_hd',digits=1),'VRO':sn('vro_aso',digits=1),'MM_M':sn('mm_hd','binned_split',1),
            'VRO_M':sn('vro_aso','binned_split',1)}
    for k,v in tokens.items():abstract=abstract.replace('@@'+k+'@@',v)
    text=text[:start]+abstract+text[end:]
    start=text.index('For each configuration we combine channels as')
    end=text.index(r'\end{separationchanges}',start)
    text=text[:start]+NOISE+text[end:]
    # Keep the existing comparison-table structure; replace its prose entirely.
    table=comparison_section(c);table=table[table.index(r'\begin{table}'):]
    gain=[100*(c['vro_aso']['forecasts'][s]['snr']/c['vro_so']['forecasts'][s]['snr']-1) for s in ('fixed','binned_split')]
    comparison=r'''\subsubsection{Advanced Simons Observatory}
\label{sec:aso_fisher}
\begin{separationchanges}
Table~\ref{tab:aso_fisher} compares SO, ASO baseline and ASO goal using
the same analytic foreground model, long-mode Kaiser correction, and
VRO photo-$z$ scatter.
Their fixed-gas SNRs are $@@SO@@$, $@@BASE@@$ and $@@GOAL@@$;
allowing independent one- and two-halo gas amplitudes in each
$\Delta z=0.5$ bin gives $@@SO_M@@$, $@@BASE_M@@$ and $@@GOAL_M@@$.
ASO goal improves on SO by about $@@GAIN@@\%$ with gas fixed and
$@@GAIN_M@@\%$ with these binned gas freedoms.
For MegaMapper/ASO goal the corresponding SNRs are $@@MM@@$ and
$@@MM_M@@$. All forecast figures and Fisher weights include Eq.~\ref{eq:foreground_ilc}.
For comparison, omitting the frequency-dependent foreground covariance
would give $@@NOFG_VRO@@$ and $@@NOFG_VRO_M@@$ for VRO/ASO goal, and
$@@NOFG_MM@@$ and $@@NOFG_MM_M@@$ for MegaMapper/ASO goal, with the same
redshift-space, photo-$z$, and gas assumptions.
These comparisons isolate the foreground-cleaning cost within our
fixed-template model; they are not official survey forecasts.
\end{separationchanges}
'''
    tokens={'SO':sn('vro_so'),'BASE':sn('vro_aso_baseline'),'GOAL':sn('vro_aso'),
            'SO_M':sn('vro_so','binned_split'),'BASE_M':sn('vro_aso_baseline','binned_split'),
            'GOAL_M':sn('vro_aso','binned_split'),'GAIN':f'{gain[0]:.0f}','GAIN_M':f'{gain[1]:.0f}',
            'MM':sn('mm_aso'),'MM_M':sn('mm_aso','binned_split'),
            'NOFG_VRO':nofg_sn('vro_aso'),'NOFG_VRO_M':nofg_sn('vro_aso','binned_split'),
            'NOFG_MM':nofg_sn('mm_aso'),'NOFG_MM_M':nofg_sn('mm_aso','binned_split')}
    for k,v in tokens.items():comparison=comparison.replace('@@'+k+'@@',v)
    start=text.index(r'\subsection{Fisher forecasts with uncertain ordinary gas}')
    end=text.index(r'\subsection{Fixed-gas SNR across quasar models}',start)
    text=text[:start]+main_fisher_section(c)+comparison+table+text[end:]
    # Fixed-gas scan quotations, kept at their existing precision.
    text=text.replace('gives SNR $11.2$ for MegaMapper/CMB-HD and $3.3$ for VRO/ASO goal',
                      f'gives SNR ${sn("mm_hd",digits=1)}$ for MegaMapper/CMB-HD and ${sn("vro_aso",digits=1)}$ for VRO/ASO goal')
    text=text.replace('$4.9$ and $1.5$ for $t_q=10^7$',f'${value("mm_hd",7,1e12):.1f}$ and ${value("vro_aso",7,1e12):.1f}$ for $t_q=10^7$')
    text=text.replace('$1.7$ and $0.49$ for $10^8$',f'${value("mm_hd",8,1e12):.1f}$ and ${value("vro_aso",8,1e12):.2f}$ for $10^8$')
    text=text.replace('$3.1$ and $1.0$ at $5\\times10^{12}',f'${value("mm_hd",4,5e12):.1f}$ and ${value("vro_aso",4,5e12):.1f}$ at $5\\times10^{{12}}')
    text=text.replace('factors of $2.3$ for MegaMapper/CMB-HD and $2.2$ for VRO/ASO goal',
        f'factors of ${value("mm_hd",4,1e12)/value("mm_hd",7,1e12):.1f}$ for MegaMapper/CMB-HD and ${value("vro_aso",4,1e12)/value("vro_aso",7,1e12):.1f}$ for VRO/ASO goal')
    for name,label in [('mm_hd','MegaMapper/CMB-HD'),('vro_aso','VRO/ASO goal'),('mm_aso','MegaMapper/ASO goal')]:
        row=label+' & '+' & '.join(f'{c[name]["total"]["snr"][k]:.0f}' for k in ('gas','helium','total'))+r' \\'
        text,count=re.subn(r'^'+re.escape(label)+r' & \d+ & \d+ & \d+ \\\\$',lambda m:row,text,flags=re.M)
        assert count==1,(label,count)
    text=text.replace('from $11.22$ to $9.11$ for\nMegaMapper/CMB-HD and from $3.33$ to $1.80$ for VRO/ASO goal',
        f'from ${sn("mm_hd")}$ to ${sn("mm_hd","binned_split")}$ for\nMegaMapper/CMB-HD and from ${sn("vro_aso")}$ to ${sn("vro_aso","binned_split")}$ for VRO/ASO goal')
    text=text.replace('MegaMapper/ASO goal gives $8.17$ and $4.49$ under the same fixed-gas',
        f'MegaMapper/ASO goal gives ${sn("mm_aso")}$ and ${sn("mm_aso","binned_split")}$ under the same fixed-gas')
    for name in ('vro_aso','mm_aso'):
        for stem in ('pge_reion_','pge_z_'):
            text=text.replace(stem+name+'_goal.pdf',stem+name+'_goal_fg.pdf')
        text=text.replace('pge_'+name+'_goal_combined.pdf','pge_'+name+'_goal_fg_combined.pdf')
    for a,b in {'pge_reion_mm_cmb_hd.pdf':'pge_reion_mm_hd_fg.pdf','pge_MM_CMB_HD_combined.pdf':'pge_mm_hd_fg_combined.pdf',
                'pge_z_MM_CMB_HD.pdf':'pge_z_mm_hd_fg.pdf','fisher_aso_goal.pdf':'fisher_aso_goal_fg.pdf',
                'SNR_aso_goal.pdf':'SNR_aso_goal_fg.pdf','SNR_mm_aso_goal.pdf':'SNR_mm_aso_goal_fg.pdf'}.items():text=text.replace(a,b)
    assert '@@' not in text and '0.9$--$7.9$' not in text
    return adopt_redshift_space(text)
