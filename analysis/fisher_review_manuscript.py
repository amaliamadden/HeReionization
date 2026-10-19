"""Apply the 17 October purple-text review to the final Fisher manuscript.

Run after the survey, component, and history transformations so inherited
prose can be corrected without changing the original manuscript. Forecast
arrays and figures are unchanged. HOD ranges were recomputed from the current
VRO and MegaMapper selections on 301 redshifts over 2 <= z <= 5; see
output/fisher_purple_text_review_evidence.json.
"""


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected one review anchor: {old[:100]!r}")
    return text.replace(old, new, 1)


def adopt_consistent_recombination(text):
    """Keep episode decay and the global history on the same mean density."""
    text = replace_once(text,
        r'\bar n_{e,\rm pre} (1+z)^3 V_q^{\mathrm{eff}}',
        r'\rev{\bar n_e^{\rm ion}(z)} (1+z)^3 V_q^{\mathrm{eff}}')
    start = text.index(r'Here $\bar n_{e,\rm pre}=')
    end = text.index('In the previous section we introduced', start)
    text = text[:start] + r'''\rev{Here
$\bar n_e^{\rm ion}(z)=\bar n_{\rm H}+\bar n_{\rm He}[1+\bar x_{\rm He}(z)]$
is the same evolving comoving electron density used in
Eq.~\ref{eq:dxe_dt}. Each episode recombines in this common mean
background, with $\bar n_{\rm He}V_q^{\rm eff}(t)$ tracking its surviving
ionized helium content. This is a mean-density approximation to
recombination within the bubble.}
''' + text[end:]
    text = replace_once(text,
        r"y(t) \equiv \bar C \mathcal{A}_{\rm B} \, \bar n_{e,\rm pre} \int_0^t dt' \, (1+z')^3.",
        r"\rev{y(t) \equiv \bar C \mathcal{A}_{\rm B} \int_{t_i}^t dt' \, \bar n_e^{\rm ion}(z') (1+z')^3.}")
    text = replace_once(text,
        r'\label{eq:y_def}' + '\n\\end{equation}',
        r'''\label{eq:y_def}
\end{equation}
\rev{Here $z'=z(t')$, and $t_i$ is the initial time at $z_i=6$,
where we set $\bar x_{\rm He}(t_i)=0$ and begin the episode population.
The electron density must remain inside the time integral.}''')
    text = replace_once(text,
        r"\frac{1}{V_q^{\mathrm{eff}}}\int_0^t dt_0 \, " + '\n',
        r"\frac{1}{V_q^{\mathrm{eff}}}\int_{t_i}^t dt_0 \," + '\n')
    text = replace_once(text,
        r'Ideally, this matches the global history $\bar x_{\rm He}(z)$ of Eq.~\ref{eq:dxe_dt}. However, within the halo model (see \S\ref{sec:halo_model}), overlaps are treated differently, giving',
        r'''\rev{Before completion, using the same emissivity, source integration
limits, and recombination background in Eqs.~\ref{eq:dxe_dt} and
\ref{eq:dVq_dt}, this unrescaled volume sum obeys the global evolution
equation with the same zero initial condition. Hence
$x_{\rm micro}(z)=\bar x_{\rm He}(z)$ in the continuum limit; numerical
tables must recover this identity within their integration accuracy.}
However, within the halo model (see \S\ref{sec:halo_model}), overlaps
are treated differently, giving''')
    return text


def apply_review_corrections(text):
    # Preserve the Fisher draft's current journal style on regeneration.
    text = replace_once(text,
        r'\documentclass[preprintnumbers,nofootinbib,superscriptaddress,longbibliography]',
        r'\documentclass[aps,prd,preprintnumbers,nofootinbib,superscriptaddress,longbibliography]')
    text = replace_once(text, r'\linespread{1.15}', r'\linespread{1.1}')

    # HOD definitions and current abundance-matched numerical ranges.
    text = replace_once(text,
        'the mean stellar mass of halos of mass $M$',
        'the median central stellar mass at halo mass $M$')
    text = replace_once(text,
        'the halo mass whose mean stellar mass equals',
        'the halo mass whose median central stellar mass equals')
    text = replace_once(text,
        r'$\sigma_{\log m_*}$ is the scatter in stellar mass at fixed halo mass.',
        r'$\sigma_{\log m_*}$ is the standard deviation of $\log_{10}m_*$ at fixed halo mass.')
    text = replace_once(text,
        r'$\log_{10}(m_*^{\rm thr}/M_\odot)\approx9.3$--$10.7$ and $M_{\rm thr}\approx(0.3$--$1.9)\times10^{12}M_\odot$. Satellite fractions are approximately $8$--$16\%$ at $2\le z\le3$ and $0.6$--$6.3\%$ at $3.5\le z\le5$.',
        r'$\log_{10}(m_*^{\rm thr}/M_\odot)\approx10.2$--$10.8$ and $M_{\rm thr}\approx(1.2$--$2.0)\times10^{12}M_\odot$. Satellite fractions are approximately $7$--$15\%$ at $2\le z\le3$ and $0.5$--$2.4\%$ at $3.5\le z\le5$.')
    text = replace_once(text,
        r'whose locations are drawn from the profile $u_g(M,r)$.}',
        r'whose locations are drawn from the profile $u_g(M,r)$. At fixed halo mass, galaxy occupations and satellite positions are independent of the bubble draws.}')
    text = replace_once(text,
        r'Under the model assumptions in \S\ref{ssec:model_description}, $n_g$ and $n_h$ are related in Fourier space by:',
        r'\seprev{Under the model assumptions in \S\ref{ssec:model_description}, the conditional mean galaxy field at fixed halo realization is}')
    text = replace_once(text,
        r'n_g(\k) = \int dM \, n_h(M,\k) \, \seprev{\tNg(M,k)}.',
        r'\seprev{\big\langle n_g(\k)\,\big|\,n_h\big\rangle = \int dM \, n_h(M,\k) \, \tNg(M,k).}')
    text = replace_once(text,
        r'At $k\to0$ it reduces to the mean occupation $\bNg(M)$.}',
        r'At $k\to0$ it reduces to the mean occupation $\bNg(M)$. The cross-spectrum uses this conditional mean because the galaxy and bubble draws are independent at fixed halo realization. The galaxy auto-spectrum also requires the occupation moments and discrete shot noise given below.}')
    text = replace_once(text,
        r'To get $\langle n_g n_e^{\rm tot} \rangle$, we use Eqs.\ (\ref{eq:ng_nh}), (\ref{eq:ne_nh}) to write $n_g$ and $n_e^{\rm tot}$ in terms of $n_h$.',
        r'To get $\langle n_g n_e^{\rm tot} \rangle$, \seprev{we first average over the galaxy draws using Eq.~\ref{eq:ng_nh}, then use Eq.~\ref{eq:ne_nh} to express the electron field in terms of $n_h$.}')
    text = replace_once(text,
        r'To get the 1-halo term $\langle n_g x_{\rm He} \rangle^{\rm 1h}$, we use Eqs.\ (\ref{eq:ng_nh}) to write $n_g$ in terms of $n_h$:',
        r'To get the 1-halo term $\langle n_g x_{\rm He} \rangle^{\rm 1h}$, \seprev{we average over the galaxy draws using Eq.~\ref{eq:ng_nh}:}')

    # State the linear treatment and scale cuts used in the forecast.
    text = replace_once(text,
        r'where $k_S \sim 1 \mathrm{Mpc}^{-1}$ is a non-linear scale and $k_L \lesssim 0.1 \mathrm{Mpc}^{-1}$ is a linear scale,',
        r'with a nonlinear short mode $k_S$ and a long mode $k_L$ treated in linear theory,')
    text = replace_once(text,
        r'''We impose the squeezed-mode cut $k_{L,\max,i}=k_{S,i}^{\min}/3$
and restrict the short-mode integral to the CMB multipole range used
in the forecast. Larger $\mathcal I_i(z)$ gives greater inverse variance
in Eq.~\ref{eq:Pge_error}.''',
        r'''We set $k_{L,\min}=10^{-3}\,{\rm Mpc}^{-1}$ and impose the
squeezed-mode cut $k_{L,\max,i}=k_{S,i}^{\min}/3$, while restricting
the short-mode integral to the forecast CMB multipole range.''')

    # Consolidate the survey introduction, gas prescription and bias convention.
    text = replace_once(text,
        r'''We forecast measurements using galaxy samples from the Vera C. Rubin
Observatory (VRO, formerly LSST) and MegaMapper over $2\le z\le5$.
For both surveys we assume coverage of half the sky, $f_{\rm sky}=0.5$.''',
        r'We assume a sky fraction $f_{\rm sky}=0.5$ for both surveys.')
    text = replace_once(text,
        r'''(Eq.~\ref{eq:abundance_matching}). For VRO we use the resulting
$\beta_g(k)$ in both the short- and long-mode spectra, including
$P_{gv}$ and the two-halo $P_{gg}$. For MegaMapper we retain the tabulated bias in the long-mode
spectra and use the HOD in the short-mode spectra.}''',
        r'''(Eq.~\ref{eq:abundance_matching}), with the short- and long-mode
bias conventions specified in Sec.~\ref{sec:tomography}.}''')
    text = replace_once(text,
        r'\seprev{For the ordinary-gas contribution, we use the sum of the one- and two-halo spectra constructed from the gas profiles of Sorini et al.~\cite{Sorini:2024qkh}, as described in App.~\ref{App:pgetot}. The profile shapes, halo-mass window, and galaxy occupation determine the gas spectrum.}',
        r'\seprev{The adopted ordinary-gas templates use the normalized profile shapes of Sorini et al.~\cite{Sorini:2024qkh} within the halo-mass window of App.~\ref{App:pgetot}, weighted by $M/\bar\rho_m$ and the survey HOD. They do not adopt the fitted gas-retention normalization.}')
    substitutions = [
        (r'The gas spectrum is the sum of the Sorini one- and two-halo terms described in App.~\ref{App:pgetot}.',
         r'The gas curves use the adopted templates of App.~\ref{App:pgetot}.'),
        ('denote the original Sorini gas terms', 'denote the adopted ordinary-gas templates'),
        ('Sorini term at every redshift sample', 'gas template at every redshift sample'),
        ('The original Sorini\none- and two-halo spectra', 'The adopted one- and two-halo\ngas templates'),
        ('Sorini sum; orange varies its one- and two-halo amplitudes independently.',
         'total gas template; orange varies its one- and two-halo amplitudes independently.'),
        ('The gas spectrum is the Sorini one- plus two-halo model of',
         'The gas spectrum uses the adopted templates of'),
        ('independent Sorini one- and two-halo gas amplitudes',
         'independent ordinary-gas one- and two-halo amplitudes'),
        ('independent one- and two-halo Sorini amplitudes',
         'independent one- and two-halo gas amplitudes'),
    ]
    for old, new in substitutions:
        text = replace_once(text, old, new)

    # Keep the full fixed-template definition in the Fisher subsection and
    # the physical mean-ionization interpretation in the component subsection.
    text = replace_once(text,
        '''These calculations quantify uncertainty within the specified gas-template
family; they do not include arbitrary changes to the profiles or
wavenumber dependence, or a joint fit of the physical quasar parameters.
''', '')
    start = text.index('The fixed-gas values are', text.index(r'\label{sec:gas_fisher}'))
    end = text.index(r'Figure~\ref{fig:gas_fisher}', start)
    old = text[start:end]
    # Read the headline values already populated from the verified reports.
    import re
    fixed = re.search(r'The fixed-gas values are \$(.*?)\$.*?and\n\$(.*?)\$', old, re.S)
    binned = re.search(r'redshift bin gives \$(.*?)\$ and \$(.*?)\$', old)
    if fixed is None or binned is None:
        raise ValueError('Could not locate the verified fixed/binned Fisher values')
    new = (f'The fixed-gas SNRs of ${fixed[1]}$ for MegaMapper/CMB-HD and\n'
           f'${fixed[2]}$ for VRO/ASO goal fall to ${binned[1]}$ and ${binned[2]}$\n'
           'when both gas amplitudes vary independently in six redshift bins.\n'
           'A single gas amplitude per redshift bin, or separate one- and two-halo\n'
           'amplitudes shared across redshift, changes these values only slightly\n'
           '(Table~\\ref{tab:gas_fisher}). The loss requires both freedoms together:\n'
           'independent one- and two-halo amplitudes in each bin let the\n'
           'wavenumber dependence of the gas spectrum change with redshift and\n'
           'absorb more of the helium signal.\n')
    text = text[:start] + new + text[end:]
    text = replace_once(text,
        '''We recompute the component templates and Fisher fits at every sampled
model, retaining its own kSZ coefficient. The physical parameters
and ionization history are held fixed within each amplitude fit.''',
        r'''Each model uses its own component templates and kSZ coefficient,
with the fixed-template assumptions of Sec.~\ref{sec:gas_fisher}.''')
    text = replace_once(text,
        'freedom. This comparison quantifies bubble-template degeneracy at fixed history.',
        'freedom.')
    text = replace_once(text,
        '''explicit nuisance parameters or priors. We leave that joint physical
forecast to future work; the component and gas comparisons here keep
the history, covariance, and velocity normalization fixed.''',
        '''explicit nuisance parameters or priors. We leave that joint physical
forecast to future work.''')
    # Keep subsection headings with their opening text without forcing
    # otherwise unnecessary page breaks around the floating figures.
    text = replace_once(text, r'\begin{document}',
        '\\usepackage{needspace}\n' + r'\begin{document}')
    text = replace_once(text, '\\pagebreak[4]\n', '')
    text = replace_once(text,
        r'\subsection{Separate halo contributions and mean ionization}',
        '\\Needspace{6\\baselineskip}\n' + r'\subsection{Separate halo contributions and mean ionization}')
    text = replace_once(text,
        r'\subsection{Helium detectability across quasar models}',
        '\\Needspace{6\\baselineskip}\n' + r'\subsection{Helium detectability across quasar models}')
    start = text.index('We compare the known-gas and fully gas-marginalized assumptions throughout')
    end = text.index(r'\end{separationchanges}', start)
    text = text[:start] + r'''Each point in the lifetime, host-mass, and history scans uses its own
fixed-history helium template and kSZ coefficient, with the Fisher
construction and gas treatment defined in Sec.~\ref{sec:gas_fisher}.
The rows of Figs.~\ref{fig:SNR} and \ref{fig:gas_twohalo_history}
compare known gas, free gas one-halo amplitudes, and free amplitudes
for both gas terms, as described in Sec.~\ref{sec:halo_components}.
''' + text[end:]
    text = replace_once(text,
        r'''Each model has its own bubble spectra, kSZ coefficient, and Fisher fit.
Thus the bands show how template sensitivity changes with the assumed
history, rather than uncertainties obtained by fitting $\alpha$ or $\bar C$.''',
        '''The bands show the sensitivity range across these sampled histories.''')
    text = replace_once(text,
        r'''The intermediate gas assumptions and finer redshift freedoms are shown
in Sec.~\ref{sec:gas_fisher}. Figures~\ref{fig:SNR} and \ref{fig:gas_twohalo_history} extend the
known-gas and binned-gas comparison across the lifetime, host-mass,
and history scans, recomputing
the Fisher projection for every model. A single suppression factor
from the optimistic benchmark would not capture this dependence.
These helium-amplitude forecasts hold the gas-profile and
reionization-template shapes fixed. Changes to gas-profile
shapes, galaxy occupations, velocity normalization, and the physical
quasar parameters would require additional nuisance directions or a joint
physical-parameter analysis.}''',
        r'''The model dependence in Figs.~\ref{fig:SNR} and \ref{fig:gas_twohalo_history}
shows why a single suppression factor cannot describe gas uncertainty
across the scans. Extending these template forecasts to physical-parameter
constraints requires the joint analysis described in
Sec.~\ref{sec:halo_components}.}''')
    text = replace_once(text,
        r'''\seprev{The component forecasts also clarify the distinction between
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
history and accounting for their shared calibration uncertainties.}''',
        r'''\seprev{The one-halo bubble contribution dominates the optimistic
benchmark (Fig.~\ref{fig:halo_components}), and freeing only gas one-halo
preserves most of its combined bubble SNR (Fig.~\ref{fig:gas_twohalo_retained}).
Calibrating the ordinary-density two-halo signal could additionally
recover mean-ionization information, beyond the bubble-template
sensitivity quantified here.}''')

    # Small prose and naming corrections outside the newly generated sections.
    text = replace_once(text,
        r'''For a phenomenological toy model, we identify this width with the characteristic mean free path of ionizing photons at the median
frequency of the quasar spectrum, $\Delta R \equiv \lambda_{1/2}(z, \alpha)$.
\rev{This identification is a phenomenological prescription rather than a calibrated prediction for an ionization-front profile. A physical front also depends on radiative-transfer hardening, source age and variability, density structure, absorbers, and recombinations; the resulting uncertainty in $\Delta R$ should therefore be propagated in precision applications.}''',
        r'''\rev{We adopt the phenomenological width $\Delta R\equiv\lambda_{1/2}(z,\alpha)$,
the characteristic mean free path at the median ionizing frequency of the quasar
spectrum. A physical ionization front also depends on radiative-transfer
hardening, source age and variability, density structure, absorbers, and
recombinations; the resulting uncertainty in $\Delta R$ should therefore be
propagated in precision applications.}''')
    text = replace_once(text,
        r'motivating our rounded fiducial choice $t_q=10^6$ yr',
        r'motivating the rounded comparison value $t_q=10^6$ yr')
    text = replace_once(text,
        'The normalized electron Fourier profile is\n\\begin{equation}',
        '\n\\par\\noindent The normalized electron Fourier profile is\n'
        '\\nopagebreak[4]\n\\begin{equation}')
    return improve_paragraph_flow(text)


def improve_paragraph_flow(text):
    """Reconnect revised prose while preserving equations and forecast inputs."""
    # Separate the introductory motivation from the forecasts, keeping the
    # optimistic known-gas and marginalized results next to one another.
    start = text.index('In this work, we propose using the kinematic')
    end = text.index('\n\nBeyond investigating', start)
    paragraph = text[start:end]
    forecast_start = paragraph.index('We show that, when the halo-gas')
    lifetime_start = paragraph.index('For the longer episodic lifetime')
    assumptions_start = paragraph.index('These forecasts use')
    gas_start = paragraph.index(r'\seprev{We quantify gas uncertainty')
    complementary_start = paragraph.index('This signal is complementary')
    motivation = paragraph[:forecast_start].rstrip()
    fixed = paragraph[forecast_start:lifetime_start].rstrip()
    lifetime = paragraph[lifetime_start:assumptions_start].rstrip()
    assumptions = paragraph[assumptions_start:gas_start].strip()
    gas = paragraph[gas_start:complementary_start].rstrip()
    complementary = paragraph[complementary_start:]
    # The population assumptions apply to both lifetime choices.
    assumptions = assumptions.replace('These forecasts use', 'Our forecasts use', 1)
    text = text[:start] + '\n\n'.join([
        motivation + ' ' + complementary,
        assumptions + ' ' + fixed + ' ' + gas,
        lifetime,
    ]) + text[end:]

    # Give the history interpretation its own paragraph after the definitions.
    text = replace_once(text,
        'the case choice remains a modeling systematic. Figure~',
        'the case choice remains a modeling systematic.\n\nFigure~')

    # Keep the occupation moments with the HOD definitions, rather than at
    # the end of a paragraph reporting the abundance-matched mass ranges.
    moments = (r'As in Ref.~\cite{Smith:2018bpn}, centrals and satellites are maximally correlated: '
               r'a halo hosts satellites only if it hosts a central, so '
               r'$\langle N_cN_s\rangle=N_s$ and '
               r'$\langle N_s(N_s-1)\rangle=N_s^2/N_c$.')
    text = replace_once(text, ' ' + moments + '}', '}')
    text = replace_once(text,
        r'so that $N_c(M_{\rm thr})=1/2$. Ref.~\cite{Shuntov2022}',
        r'so that $N_c(M_{\rm thr})=1/2$. ' + moments + '}'
        '\n\n' + r'\seprev{Ref.~\cite{Shuntov2022}')
    text = replace_once(text,
        r'\cite{Shuntov2022}. } We  parameterize the galaxy survey by the 3-d number density',
        r'\cite{Shuntov2022}.}' + '\n\n'
        'We parameterize the galaxy survey by the 3-d number density')

    # State the common sky coverage once in the setup, attach the ASO pairing
    # choice to its instrument description, then introduce galaxy samples
    # before their redshift-error covariance.
    text = replace_once(text,
        'These specifications correspond to the Simons Observatory (SO) and CMB-HD surveys, '
        'and are taken directly from Ref. \\cite{Hotinli:2022jna}.',
        'These specifications correspond to the Simons Observatory (SO) and CMB-HD surveys, '
        'and are taken directly from Ref. \\cite{Hotinli:2022jna}. '
        r'\seprev{We assume an overlap sky fraction $f_{\rm sky}=0.5$ for all survey combinations.}')
    text = replace_once(text,
        'We assume a sky fraction $f_{\\rm sky}=0.5$ for both surveys.\n\n', '')
    text = replace_once(text,
        'used for SO, ASO and CMB-HD. We retain $f_{\\rm sky}=0.5$ and omit\n',
        'used for SO, ASO and CMB-HD. We omit\n')
    pairing = ('We adopt ASO goal for the VRO figures and also consider MegaMapper\n'
               'paired with ASO goal.')
    text = replace_once(text, pairing + ' For VRO', 'For VRO')
    text = replace_once(text,
        'and six years with the expanded receiver.\nFor all survey combinations',
        'and six years with the expanded receiver.\n' + pairing +
        '\n\nFor all survey combinations')
    text = replace_once(text,
        'CMB support limit $\\ell\\simeq10815$.\nThis deliberately simple model',
        'CMB support limit $\\ell\\simeq10815$.\n\nThis deliberately simple model')

    # Join the abundance-matching sentence to the density and bias discussion.
    hod = r'''\seprev{At each redshift we choose the stellar-mass threshold
$m_*^{\rm thr}$ so that our HOD reproduces $\bar n_g(z)$
(Eq.~\ref{eq:abundance_matching}), with the short- and long-mode
bias conventions specified in Sec.~\ref{sec:tomography}.}'''
    text = replace_once(text, '\n\n' + hod, '')
    text = replace_once(text,
        r'the detection band and redshifted rest-frame UV. Table~\ref{tab:vro_density_bias}',
        'the detection band and redshifted rest-frame UV.\n' + hod + '\n'
        r'Table~\ref{tab:vro_density_bias}')
    text = replace_once(text,
        '$m_*^{\\rm thr}$ so that our HOD reproduces $\\bar n_g(z)$\n',
        '$m_*^{\\rm thr}$ so that our HOD reproduces $\\bar n_g(z)$ for each survey\n')
    start = text.index('\\begin{separationchanges}\nFor VRO we include independent')
    end = text.index(r'\end{separationchanges}', start) + len(r'\end{separationchanges}')
    redshift = text[start:end]
    text = text[:start] + text[end:]
    anchor = r'\label{tab:vro_density_bias}' + '\n' + r'\end{table}'
    text = replace_once(text, anchor, anchor + '\n\n' + redshift)

    # Collect figure navigation in one paragraph and connect the ordinary-gas
    # prescription directly to the interpretation of the plotted spectra.
    pointer = r'''\seprev{Figures~\ref{fig:mm_aso_pge} and \ref{fig:mm_aso_z} give the
corresponding MegaMapper/ASO goal forecasts.}'''
    text = replace_once(text, pointer, '')
    interpretation = (r'\seprev{We find that reionization can either enhance or suppress '
                      r'the cross-power relative to gas alone: the Fourier transforms '
                      r'of the bubble profiles oscillate, allowing $P_{ge}^{\rm reion}$ '
                      r'to change sign. Where this contribution is negative, the total '
                      r'$P_{ge}$ is reduced but need not become negative.}')
    text = replace_once(text, interpretation, pointer)
    text = replace_once(text,
        'They do not adopt the fitted gas-retention normalization.}',
        'They do not adopt the fitted gas-retention normalization.} ' +
        interpretation.replace('We find that reionization can either enhance or suppress '
                               'the cross-power relative to gas alone:',
                               'Adding reionization to these gas spectra can either enhance '
                               'or suppress the cross-power:'))

    # Keep the definition of the two-amplitude fit distinct from its results.
    text = replace_once(text,
        'with the fixed-template assumptions of Sec.~\\ref{sec:gas_fisher}.\n'
        'For the optimistic benchmark,',
        'with the fixed-template assumptions of Sec.~\\ref{sec:gas_fisher}.\n\n'
        'For the optimistic benchmark,')

    # The scan introduction became an isolated recap after earlier cuts.
    # Connect it to the physical interpretation, then separate the example.
    start = text.index('Each point in the lifetime, host-mass, and history scans uses its own')
    end = text.index('For example, at $M_e=10^{12}M_\\odot$', start)
    text = text[:start] + r'''Each point in the lifetime, host-mass, and history scans uses its own
fixed-history helium template and kSZ coefficient, with the Fisher
construction and gas treatment defined in Sec.~\ref{sec:gas_fisher}.
The rows of Figs.~\ref{fig:SNR} and \ref{fig:gas_twohalo_history}
compare known gas, free gas one-halo amplitudes, and free amplitudes
for both gas terms, as described in Sec.~\ref{sec:halo_components}.
In the lifetime scan, shorter episodes can enhance small-scale power
by changing the bubble-size distribution (Fig.~\ref{fig:pbR}), while
gas marginalization removes the part of that signal that can be mimicked
by changing the gas amplitudes. The fractional loss therefore depends
on the quasar model as well as on the survey.

''' + text[end:]
    text = replace_once(text,
        'the bands span these histories at each host mass.\n'
        'The bands show the sensitivity range across these sampled histories.',
        'the bands show the sensitivity range across these histories at each host mass.')

    # Make the discussion close with one connected account of gas freedom,
    # component sensitivity, and the additional mean-ionization information.
    start = text.index(r'\seprev{Separating reionization from ordinary gas depends')
    end = text.index(r'\par\endgroup', start)
    discussion = text[start:end]
    model_start = discussion.index('The model dependence in Figs.')
    component_start = discussion.index(r'\seprev{The one-halo bubble contribution')
    gas = discussion[:model_start].rstrip()
    component = discussion[component_start:]
    component = component.removeprefix(r'\seprev{').rstrip().removesuffix('}')
    model = discussion[model_start:component_start].rstrip().removesuffix('}')
    component_snr, mean = component.split('Calibrating the ordinary-density', 1)
    model_dependence, extension = model.split('Extending these template forecasts', 1)
    text = text[:start] + '\n'.join([
        gas, component_snr.rstrip(), model_dependence.rstrip(),
        'Calibrating the ordinary-density' + mean,
        'Extending these template forecasts' + extension,
    ]) + '}\n' + text[end:]
    return adopt_consistent_recombination(text)
