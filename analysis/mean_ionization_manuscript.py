"""Headline the gas-1h-only forecast and read the P_lin amplitude as mean ionization.

The gas two-halo amplitude multiplies K_T beta_g beta_e P_lin. With cosmology,
galaxy occupation and velocity normalization fixed, its only helium dependence is
K_T proportional to xtot, so it is treated as calibrated in the baseline; freeing
it in every redshift bin is kept as the conservative bound. All numbers are read
from existing full-precision reports.
"""
import json
from pathlib import Path

from analysis.fisher_review_manuscript import replace_once
from analysis.forecast_structure_manuscript import _float

ROOT = Path(__file__).resolve().parents[1]


def _read(path):
    return json.loads((ROOT / path).read_text())


def adopt_mean_ionization(text):
    foreground = _read('output/aso_foregrounds/results.json')['cases']
    halo = _read('output/halo_component_snr/results.json')['cases']
    scan = _read('output/halo_component_snr/scan_results.json')['results']
    one = {c: halo[c]['helium']['binned_one']['tied_amplitude_snr'] for c in halo}
    fixed = {c: foreground[c]['forecasts']['fixed']['snr'] for c in foreground}
    split = {c: foreground[c]['forecasts']['binned_split']['snr'] for c in foreground}
    for c in one:
        assert len(halo[c]['helium']['binned_one']['nuisance_names']) == 6
        assert abs(halo[c]['helium']['binned_split']['tied_amplitude_snr'] / split[c] - 1) < 1e-12
    t6 = [r for r in scan if r['log10_tq_yr'] == 6]
    t6_bench = [r for r in t6 if abs(r['mass_msun'] / 1e12 - 1) < 1e-10]
    t6_range = [r for r in t6 if 1e12 <= r['mass_msun'] <= 1e13]
    assert len(t6_bench) == 1 and len(t6_range) == 4
    f = lambda v: f'{v:.1f}'
    rng = lambda c, s: (f'${f(min(r["halo"][c]["tied_snr"][s] for r in t6_range))}$--'
                        f'${f(max(r["halo"][c]["tied_snr"][s] for r in t6_range))}$')

    text = replace_once(text, r'''Marginalizing over independent ordinary-gas one- and two-halo amplitudes
gives ${\rm SNR}\simeq''' + f(split['mm_hd']) + r'''$ and
$''' + f(split['vro_aso']) + r'''$, respectively, with''', r'''Marginalizing over independent ordinary-gas one-halo amplitudes in six
redshift bins leaves these nearly unchanged, at ${\rm SNR}\simeq''' + f(one['mm_hd']) + r'''$ and
$''' + f(one['vro_aso']) + r'''$; also freeing the two-halo amplitudes, whose normalization
depends on the mean ionization, gives a conservative $''' + f(split['mm_hd']) + r'''$ and
$''' + f(split['vro_aso']) + r'''$, respectively, with''')

    text = replace_once(text, r'''Marginalizing over independent one- and two-halo gas amplitudes in each of six $\Delta z=0.5$ bins gives ${\rm SNR}\simeq''' + f(split['mm_hd']) + r'''$ and $''' + f(split['vro_aso']) + r'''$, respectively, for the optimistic model.''',
        r'''Marginalizing over an independent gas one-halo amplitude in each of six $\Delta z=0.5$ bins leaves ${\rm SNR}\simeq''' + f(one['mm_hd']) + r'''$ and $''' + f(one['vro_aso']) + r'''$, respectively, for the optimistic model. Also freeing the two-halo amplitudes, whose normalization depends on the mean ionization, gives a conservative $''' + f(split['mm_hd']) + r'''$ and $''' + f(split['vro_aso']) + r'''$.''')

    text = replace_once(text, r'The corresponding gas-marginalized ranges are ' + rng('mm_hd', 'binned_split')
                        + ' and ' + rng('vro_aso', 'binned_split') + ', respectively.',
        r'Freeing the gas one-halo amplitudes gives ' + rng('mm_hd', 'binned_one') + ' and '
        + rng('vro_aso', 'binned_one') + ', and freeing both gas amplitudes gives '
        + rng('mm_hd', 'binned_split') + ' and ' + rng('vro_aso', 'binned_split') + ', respectively.')

    text = replace_once(text, 'We either fix\nboth gas amplitudes, tie them together, or vary them independently.',
        'We either fix\nboth gas amplitudes, tie them together, vary them independently, or vary\nonly the one-halo amplitude.')

    text = replace_once(text, r'''fiducial evolution within the bin. Freeing both terms in every bin
therefore introduces 12 gas nuisance parameters.

\begin{samepage}
For the optimistic benchmark, this freedom reduces the SNR from
$''' + f(fixed['mm_hd']) + '$ to $' + f(split['mm_hd']) + r'''$ for MegaMapper/CMB-HD,
$''' + f(fixed['vro_aso']) + '$ to $' + f(split['vro_aso']) + r'''$ for VRO/ASO goal, and
$''' + f(fixed['mm_aso']) + '$ to $' + f(split['mm_aso']) + r'''$ for MegaMapper/ASO goal
(Table~\ref{tab:gas_fisher}).''', r'''fiducial evolution within the bin. Our baseline frees the one-halo
amplitude in every bin (six parameters) and fixes the two-halo amplitude,
$\propto K_T\beta_g\beta_e P_{\rm lin}$ on large scales. With cosmology,
galaxy occupation, and velocity normalization fixed, this amplitude depends
on helium only through $K_T\propto\bxtot=(1-\epsilon)+\epsilon\bx_{\rm He}$.
It is therefore an observable of the mean ionization rather than a free
nuisance (Sec.~\ref{sec:halo_components}), and fixing it is consistent with
holding the history fixed for $A_{\rm He}$. This assumes the gas
normalization is calibrated, which our halo-window template does not
enforce (App.~\ref{App:pgetot}). Freeing both terms in every bin
(12 parameters) gives a conservative bound.

\begin{samepage}
For the optimistic benchmark, freeing the one-halo amplitudes gives
${\rm SNR}=''' + f(one['mm_hd']) + r'''$ for MegaMapper/CMB-HD, $''' + f(one['vro_aso']) + r'''$ for VRO/ASO goal,
and $''' + f(one['mm_aso']) + r'''$ for MegaMapper/ASO goal, compared with $''' + f(fixed['mm_hd']) + '$, $' + f(fixed['vro_aso']) + r'''$,
and $''' + f(fixed['mm_aso']) + r'''$ with gas fixed. Also freeing the two-halo amplitudes
reduces these to $''' + f(split['mm_hd']) + '$, $' + f(split['vro_aso']) + '$, and $' + f(split['mm_aso']) + r'''$
(Table~\ref{tab:gas_fisher}).''')

    table = _float(text, 'table', 'tab:gas_fisher')
    cases = ['vro_so', 'vro_aso_baseline', 'vro_aso', 'mm_hd', 'mm_aso']
    last = 'Separate 1h and 2h per redshift bin & 12 & ' + ' & '.join(f(split[c]) for c in cases)
    new = (r'1h per redshift bin, 2h fixed & 6 & ' + ' & '.join(f(one[c]) for c in cases)
           + ' \\\\\n' + last)
    new_table = replace_once(table, last, new)
    new_table = replace_once(new_table, r'''vary independently in six $\Delta z=0.5$ bins.''',
        r'''vary independently in six $\Delta z=0.5$ bins. The row with gas one-halo
amplitudes free and two-halo fixed is our baseline; the last row is a
conservative bound.''')
    text = replace_once(text, table, new_table)

    text = replace_once(text, r'''equal to one fiducially and shared across wavenumber and redshift.
''', r'''equal to one fiducially and shared across wavenumber and redshift.
The one-halo term arises because galaxies and bubbles share the Poisson
fluctuations of their host halos and follows the bubble sizes, so it
measures the inhomogeneity of the ionization field. The two-halo term is
the large-scale response of the ionized fraction to density, with
$\beta_{\rm He}\simeq\bx_{\rm He}b_b\langle W_{\tanh}\rangle_V$ for
$\bx_{\rm He}\ll1$ (Sec.~\ref{sec:halo_model}); it is sourced by the mean
ionization, weighted by the bubble bias, and vanishes at completion.
''')

    # The longer Sec. VI B text leaves just under 11 lines here; keep the guard
    # without forcing a half-empty page before the deferred Fig. 9.
    text = replace_once(text, '\\Needspace{11\\baselineskip}\n\\begin{separationchanges}\nFigure~\\ref{fig:gas_twohalo_retained} isolates',
                        '\\Needspace{6\\baselineskip}\n\\begin{separationchanges}\nFigure~\\ref{fig:gas_twohalo_retained} isolates')

    text = replace_once(text, r'''The ordinary-density two-halo signal also carries mean-ionization
information through $K_T\propto\bxtot e^{-\tau}$ \cite{Hotinli:2022jna},
which a freely varying gas amplitude can absorb. Calibrating this
amplitude could recover that information. A physical-parameter forecast''',
        r'''On large scales the bubble two-halo term adds to the ordinary-density
term, which depends on the mean ionization through
$K_T\propto\bxtot e^{-\tau}$ \cite{Hotinli:2022jna}:
$K_TP_{ge}^{\rm 2h}\propto e^{-\tau}\beta_g(\bxtot\beta_e+\epsilon\beta_{\rm He})P_{\rm lin}$.
The amplitude of the $P_{\rm lin}$ term is therefore itself a probe of
helium reionization rather than a pure nuisance, which motivates fixing
the gas two-halo amplitude in our baseline. Freeing it in every redshift
bin discards this information and causes most of the loss above.
Because the history is held fixed, our forecasts do not count the
mean-ionization information as signal. A physical-parameter forecast''')

    bench = t6_bench[0]['halo']
    text = replace_once(text, r'''Freeing both gas amplitudes in each redshift bin reduces these to
$''' + '$, $'.join(f(bench[c]['tied_snr']['binned_split']) for c in ('mm_hd', 'vro_aso'))
        + '$, and $' + f(bench['mm_aso']['tied_snr']['binned_split']) + '$.',
        r'''Freeing the gas one-halo amplitudes in each redshift bin gives
$''' + '$, $'.join(f(bench[c]['tied_snr']['binned_one']) for c in ('mm_hd', 'vro_aso'))
        + '$, and $' + f(bench['mm_aso']['tied_snr']['binned_one']) + r'''$; also freeing
the two-halo amplitudes reduces these to
$''' + '$, $'.join(f(bench[c]['tied_snr']['binned_split']) for c in ('mm_hd', 'vro_aso'))
        + '$, and $' + f(bench['mm_aso']['tied_snr']['binned_split']) + '$.')
    return text
