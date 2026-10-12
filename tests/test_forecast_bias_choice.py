"""Check bias consistency and its effect on the long-mode Fisher information."""

import numpy as np
import pytest

import core.kszfunctions as ksz


class _Survey:
    fsky = 0.5

    def valid_redshift_mask(self, z):
        return (np.asarray(z) >= 2.0) & (np.asarray(z) <= 4.0)

    def validate_redshifts(self, z):
        assert np.all(self.valid_redshift_mask(z))

    def ng(self, z):
        return np.ones_like(np.asarray(z, dtype=float))

    def bg(self, z):
        return np.full_like(np.asarray(z, dtype=float), 2.0)


class _UnitLinearSpectrum:
    @staticmethod
    def lin_spec(z, kmin, kmax, n=100):
        return np.geomspace(kmin, kmax, n), np.ones((len(z), n))

    @staticmethod
    def f(z, kmin, kmax):
        return np.ones(len(z))


@pytest.fixture
def linear_model(monkeypatch):
    monkeypatch.setattr(ksz, "ps", _UnitLinearSpectrum())
    monkeypatch.setattr(ksz, "H", lambda z: np.ones_like(np.asarray(z, dtype=float)))
    # Isolate both choices from spectra cached by other tests or cosmologies.
    monkeypatch.setattr(ksz, "_PGG2H_CACHE", {})
    monkeypatch.setattr(ksz, "_PGV2H_CACHE", {})
    return _Survey()


def test_both_spectra_use_the_selected_scale_dependent_bias_and_distinct_caches(
    monkeypatch, linear_model
):
    z = np.array([4.0, 3.0, 2.0])
    kmin, kmax, nk, bv = 0.01, 0.1, 7, 1.3

    def kernel(z, k, survey):
        return 3.0 + z[:, None] + 10 * k[None, :]

    monkeypatch.setattr(ksz, "beta_g", kernel)
    spectra = {}
    for use_hod in (False, True):
        k, pgg = ksz.Pgg2h(
            kmin, kmax, linear_model, z, n=nk, halo_model_bias=use_hod
        )
        _, pgv = ksz.Pgv2h(
            kmin, kmax, linear_model, z, n=nk, bv=bv, halo_model_bias=use_hod
        )
        bias = kernel(z, k, linear_model) if use_hod else np.full((len(z), nk), 2.0)
        velocity_transfer = bv / ((1 + z[:, None]) * k[None, :])
        np.testing.assert_allclose(pgg, bias**2)
        np.testing.assert_allclose(pgv, bias * velocity_transfer)
        # With no stochastic/shot-noise term, the long-mode information is
        # independent of tracer bias, including a bias that varies with k.
        np.testing.assert_allclose(pgv**2 / pgg, velocity_transfer**2)
        spectra[use_hod] = (pgg.copy(), pgv.copy())

    assert not np.allclose(spectra[False][1], spectra[True][1])
    assert len(ksz._PGG2H_CACHE) == len(ksz._PGV2H_CACHE) == 2
    for use_hod in (True, False):
        np.testing.assert_array_equal(
            ksz.Pgv2h(kmin, kmax, linear_model, z, n=nk, bv=bv,
                      halo_model_bias=use_hod)[1],
            spectra[use_hod][1],
        )
    # Omitting the option retains the original survey-bias convention.
    np.testing.assert_array_equal(
        ksz.Pgv2h(kmin, kmax, linear_model, z, n=nk, bv=bv)[1],
        spectra[False][1],
    )


class _Bubble:
    z = np.array([4.0, 3.0, 2.0])

    def Pge1h(self, k, survey):
        return np.ones((len(self.z), len(k)))

    Pge2h = Pge1h


class _CMB:
    ell_min = 0.01
    ell_max = 2.0

    def inverse_ClTT(self, ell):
        return np.ones_like(ell)


@pytest.mark.parametrize("stochastic_power", [0.0, 12.0])
def test_forecasts_propagate_bias_choice_with_the_expected_information_change(
    monkeypatch, linear_model, stochastic_power
):
    monkeypatch.setattr(ksz, "Mpc", 1.0)
    monkeypatch.setattr(ksz, "chi", lambda z: np.ones_like(np.asarray(z, dtype=float)))
    monkeypatch.setattr(ksz, "KSZ_coeff", lambda bubble_model: np.ones_like(bubble_model.z))
    monkeypatch.setattr(ksz, "beta_g", lambda z, k, survey: np.full((len(z), len(k)), 4.0))

    def pgg_stochastic(kmin, kmax, survey, z, n=100):
        return np.geomspace(kmin, kmax, n), np.full((len(z), n), stochastic_power)

    monkeypatch.setattr(ksz, "Pgg1h", pgg_stochastic)
    snr2, errors = {}, {}
    for use_hod in (False, True):
        snr2[use_hod] = ksz.SNR(
            linear_model, _CMB(), _Bubble(), nbins=3, kSmin=0.1, kSmax=1.0,
            long_mode_halo_model_bias=use_hod,
        )
        errors[use_hod] = ksz.Delta_Pge(
            linear_model, _CMB(), _Bubble(), 2.0, 4.0, nzbins=3, nkbins=3,
            kSmin=0.1, kSmax=1.0, compute_pge=False,
            long_mode_halo_model_bias=use_hod,
        )[3]

    # Only the long-mode factor changes: b^2 / (b^2 P_lin + P_stochastic),
    # with P_lin=1, table b=2, and HOD b=4. This also detects switching just
    # one of P_gv or P_gg, or inadvertently changing the short-mode spectra.
    information_ratio = (16 / (16 + stochastic_power)) / (4 / (4 + stochastic_power))
    assert np.all(snr2[False] > 0)
    assert np.all(np.isfinite(errors[False]))
    np.testing.assert_allclose(snr2[True] / snr2[False], information_ratio, rtol=1e-12)
    np.testing.assert_allclose(errors[True] / errors[False], information_ratio**-0.5, rtol=1e-12)

    # A Rubin-style survey opts into the HOD on all scales. Defaults must
    # propagate through both public forecast paths, including P_gv and P_gg.
    linear_model.long_mode_halo_model_bias = True
    automatic = ksz.SNR(linear_model, _CMB(), _Bubble(), nbins=3,
                         kSmin=0.1, kSmax=1.0)
    np.testing.assert_allclose(automatic, snr2[True], rtol=1e-12)
    automatic_errors = ksz.Delta_Pge(linear_model, _CMB(), _Bubble(), 2., 4.,
        nzbins=3, nkbins=3, kSmin=.1, kSmax=1., compute_pge=False)[3]
    np.testing.assert_allclose(automatic_errors, errors[True], rtol=1e-12)
