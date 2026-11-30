import numpy as np
import pytest
from scipy.integrate import quad, simpson
from core.preamble import W
from core import gasprofile as sorini_gas


def test_top_hat_matches_real_space_volume_integral():
    for x in [0., 1e-5, .04, .05, .5, 3., 10.]:
        expected = quad(lambda r: 3*r*r*np.sinc(x*r/np.pi), 0, 1, epsabs=1e-13)[0]
        assert W(x, 1) == pytest.approx(expected, rel=1e-10, abs=1e-13)


def test_sorini_low_k_limit_keeps_one_halo_window_and_completes_electron_kernel():
    from core.my_units import Mpc, OmegaM, RhoCrit
    from core.hmf_wrapper import _mass_array, mass_function_interp
    from core.gasprofile import m200c_from_mvir, mass_mask_pge
    from core.kszfunctions import beta_g, galaxy_occupation, halo_bias
    from core.surveyclass import VRO
    from core.camb_wrapper import Power_Spectra

    z = np.array([3.5])
    k = np.geomspace(1e-5, 2e-5, 8)/Mpc
    result = sorini_gas.gas_spectra(k, z, VRO)
    mask = mass_mask_pge(m200c_from_mvir(_mass_array, z[0]))
    mass = _mass_array[mask]
    dn = mass_function_interp(z)[0, mask]
    bias = halo_bias(z, _mass_array)[0, mask]
    ng = VRO.ng(z[0])
    occupation = galaxy_occupation(mass, z[0], VRO.log10_mstellar_thr(z[0]))
    weight = mass/(OmegaM*RhoCrit)
    one_limit = simpson(dn*occupation*weight/ng, x=mass)
    electron_kernel = simpson(dn*bias*weight, x=mass)
    _, linear = Power_Spectra().lin_spec(z, k[0], k[-1], n=len(k))
    assert one_limit > 0
    assert 0 < electron_kernel < 1
    # The existing 500-node NFW radial quadrature normalizes to about 1e-5,
    # growing toward low-mass halos: 7e-6 at log10 m*_thr=10.7, 3.4e-5 at 9.6.
    np.testing.assert_allclose(result['one'], one_limit, rtol=5e-5)
    # Electrons outside the mass window complete the kernel: beta_e(k -> 0) = 1.
    np.testing.assert_allclose(result['two']/linear, beta_g(z, k, VRO), rtol=1e-9)
    np.testing.assert_array_equal(result['total'], result['one']+result['two'])


def test_gas_coadd_uses_matching_redshifts_and_data_weights(monkeypatch):
    k, z = np.geomspace(.1, 1., 4), np.array([3.15, 3.25])
    error = np.array([[1., 2., 3., 4.], [5., 3., 2., 1.]])
    one = np.arange(8., dtype=float).reshape(2, 4)+1
    two = one**2

    def fake_cache(grid, redshifts, survey):
        np.testing.assert_array_equal(grid, k)
        np.testing.assert_array_equal(redshifts, z[::-1])
        return dict(one=one[::-1], two=two[::-1], total=(one+two)[::-1])

    monkeypatch.setattr(sorini_gas, 'cached_gas_spectra', fake_cache)
    actual = sorini_gas.coadded_gas_spectra(k, z, error, None, k_group=2)
    weights = error**-2
    expected = [np.sum((one+two)[:, j:j+2]*weights[:, j:j+2]) /
                np.sum(weights[:, j:j+2]) for j in [0, 2]]
    np.testing.assert_allclose(actual['bands'], expected, rtol=1e-13)
    np.testing.assert_allclose(actual['bands'], actual['bands_one']+actual['bands_two'])
    np.testing.assert_allclose(actual['error'], [1/np.sqrt(np.sum(weights[:, j:j+2])) for j in [0, 2]])


@pytest.mark.parametrize('k,z', [([1., 3., 4.], [3.5]), ([0., 1.], [3.5]),
                                ([1., 2.], [3., 4.]), ([1., 2.], [])])
def test_invalid_spectrum_grids_are_rejected(k, z):
    with pytest.raises(ValueError):
        sorini_gas.gas_spectra(k, z, None)
