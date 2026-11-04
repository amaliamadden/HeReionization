"""Physical checks for the published flux-cut radio source model."""
import numpy as np
import pytest
from scipy.integrate import simpson
from scipy.interpolate import interp1d
from core.hotinli_radio import DATA, _auto_intensity, _fits, radio_covariance, HotinliRadioCMB
from core.cmb_foregrounds import instruments


@pytest.mark.parametrize('frequency,table_frequency,cut',[(39.,40,10.),(93.,100,7.),(145.,150,10.),(39.,40,2.),(93.,100,1.),(145.,150,1.)])
def test_fitted_auto_power_agrees_with_integrated_source_counts(frequency,table_frequency,cut):
    flux_jy, counts_jy = np.loadtxt(DATA/f'ns{table_frequency}_radio.dat',unpack=True)
    flux_mjy=np.geomspace(.016,cut,10000)
    counts_mjy=interp1d(flux_jy*1000,counts_jy/1000,kind='cubic')(flux_mjy)
    integrated=simpson(counts_mjy*flux_mjy**2,x=flux_mjy)*1e-6
    assert _auto_intensity(frequency,cut,_fits()[0]) == pytest.approx(integrated,rel=.08)


@pytest.mark.parametrize('experiment',['aso','hd'])
def test_cross_frequency_covariance_is_symmetric_physical_and_order_independent(experiment):
    frequencies=np.array([39.,93.,145.,225.,280.])
    cov=radio_covariance(frequencies,experiment)
    np.testing.assert_allclose(cov,cov.T,rtol=0,atol=0)
    assert np.min(np.linalg.eigvalsh(cov))>=0
    assert np.all(cov[:3,:3]>0)
    assert np.all(cov[3:,:]==0) and np.all(cov[:,3:]==0)
    order=np.array([2,0,1,4,3])
    np.testing.assert_allclose(radio_covariance(frequencies[order],experiment),cov[np.ix_(order,order)],rtol=1e-12)


def test_experiment_specific_flux_cuts_reduce_radio_power_for_hd():
    frequencies=[39.,93.,145.,225.,280.]
    aso=radio_covariance(frequencies,'aso');hd=radio_covariance(frequencies,'hd')
    assert np.all(np.diag(hd)[:3] < np.diag(aso)[:3])


def test_foreground_replacement_changes_foreground_noise_only():
    base=instruments()['mm_hd']
    new=HotinliRadioCMB(base.instrument,base.frequencies,'hd')
    ell=np.array([2000.,3000.,5000.])
    noise,weights=new.noise_and_weights(ell)
    np.testing.assert_allclose(weights.sum(axis=1),1,rtol=1e-12)
    assert np.all(np.isfinite(noise)) and np.all(noise>0)
    np.testing.assert_array_equal(new.instrument.noise(ell),base.instrument.noise(ell))
