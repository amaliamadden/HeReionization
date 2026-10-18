import numpy as np
from analysis.cmb_foregrounds import foreground_covariance,minimum_variance_noise


def test_zero_foregrounds_recovers_inverse_noise_combination():
    n=np.array([[2.,5.,10.],[4.,8.,9.]])
    got,w=minimum_variance_noise(n,np.zeros((2,3,3)))
    np.testing.assert_allclose(got,1/np.sum(1/n,axis=1))
    np.testing.assert_allclose(w.sum(axis=1),1)


def test_ilc_covariance_and_noise_penalty():
    ell=np.array([100.,1000.,3000.,9000.]);freq=[27,39,93,145,225,280]
    fg=foreground_covariance(ell,freq)
    assert np.all(np.linalg.eigvalsh(fg)>-1e-10)
    n=np.geomspace(.0001,100.,24).reshape(4,6)
    got,w=minimum_variance_noise(n,fg)
    np.testing.assert_allclose(w.sum(axis=1),1,rtol=1e-12)
    cov=fg+np.array([np.diag(v) for v in n])
    np.testing.assert_allclose(got,np.einsum('li,lij,lj->l',w,cov,w),rtol=1e-12)
    assert np.all(got>=1/np.sum(1/n,axis=1))


def test_frequency_independent_power_is_counted_once():
    n=np.array([[1.,2.,3.]])
    base,w=minimum_variance_noise(n,np.zeros((1,3,3)))
    common,w2=minimum_variance_noise(n,np.full((1,3,3),7.))
    np.testing.assert_allclose(common,base+7.)
    np.testing.assert_allclose(w,w2)
