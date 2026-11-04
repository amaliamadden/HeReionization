import numpy as np
import pytest
from scipy.integrate import quad, simpson
from forecasts.survey.photoz_forecast import joint_mode_integral


class CMB:
    ell_min=.05
    ell_max=2.
    def inverse_ClTT(self,ell):return np.ones_like(ell)


def inputs(shot=1.):
    bins=np.array([np.geomspace(.1,.3,30),np.geomspace(.3,.9,30)])
    kl=np.geomspace(.001,.15,50)
    return dict(bins=bins,distances=[1.],pgg_short=np.full((1,len(np.unique(bins))),4.),
        cmb=CMB(),kl=kl,pgg_long=np.full((1,50),3.),pgv=np.ones((1,50)),shot=[shot])


def test_zero_scatter_is_original_separable_integral():
    d=inputs();got=joint_mode_integral(**d,sigma_chi=[0.])
    expected=[simpson(k/4,x=k)*simpson(d['kl']**2/3*(d['kl']<k[0]/3),x=d['kl']) for k in d['bins']]
    np.testing.assert_allclose(got[0],expected,rtol=1e-13)


def test_scatter_loses_information_and_angular_integral_converges():
    d=inputs();zero=joint_mode_integral(**d,sigma_chi=[0.])
    first=joint_mode_integral(**d,sigma_chi=[30.],angular_order=64)
    second=joint_mode_integral(**d,sigma_chi=[30.],angular_order=128)
    larger=joint_mode_integral(**d,sigma_chi=[60.])
    np.testing.assert_allclose(first,second,rtol=1e-12)
    assert np.all((larger<first)&(first<zero)&(larger>0))


def test_no_shot_noise_cancels_known_smoothing():
    # Damping must apply to clustering in both covariance legs as well as
    # signal; with no shot noise, known smoothing loses no information.
    d=inputs(shot=0.)
    np.testing.assert_allclose(joint_mode_integral(**d,sigma_chi=[10.]),
                               joint_mode_integral(**d,sigma_chi=[0.]),rtol=1e-12)


def test_shot_noise_limit_has_two_damped_galaxy_legs():
    from scipy.special import erf
    d=inputs();d['pgg_short'][:]=1.;d['pgg_long'][:]=1.
    sigma=30.;a=2*(sigma*d['kl'])**2
    angular=3*(np.sqrt(np.pi)*erf(np.sqrt(a))/(4*a**1.5)-np.exp(-a)/(2*a))
    expected=[simpson(k,x=k)*simpson(d['kl']**2*angular*(d['kl']<k[0]/3),x=d['kl']) for k in d['bins']]
    np.testing.assert_allclose(joint_mode_integral(**d,sigma_chi=[sigma])[0],expected,rtol=1e-11)


@pytest.mark.parametrize('scatter',[0.,30.])
def test_zero_rsd_preserves_photoz_baseline(scatter):
    d=inputs()
    baseline=joint_mode_integral(**d,sigma_chi=[scatter])
    for beta in (0.,[0.],np.zeros_like(d['pgg_long'])):
        np.testing.assert_array_equal(
            joint_mode_integral(**d,sigma_chi=[scatter],rsd_beta=beta),baseline)


@pytest.mark.parametrize('scatter',[0.,30.,1.e6])
def test_no_shot_noise_cancels_rsd_and_known_smoothing(scatter):
    d=inputs(shot=0.)
    np.testing.assert_allclose(
        joint_mode_integral(**d,sigma_chi=[scatter],rsd_beta=.7),
        joint_mode_integral(**d,sigma_chi=[0.]),rtol=1e-13)


def test_rsd_shot_noise_limit_has_analytic_long_leg_enhancement():
    d=inputs()
    d['pgg_short'][:]=d['shot'][0]
    d['pgg_long'][:]=d['shot'][0]
    beta=.6
    # The short leg is unchanged: 3 int_0^1 mu^2 (1+beta*mu^2)^2 dmu.
    angular=1+6*beta/5+3*beta**2/7
    baseline=joint_mode_integral(**d,sigma_chi=[0.])
    np.testing.assert_allclose(
        joint_mode_integral(**d,sigma_chi=[0.],rsd_beta=beta),
        baseline*angular,rtol=1e-13)


def test_combined_photoz_rsd_matches_direct_signal_covariance_integral():
    d=inputs()
    sigma=30.
    beta=.6
    # Independently integrate the squared signal W^4 R^2 divided by
    # (W^2 R^2 Pgg_L,cluster + N) (W^2 Pgg_S,cluster + N).
    # The constants here are Pgg_L=3, Pgg_S=4, N=1, and Pgv=1.
    def angular(k):
        def integrand(mu):
            q=np.exp(-(sigma*k*mu)**2)
            r=1+beta*mu**2
            return 3*mu**2*q**2*r**2/((2*q*r**2+1)*(3*q+1))
        return quad(integrand,0.,1.,epsabs=1e-13,epsrel=1e-13)[0]
    weight=np.array([angular(k) for k in d['kl']])
    expected=[simpson(k,x=k)*simpson(d['kl']**2*weight*(d['kl']<k[0]/3),x=d['kl'])
              for k in d['bins']]
    np.testing.assert_allclose(
        joint_mode_integral(**d,sigma_chi=[sigma],rsd_beta=beta)[0],
        expected,rtol=1e-12)


def test_forecast_covariance_uses_smith_for_both_clustered_halo_terms(monkeypatch):
    from forecasts.survey import redshift_covariance
    calls = []
    def capture(*args, **kwargs):
        calls.append(kwargs)
        return kwargs
    monkeypatch.setattr(redshift_covariance, 'joint_mode_integral', capture)
    coherent = np.ones((1, 50))
    cov = {'pgg_long_coherent': coherent, 'rsd_beta': .6}
    redshift_covariance.integral(np.array([3.]), np.array([[.1, .2]]), cov, CMB())
    assert 'pgg_long_coherent' not in calls[-1]
    assert calls[-1]['rsd_beta'] == .6
    redshift_covariance.integral(np.array([3.]), np.array([[.1, .2]]), cov, CMB(), smith=False)
    np.testing.assert_array_equal(calls[-1]['pgg_long_coherent'], coherent)
    assert 'pgg_long_coherent' in cov


@pytest.mark.parametrize('shot,scatter',[(1.,0.),(1.,30.),(0.,1.e6)])
def test_rsd_keeps_one_halo_covariance_unchanged(shot,scatter):
    d=inputs(shot=shot)
    coherent=np.full_like(d['pgg_long'],1.5)
    beta=.6
    def angular(k):
        def integrand(mu):
            q=np.exp(-(scatter*k*mu)**2)
            r=1+beta*mu**2
            long_clustered=3-shot+(r*r-1)*1.5
            if shot==0:
                return 3*mu**2*r*r/(long_clustered*4)
            return 3*mu**2*q*q*r*r/((q*long_clustered+shot)*(q*(4-shot)+shot))
        return quad(integrand,0.,1.,epsabs=1e-13,epsrel=1e-13)[0]
    weight=np.array([angular(k) for k in d['kl']])
    expected=[simpson(k,x=k)*simpson(d['kl']**2*weight*(d['kl']<k[0]/3),x=d['kl'])
              for k in d['bins']]
    np.testing.assert_allclose(
        joint_mode_integral(**d,sigma_chi=[scatter],rsd_beta=beta,pgg_long_coherent=coherent)[0],
        expected,rtol=1e-12)


def test_coherent_spectrum_preserves_no_rsd_baseline():
    d=inputs()
    np.testing.assert_array_equal(
        joint_mode_integral(**d,sigma_chi=[30.],pgg_long_coherent=np.ones_like(d['pgg_long'])),
        joint_mode_integral(**d,sigma_chi=[30.]))


def test_rsd_increases_information_and_photoz_scatter_decreases_it():
    d=inputs()
    no_rsd=joint_mode_integral(**d,sigma_chi=[30.])
    rsd=joint_mode_integral(**d,sigma_chi=[30.],rsd_beta=.6)
    stronger_rsd=joint_mode_integral(**d,sigma_chi=[30.],rsd_beta=1.)
    more_scatter=joint_mode_integral(**d,sigma_chi=[60.],rsd_beta=.6)
    assert np.all((no_rsd<rsd)&(rsd<stronger_rsd))
    assert np.all((0<more_scatter)&(more_scatter<rsd))


def test_rsd_beta_broadcasts_by_redshift_and_large_scale_mode():
    d=inputs()
    d['distances']=[1.,1.]
    d['shot']=[1.,1.]
    for name in ('pgg_short','pgg_long','pgv'):
        d[name]=np.repeat(d[name],2,axis=0)
    beta=np.array([.2,.8])
    by_redshift=joint_mode_integral(**d,sigma_chi=[10.,30.],rsd_beta=beta)
    by_mode=joint_mode_integral(
        **d,sigma_chi=[10.,30.],rsd_beta=np.repeat(beta[:,None],len(d['kl']),axis=1))
    np.testing.assert_array_equal(by_redshift,by_mode)
    for iz in range(2):
        single=inputs()
        expected=joint_mode_integral(**single,sigma_chi=[[10.,30.][iz]],rsd_beta=beta[iz])
        np.testing.assert_array_equal(by_redshift[iz],expected[0])


def test_scale_dependent_rsd_beta_in_shot_noise_limit():
    d=inputs()
    d['pgg_short'][:]=1.
    d['pgg_long'][:]=1.
    beta=np.linspace(.2,.8,len(d['kl']))[None,:]
    angular=1+6*beta[0]/5+3*beta[0]**2/7
    expected=[simpson(k,x=k)*simpson(d['kl']**2*angular*(d['kl']<k[0]/3),x=d['kl'])
              for k in d['bins']]
    np.testing.assert_allclose(
        joint_mode_integral(**d,sigma_chi=[0.],rsd_beta=beta)[0],expected,rtol=1e-13)


def test_rsd_respects_exact_cmb_support_boundaries_and_squeezed_cutoff():
    class NarrowCMB:
        ell_min=.23
        ell_max=1.31

        def inverse_ClTT(self,ell):
            assert np.all((ell>=self.ell_min)&(ell<=self.ell_max))
            return np.ones_like(ell)

    d=inputs()
    d['cmb']=NarrowCMB()
    d['distances']=[2.]
    d['pgg_short'][:]=1.
    d['pgg_long'][:]=1.
    beta=.6
    angular=1+6*beta/5+3*beta**2/7
    expected=[]
    for samples in d['bins']:
        lower=max(samples[0],d['cmb'].ell_min/2)
        upper=min(samples[-1],d['cmb'].ell_max/2)
        short=(upper**2-lower**2)/2
        # The squeezed cutoff is defined by the original short-bin edge.
        long=simpson(d['kl']**2*angular*(d['kl']<samples[0]/3),x=d['kl'])
        expected.append(short*long)
    np.testing.assert_allclose(
        joint_mode_integral(**d,sigma_chi=[0.],rsd_beta=beta)[0],expected,rtol=1e-13)
    d['distances']=[100.]
    np.testing.assert_array_equal(
        joint_mode_integral(**d,sigma_chi=[0.],rsd_beta=beta),np.zeros((1,2)))


@pytest.mark.parametrize('beta',[-.1,np.nan,np.inf,[.2,.3],np.zeros((2,50))])
def test_rsd_beta_rejects_invalid_values_or_dimensions(beta):
    with pytest.raises(ValueError,match='rsd_beta'):
        joint_mode_integral(**inputs(),sigma_chi=[0.],rsd_beta=beta)


@pytest.mark.parametrize('coherent',[np.zeros((2,50)),np.full((1,50),3.),
                                    np.full((1,50),-.1),np.full((1,50),np.nan)])
def test_coherent_spectrum_rejects_invalid_values_or_dimensions(coherent):
    with pytest.raises(ValueError,match='pgg_long_coherent'):
        joint_mode_integral(**inputs(),sigma_chi=[0.],rsd_beta=.6,pgg_long_coherent=coherent)
