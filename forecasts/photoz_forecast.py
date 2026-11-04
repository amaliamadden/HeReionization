"""Photo-z and linear large-scale RSD covariance for squeezed kSZ.

Hotinli et al. (2023), Table I: sigma_z=0.03(1+z) for LSST.
Smith et al. (2018), Sec. VI, Eqs. 77--80, 87--92: both galaxy
legs have |k_r|=|k_L mu|. Clustering is damped, Poisson noise is not.
The angular integral is normalized by 3 int_0^1 mu^2 dmu = 1, so
zero scatter and zero RSD recover the isotropic short-times-long weight.
Linear Kaiser RSD modify the long galaxy leg; the nearly transverse short
leg retains its real-space spectrum. This local-shell model does not add
nonlinear RSD, outliers, or bin migration.
"""
import numpy as np
from scipy.integrate import simpson


def joint_mode_integral(bins, distances, pgg_short, cmb, kl, pgg_long,
                        pgv, shot, sigma_chi, angular_order=128, *,
                        rsd_beta=0., pgg_long_coherent=None):
    """Return [z,k-bin] short/long integrals, in the input's unit system.

    pgg inputs include shot noise. sigma_chi=c*sigma_z/H(z) in comoving
    units (c=1 in the repository). Integrate actual short samples, including
    exact CMB-support boundaries, rather than using short-bin centers.

    Input spectra are in real space. ``rsd_beta=f/b_L`` can be a scalar,
    [z], or [z,k_L] array. The long-leg factor R=1+rsd_beta*mu_L**2
    multiplies Pgv by R and its coherent galaxy covariance by R**2. Pass
    the two-halo [z,k_L] spectrum as ``pgg_long_coherent`` to leave the
    one-halo contribution unchanged by RSD. When omitted, all Pgg above
    Poisson shot noise is treated as coherent. Shot noise is unchanged.
    The default beta=0 preserves the no-RSD calculation.
    """
    bins, distances, pgg_short, kl, pgg_long, pgv, shot, sigma_chi = map(
        lambda x:np.asarray(x,dtype=float),
        (bins,distances,pgg_short,kl,pgg_long,pgv,shot,sigma_chi))
    kz=np.unique(bins.ravel());nz=len(distances)
    assert pgg_short.shape==(nz,len(kz)) and pgg_long.shape==pgv.shape==(nz,len(kl))
    assert shot.shape==sigma_chi.shape==(nz,)
    beta=np.asarray(rsd_beta,dtype=float)
    if beta.ndim==1:
        if beta.shape!=(nz,):
            raise ValueError('rsd_beta must be scalar, [z], or [z,k_L]')
        beta=beta[:,None]
    try:
        beta=np.broadcast_to(beta,(nz,len(kl)))
    except ValueError as error:
        raise ValueError('rsd_beta must be scalar, [z], or [z,k_L]') from error
    if not np.all(np.isfinite(beta)) or np.any(beta<0):
        raise ValueError('finite nonnegative rsd_beta required')
    if np.any(sigma_chi<0) or not np.all(np.isfinite(sigma_chi)):
        raise ValueError('finite nonnegative radial scatter required')
    if np.any(pgg_short<shot[:,None]*(1-1e-12)) or np.any(pgg_long<shot[:,None]*(1-1e-12)):
        raise ValueError('total Pgg must include undamped Poisson shot noise')
    clustered=pgg_long-shot[:,None]
    if pgg_long_coherent is None:
        coherent=clustered
    else:
        coherent=np.asarray(pgg_long_coherent,dtype=float)
        if coherent.shape!=pgg_long.shape:
            raise ValueError('pgg_long_coherent must have shape [z,k_L]')
        if (not np.all(np.isfinite(coherent)) or np.any(coherent<0)
                or np.any(coherent>clustered*(1+1e-12))):
            raise ValueError('pgg_long_coherent must lie between zero and clustered Pgg')
    mu,w=np.polynomial.legendre.leggauss(angular_order);mu=(mu+1)/2;w=w/2
    output=np.zeros((nz,len(bins)))
    for iz,distance in enumerate(distances):
        q=np.exp(-(sigma_chi[iz]*kl[:,None]*mu[None,:])**2)
        rsd_squared=(1+beta[iz,:,None]*mu[None,:]**2)**2
        if pgg_long_coherent is None:
            long_clustered=rsd_squared*clustered[iz,:,None]
        else:
            long_clustered=clustered[iz,:,None]+(rsd_squared-1)*coherent[iz,:,None]
        long_observed=q*long_clustered+shot[iz]
        # With no shot noise the known window cancels analytically, even
        # where it underflows. Kaiser factors also cancel if all power is
        # coherent; a one-halo covariance contribution prevents that.
        long_ratio=(rsd_squared*pgg_long[iz,:,None]/long_clustered if shot[iz]==0 else
                    q*rsd_squared*pgg_long[iz,:,None]/long_observed)
        base_long=kl**2*pgv[iz]**2/pgg_long[iz]
        for j,samples in enumerate(bins):
            lower=max(samples[0],cmb.ell_min/distance);upper=min(samples[-1],cmb.ell_max/distance)
            if not lower<upper:continue
            ks=np.r_[lower,samples[(samples>lower)&(samples<upper)],upper]
            ps=np.interp(ks,kz,pgg_short[iz]);ell=distance*ks
            if lower==cmb.ell_min/distance:ell[0]=cmb.ell_min
            if upper==cmb.ell_max/distance:ell[-1]=cmb.ell_max
            inv=np.asarray(cmb.inverse_ClTT(ell))
            short_observed=q[:,:,None]*(ps[None,None,:]-shot[iz])+shot[iz]
            short_ratio=(np.ones_like(short_observed) if shot[iz]==0 else
                         q[:,:,None]*ps[None,None,:]/short_observed)
            angular=np.sum((3*mu**2*w)[None,:,None]*long_ratio[:,:,None]*short_ratio,axis=1)
            short=simpson(angular*(ks*inv/ps)[None,:],x=ks,axis=1)
            output[iz,j]=simpson(base_long*short*(kl<samples[0]/3),x=kl)
    if not np.all(np.isfinite(output)) or np.any(output<0):
        raise ValueError('invalid joint mode integral')
    return output
