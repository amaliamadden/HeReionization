import numpy as np
import pytest

from core.camb_wrapper import Power_Spectra
from core.my_units import Mpc


REDSHIFTS = np.array([3.7, 3.6, 3.5])
KMIN = 1.0e-2 / Mpc
KMAX = 2.0e-1 / Mpc


def test_camb_redshifted_outputs_match_independent_singleton_runs():
    multi_power = Power_Spectra()
    k_linear, pk_linear = multi_power.lin_spec(REDSHIFTS, KMIN, KMAX, n=7)
    k_nonlinear, pk_nonlinear = multi_power.nl_spec(
        REDSHIFTS,
        KMIN,
        KMAX,
        n=7,
    )

    # This call deliberately uses a fresh wrapper. Growth output must not
    # depend on redshifts retained from either power-spectrum calculation.
    f_multi = Power_Spectra().f(REDSHIFTS, KMIN, KMAX)

    pk_linear_single = []
    pk_nonlinear_single = []
    f_single = []
    for redshift in REDSHIFTS:
        singleton = Power_Spectra()
        k_linear_one, pk_linear_one = singleton.lin_spec(
            [redshift],
            KMIN,
            KMAX,
            n=7,
        )
        k_nonlinear_one, pk_nonlinear_one = singleton.nl_spec(
            [redshift],
            KMIN,
            KMAX,
            n=7,
        )
        f_one = Power_Spectra().f([redshift], KMIN, KMAX)

        np.testing.assert_array_equal(k_linear, k_linear_one)
        np.testing.assert_array_equal(k_nonlinear, k_nonlinear_one)
        pk_linear_single.append(pk_linear_one[0])
        pk_nonlinear_single.append(pk_nonlinear_one[0])
        f_single.append(f_one[0])

    np.testing.assert_allclose(
        pk_linear,
        np.stack(pk_linear_single),
        rtol=2.0e-7,
        atol=0.0,
    )
    np.testing.assert_allclose(
        pk_nonlinear,
        np.stack(pk_nonlinear_single),
        rtol=2.0e-7,
        atol=0.0,
    )
    np.testing.assert_allclose(
        f_multi,
        np.asarray(f_single),
        rtol=2.0e-7,
        atol=0.0,
    )


@pytest.mark.parametrize(
    "redshifts",
    [
        [3.5, 3.6, 3.7],
        [3.7, 3.5, 3.6],
        [3.7, 3.6, 3.6],
    ],
)
def test_camb_wrapper_rejects_noncanonical_requested_order(redshifts):
    with pytest.raises(AssertionError, match="strictly decreasing"):
        Power_Spectra().lin_spec(redshifts, KMIN, KMAX, n=3)
