import numpy as np
import pytest

from forecasts.figures.bandpower_plotting import model_matched_bin_centers


def test_steep_power_law_is_placed_at_the_analytic_effective_k():
    edges = np.array([1., 2., 4.])
    k = np.geomspace(1.05, 3.9, 24)
    power = 7*k**-3
    weights = k**2
    bands = np.array([np.average(power[(k>=lo)&(k<=hi)],
                     weights=weights[(k>=lo)&(k<=hi)]) for lo, hi in zip(edges[:-1], edges[1:])])
    unchanged = bands.copy()
    actual = model_matched_bin_centers(edges, k, power, bands, power_transform=np.log)
    np.testing.assert_allclose(actual, (7/bands)**(1/3), rtol=1e-14)
    np.testing.assert_array_equal(bands, unchanged)
    assert np.all((actual > edges[:-1]) & (actual < edges[1:]))


def test_flat_and_nonmonotonic_curves_have_deterministic_within_bin_positions():
    assert model_matched_bin_centers([1., 4.], [1., 3., 4.], [5., 5., 5.], [5.])[0] == pytest.approx(2.)
    # Two crossings at sqrt(2) and sqrt(6); the latter is nearer k=2 in log k.
    actual = model_matched_bin_centers([1., 4.], [1., 2., 3., 4.], [-1., 1., -1., -2.], [0.])
    assert actual[0] == pytest.approx(np.sqrt(6))


def test_signed_bandpower_matches_a_symlog_display():
    from matplotlib.scale import SymmetricalLogTransform
    transform = SymmetricalLogTransform(base=10, linthresh=10, linscale=1).transform
    k, power, mean = np.array([1., 2.]), np.array([30., -20.]), np.array([-2.])
    position = model_matched_bin_centers([1., 2.], k, power, mean, power_transform=transform)
    displayed = np.interp(np.log(position), np.log(k), transform(power))
    np.testing.assert_allclose(displayed, transform(mean), atol=1e-14)


def test_unbracketed_band_and_invalid_k_are_rejected():
    with pytest.raises(ValueError, match='not bracketed'):
        model_matched_bin_centers([1., 2.], [1., 2.], [1., 2.], [3.])
    with pytest.raises(ValueError, match='positive'):
        model_matched_bin_centers([0., 2.], [1., 2.], [1., 2.], [1.5])
