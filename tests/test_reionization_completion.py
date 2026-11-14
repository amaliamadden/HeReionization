import csv
import warnings

import numpy as np
import pytest

from QLFmodel import qlf_functions as qlf
from core.kszfunctions import KSZ_coeff
from core.my_units import Mpc, MSolar, Year
from core.survey_inputs import megamapper_source_inputs
from core.surveyclass import GalaxySurvey

# Completed rows lie below the shared forecast range (z>=2.6), so use the
# MegaMapper tables over their full 2<=z<=5 support.
megamapper = GalaxySurvey(*megamapper_source_inputs(), 0.5)


def test_capping_preserves_redshifts_and_the_fraction_at_each_epoch():
    requested = np.array([2.0, 4.0, 2.4, 3.0])
    z, fraction = qlf.x_HeIII_capped(3, requested)
    np.testing.assert_array_equal(z, np.sort(requested)[::-1])
    expected = np.clip(qlf.get_x_HeIII_history()((3, z)), 0, 1)
    np.testing.assert_array_equal(fraction, expected)
    np.testing.assert_array_equal(fraction[-2:], [1.0, 1.0])
    # Completion is independent of which other redshifts were requested.
    assert qlf.x_HeIII_capped(3, [2.0])[1][0] == fraction[-1]


def test_overlap_factor_has_finite_exact_endpoints():
    with np.errstate(all='raise'):
        result = qlf.overlap_factor([0, 1e-12, 0.5, 1-1e-12, 1])
    assert np.isfinite(result).all()
    assert result[0] == 1 and result[-1] == 0
    assert result[2] == pytest.approx(0.5/np.log(2))
    for bad in [-0.1, 1.01, np.nan]:
        with pytest.raises(ValueError):
            qlf.overlap_factor(bad)


@pytest.fixture(scope='module')
def completion_csv(tmp_path_factory):
    path = tmp_path_factory.mktemp('completed') / 'bubbles.csv'
    qlf.write_N_M_V_file(
        path, [3.5, 2.4, 2.0], t_q=1e4*Year, Me=5e11*MSolar,
        C=3, nbins=200,
    )
    return path


def test_generated_csv_labels_completed_rows_with_the_actual_fraction(completion_csv):
    with completion_csv.open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        z = float(row['zf'])
        expected = float(np.clip(qlf.get_x_HeIII_history()((3, z)), 0, 1))
        assert float(row['xe']) == expected
        assert np.isfinite(float(row['N_b(V)']))


@pytest.mark.parametrize('profile', ['top_hat', 'tanh'])
def test_completed_model_rows_give_exactly_zero_signal(completion_csv, profile, monkeypatch):
    original = qlf.bubble_profiles.tanh_window_interpolated

    def active_windows_only(*args, **kwargs):
        assert kwargs['z'] == 3.5, 'completed rows must not calculate a bubble window'
        return original(*args, **kwargs)

    monkeypatch.setattr(qlf.bubble_profiles, 'tanh_window_interpolated', active_windows_only)
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        model = qlf.QLF_model(
            str(completion_csv), bubble_profile=profile,
            profile_n_r=65, profile_n_interp=8,
        )
        k = np.array([0.1, 0.2])/Mpc
        one = model.Pge1h(k, megamapper)
        two = model.Pge2h(k, megamapper)
        beta = model.beta_He(k)
        window = model._bubble_window(k)
        coefficient = KSZ_coeff(model)
    completed = model.x_HeIII == 1
    assert completed.sum() == 2
    for result in (one, two, beta, window):
        assert np.isfinite(result).all()
        assert (result[completed] == 0).all()
    for name in ('F', 'R_eff', 'V_eff', 'dR_eff', 'PR', 'PV0', 'xtot'):
        assert np.isfinite(getattr(model, name)).all()
    assert (model.PR[completed] == 0).all()
    assert (model.x_HeIII_poisson[completed] == 1).all()
    assert np.isfinite(coefficient).all()
    assert (coefficient[completed] != 0).all()  # the mean electron background remains
    np.testing.assert_array_equal(one, model.Pge1h(k, megamapper))
    np.testing.assert_array_equal(two, model.Pge2h(k, megamapper))
