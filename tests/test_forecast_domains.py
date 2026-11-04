import ast
import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import matplotlib.pyplot as plt

import core.kszfunctions as ksz
import core.surveyclass as surveys


ROOT = Path(__file__).resolve().parents[1]


def test_cmb_common_support_uses_all_headerless_rows_and_rejects_extrapolation():
    assert surveys.CMB_ELL_MIN == pytest.approx(1014.067865668674)
    assert surveys.CMB_ELL_MAX == pytest.approx(10814.548709405975)
    surveys.CMB_HD.ClTT([surveys.CMB_ELL_MIN, surveys.CMB_ELL_MAX])
    for ell in (
        500.0,
        10900.0,
        np.nextafter(surveys.CMB_ELL_MIN, -np.inf),
        np.nextafter(surveys.CMB_ELL_MAX, np.inf),
    ):
        with pytest.raises(ValueError, match="common digitized CMB support"):
            surveys.CMB_HD.ClTT([ell])


def test_cmb_total_matches_independent_raw_template_and_analytic_noise():
    ell = 4321.25
    components = []
    for filename, production_interp in zip(
        ("lensing.csv", "late-ksz.csv", "reio-ksz.csv"),
        (surveys.cmb_lensed, surveys.cmb_late_ksz, surveys.cmb_reio_ksz),
    ):
        table = pd.read_csv(ROOT / "core" / "cmb" / filename, header=None).to_numpy(float)
        cl_nodes = (
            2 * np.pi * table[:, 1] * 1e-12 * surveys.Kelvin**2
            / (table[:, 0] * (table[:, 0] + 1))
        )
        node_index = len(table) // 2
        np.testing.assert_allclose(
            production_interp([table[node_index, 0]]),
            [cl_nodes[node_index]],
            rtol=2e-14,
            atol=0,
        )
        # The established project convention is linear interpolation of C_ell
        # after converting every digitized D_ell node.
        components.append(np.interp(ell, table[:, 0], cl_nodes))
    channel_noise = (
        surveys.CMB_HD.DeltaT**2
        * np.exp(surveys.CMB_HD.theta**2 * ell * (ell + 1) / (8 * np.log(2)))
    )
    expected = sum(components) + 1 / np.sum(1 / channel_noise)
    np.testing.assert_allclose(
        surveys.CMB_HD.ClTT([ell]), [expected], rtol=2e-14, atol=0
    )


def test_log_channel_combination_does_not_overflow():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        log_noise = surveys.CMB_S4.log_noise(np.array([1e8]))
    assert np.isfinite(log_noise).all()
    assert np.isinf(surveys.CMB_S4.noise(np.array([1e8]))).all()


def test_survey_accessors_are_strictly_limited_to_table_support():
    survey = surveys.megamapper
    endpoints = [survey.z_min, survey.z_max]
    np.testing.assert_allclose(endpoints, [2.0, 5.0])
    np.testing.assert_allclose(survey.ng(endpoints), survey.ngarray[[0, -1]])
    np.testing.assert_allclose(survey.bg(endpoints), survey.bgarray[[0, -1]])
    survey.Mg(endpoints)
    for z in (1.9, 5.01):
        for accessor in (survey.ng, survey.bg, survey.Mg):
            with pytest.raises(ValueError, match="outside tabulated support"):
                accessor([z])


class _ConstantCMB:
    def __init__(self, ell_min, ell_max, inverse=1.0):
        self.ell_min = ell_min
        self.ell_max = ell_max
        self.inverse = inverse
        self.calls = []

    def inverse_ClTT(self, ell):
        ell = np.asarray(ell, dtype=float)
        assert np.all(ell >= self.ell_min)
        assert np.all(ell <= self.ell_max)
        self.calls.append(ell.copy())
        return np.full_like(ell, self.inverse)


def test_short_mode_grid_has_shared_edges_and_no_interbin_gaps():
    vector, bins, edges = ksz._build_short_mode_grid(
        0.01, 3.0, nbins=7, points_per_bin=30, logbins=True
    )
    np.testing.assert_array_equal(bins[:, 0], edges[:-1])
    np.testing.assert_array_equal(bins[:, -1], edges[1:])
    np.testing.assert_array_equal(bins[:-1, -1], bins[1:, 0])
    assert len(vector) == 7 * (30 - 1) + 1
    assert np.all(np.diff(vector) > 0)
    with pytest.raises(ValueError, match="linear forecast bins are unsupported"):
        ksz._build_short_mode_grid(
            0.01, 3.0, nbins=7, points_per_bin=30, logbins=False
        )


def test_partial_short_mode_bin_inserts_exact_support_boundaries(monkeypatch):
    monkeypatch.setattr(ksz, "chi", lambda z: np.full_like(np.asarray(z, dtype=float), 10.0))
    cmb = _ConstantCMB(1.5, 3.5)
    expected = 0.5 * (0.35**2 - 0.15**2)

    for samples in (
        np.array([[0.10, 0.20, 0.30, 0.40]]),
        np.array([[0.10, 0.14, 0.26, 0.40]]),
    ):
        integral, supported = ksz._integrate_supported_short_modes(
            samples, np.array([3.0]), np.ones((1, samples.size)), cmb
        )
        assert supported[0, 0]
        assert integral[0, 0] == pytest.approx(expected, rel=1e-13)

    evaluated = np.concatenate(cmb.calls)
    assert np.any(np.isclose(evaluated, 1.5))
    assert np.any(np.isclose(evaluated, 3.5))


def test_short_mode_empty_support_is_zero_and_scaling_is_physical(monkeypatch):
    monkeypatch.setattr(ksz, "chi", lambda z: np.full_like(np.asarray(z, dtype=float), 10.0))
    samples = np.array([
        [0.010, 0.013, 0.017, 0.020],
        [0.100, 0.200, 0.300, 0.400],
        [1.000, 1.300, 1.700, 2.000],
    ])
    pgg = np.ones((1, samples.size))
    base, supported = ksz._integrate_supported_short_modes(
        samples, np.array([3.0]), pgg, _ConstantCMB(1.5, 3.5)
    )
    assert np.array_equal(supported, [[False, True, False]])
    assert np.array_equal(base[0, [0, 2]], [0.0, 0.0])

    cmb_scaled, _ = ksz._integrate_supported_short_modes(
        samples, np.array([3.0]), pgg, _ConstantCMB(1.5, 3.5, inverse=1e-100)
    )
    pgg_scaled, _ = ksz._integrate_supported_short_modes(
        samples, np.array([3.0]), pgg * 1e100, _ConstantCMB(1.5, 3.5)
    )
    np.testing.assert_allclose(
        cmb_scaled[0, 1], base[0, 1] * 1e-100, rtol=2e-14, atol=0
    )
    np.testing.assert_allclose(
        pgg_scaled[0, 1], base[0, 1] * 1e-100, rtol=2e-14, atol=0
    )


def test_invalid_supported_power_is_not_converted_to_no_information(monkeypatch):
    monkeypatch.setattr(ksz, "chi", lambda z: np.full_like(np.asarray(z, dtype=float), 10.0))
    samples = np.array([[0.10, 0.20, 0.30, 0.40]])
    for invalid in (0.0, np.nan, -1.0):
        pgg = np.ones((1, samples.size))
        pgg[0, 1] = invalid
        with pytest.raises(ValueError, match="Pgg"):
            ksz._integrate_supported_short_modes(
                samples, np.array([3.0]), pgg, _ConstantCMB(1.5, 3.5)
            )


class _ForecastSurvey:
    fsky = 0.5
    z_min = 1.9
    z_max = 4.45

    def valid_redshift_mask(self, z):
        z = np.asarray(z)
        return (z >= self.z_min) & (z <= self.z_max)

    def validate_redshifts(self, z):
        if not np.all(self.valid_redshift_mask(z)):
            raise ValueError("outside tabulated support")

    def ng(self, z):
        self.validate_redshifts(z)
        return np.ones_like(np.asarray(z, dtype=float))


class _ForecastBubble:
    def __init__(self, z=(4.0, 3.0, 2.0)):
        self.z = np.asarray(z, dtype=float)
        self.xe = np.full_like(self.z, 0.5)

    def Pge1h(self, k, survey):
        return np.ones((len(self.z), len(k)))

    def Pge2h(self, k, survey):
        return np.ones((len(self.z), len(k)))


def _mock_power(kmin, kmax, survey, zarray, n=100, **kwargs):
    return np.logspace(np.log10(kmin), np.log10(kmax), n), np.ones((len(zarray), n))


def test_forecasts_validate_redshift_domains_before_expensive_work(monkeypatch):
    bubble = _ForecastBubble()
    with pytest.raises(ValueError, match="linear forecast bins are unsupported"):
        ksz.SNR(_ForecastSurvey(), _ConstantCMB(1, 2), bubble, logbins=False)
    with pytest.raises(ValueError, match="linear forecast bins are unsupported"):
        ksz.Delta_Pge(
            _ForecastSurvey(), _ConstantCMB(1, 2), bubble, 2.2, 3.8,
            logbins=False, compute_pge=False,
        )
    with pytest.raises(ValueError, match="outside tabulated support"):
        ksz.Delta_Pge(
            _ForecastSurvey(), _ConstantCMB(1, 2), bubble, 3.0, 4.7,
            compute_pge=False,
        )
    with pytest.raises(ValueError, match="strictly descending"):
        ksz.SNR(_ForecastSurvey(), _ConstantCMB(1, 2), _ForecastBubble((2, 3, 4)))


def test_nonfinite_pge_inside_survey_support_is_an_error():
    class CorruptBubble(_ForecastBubble):
        def Pge1h(self, k, survey):
            result = super().Pge1h(k, survey)
            result[1, 0] = np.nan
            return result

    with pytest.raises(ValueError, match="Pge is non-finite"):
        ksz.Delta_Pge(
            _ForecastSurvey(), _ConstantCMB(1, 2), CorruptBubble(),
            2.2, 3.8, nzbins=3, nkbins=3, kSmin=0.1, kSmax=1.0,
        )


def test_no_supported_short_modes_give_zero_snr_and_infinite_delta(monkeypatch):
    monkeypatch.setattr(ksz, "Pgg1h", _mock_power)
    monkeypatch.setattr(ksz, "Pgg2h", _mock_power)
    monkeypatch.setattr(ksz, "Pgv2h", _mock_power)
    monkeypatch.setattr(ksz, "chi", lambda z: np.ones_like(np.asarray(z, dtype=float)))
    monkeypatch.setattr(ksz, "H", lambda z: np.ones_like(np.asarray(z, dtype=float)))
    survey = _ForecastSurvey()
    bubble = _ForecastBubble()
    cmb = _ConstantCMB(10.0, 20.0)

    snr2 = ksz.SNR(survey, cmb, bubble, nbins=3, kSmin=0.1, kSmax=1.0)
    assert np.array_equal(snr2, np.zeros(3))
    result = ksz.Delta_Pge(
        survey, cmb, bubble, 2.2, 3.8, nzbins=3,
        nkbins=3, kSmin=0.1, kSmax=1.0, compute_pge=False,
    )
    assert np.isinf(result[3]).all()


def test_snr_rejects_corrupted_long_mode_power(monkeypatch):
    monkeypatch.setattr(ksz, "Pgg1h", _mock_power)
    monkeypatch.setattr(ksz, "Pgg2h", _mock_power)

    def corrupt_pgv(kmin, kmax, survey, zarray, n=100, **kwargs):
        k, values = _mock_power(kmin, kmax, survey, zarray, n=n)
        values[0, 0] = np.nan
        return k, values

    monkeypatch.setattr(ksz, "Pgv2h", corrupt_pgv)
    monkeypatch.setattr(ksz, "chi", lambda z: np.ones_like(np.asarray(z, dtype=float)))
    monkeypatch.setattr(ksz, "H", lambda z: np.ones_like(np.asarray(z, dtype=float)))
    with pytest.raises(ValueError, match="long-mode Pgv"):
        ksz.SNR(
            _ForecastSurvey(), _ConstantCMB(0.05, 2.0), _ForecastBubble(),
            nbins=3, kSmin=0.1, kSmax=1.0,
        )


def test_paper_redshift_sweep_stops_at_survey_table_limit():
    notebook = json.loads((ROOT / "test_notebooks/paper figures.ipynb").read_text())
    source = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
    sweeps = []
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue
        tree = ast.parse("".join(cell.get("source", [])))
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id == "sweep_redshift_bins"):
                bounds = {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords
                          if kw.arg in ("z_start", "z_end")}
                surveys.VRO.validate_redshifts([bounds["z_start"], bounds["z_end"]])
                surveys.megamapper.validate_redshifts([bounds["z_start"], bounds["z_end"]])
                sweeps.append(bounds)
    assert sweeps, "publication notebook must exercise its redshift sweep"
    assert "np.any(np.isnan(Pge_err)) or np.any(Pge_err <= 0)" in source
    assert "errorbar_mask = ~np.isposinf(Pge_err)" in source


def test_notebook_errorbar_helper_rejects_corruption_and_omits_only_no_information(monkeypatch):
    notebook = json.loads((ROOT / "test_notebooks/paper figures.ipynb").read_text())
    function = None
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue
        tree = ast.parse("".join(cell.get("source", [])))
        function = next(
            (
                node for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name == "plot_Pge_errorbar"
            ),
            function,
        )
    assert function is not None

    namespace = {
        "np": np,
        "plt": plt,
        "os": os,
        "Mpc": 1.0,
        "DEFAULT_FIGSIZE": (4, 3),
        "LABEL_FONTSIZE": 10,
        "TICK_FONTSIZE": 9,
        "LEGEND_FONTSIZE": 8,
        "LEGEND_TITLE_FONTSIZE": 8,
        "SAVE_KWARGS": {},
        # Shared paper styling (forecasts/figures/plotstyle.py); the fakes below stand in for its axes and saving.
        "paper_subplots": lambda _filename, **kwargs: plt.subplots(**kwargs),
        "save_paper_figure": lambda *_args, **_kwargs: None,
    }
    exec(compile(ast.Module(body=[function], type_ignores=[]), "<notebook>", "exec"), namespace)
    plot = namespace["plot_Pge_errorbar"]

    class FakeAxis:
        def __init__(self):
            self.errorbar_x = None

        def errorbar(self, x, *_args, **_kwargs):
            self.errorbar_x = np.asarray(x)

        def __getattr__(self, _name):
            return lambda *_args, **_kwargs: None

    class FakeFigure:
        def tight_layout(self, *_args, **_kwargs):
            pass

    axis = FakeAxis()
    monkeypatch.setattr(plt, "subplots", lambda **_kwargs: (FakeFigure(), axis))
    monkeypatch.setattr(plt, "savefig", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(plt, "show", lambda: None)

    plot(
        np.array([1.0, 2.0]), np.array([3.0, 4.0]), np.array([0.5, np.inf]),
        ".", "unused.pdf",
    )
    np.testing.assert_array_equal(axis.errorbar_x, [1.0])

    for corrupt in (np.array([0.5, np.nan]), np.array([0.5, -1.0])):
        with pytest.raises(ValueError, match="uncertainties must be positive"):
            plot(np.array([1.0, 2.0]), np.array([3.0, 4.0]), corrupt, ".", "unused.pdf")
