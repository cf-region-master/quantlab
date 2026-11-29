"""截面回归：独立lstsq核验、截距/正交、未来不改过去、共同形成成员。"""
import numpy as np
import pandas as pd

from quantlab.research.cross_section_residual import regress_daily


def fixture():
    rng = np.random.default_rng(9)
    idx = pd.bdate_range("2024-01-01", periods=4)
    cols = [f"S{i}" for i in range(300)]
    x = pd.DataFrame(rng.normal(0, .1, (4, 300)), index=idx, columns=cols)
    v = pd.DataFrame(rng.uniform(.01, .08, (4, 300)), index=idx, columns=cols)
    y = .03+.08*x-.3*v+pd.DataFrame(rng.normal(0, .005, (4, 300)), index=idx, columns=cols)
    return y, {"ordinary": x, "vol20": v}, x.notna()


def test_matches_independent_full_design_lstsq_and_orthogonality():
    y, predictors, formed = fixture()
    result, fits = regress_daily(y, predictors, formed)
    for row in fits.itertuples():
        x = np.column_stack([np.ones(300), predictors["ordinary"].loc[row.date], predictors["vol20"].loc[row.date]])
        coefficients = np.linalg.lstsq(x, y.loc[row.date], rcond=None)[0]
        expected = y.loc[row.date]-x@coefficients
        np.testing.assert_allclose(result.loc[row.date], expected, atol=1e-13)
        np.testing.assert_allclose([row.intercept, row.beta_ordinary, row.beta_vol20], coefficients, atol=1e-12)
        assert abs(row.mean_residual) < 1e-12
        assert abs(row.corr_residual_ordinary) < 1e-12 and abs(row.corr_residual_vol20) < 1e-12
        assert np.isclose(row.std_retention**2, 1-row.r_squared)


def test_future_values_do_not_change_prior_fits_and_missing_members_are_not_filled():
    y, predictors, formed = fixture()
    formed.iloc[0, :20] = False
    y.iloc[1, :10] = np.nan
    original, fits = regress_daily(y, predictors, formed)
    assert original.iloc[0, :20].isna().all()
    assert original.iloc[1, :10].isna().all()
    assert fits.n_formed.tolist() == [280, 290, 300, 300]
    y.iloc[-1] *= -10
    changed, _ = regress_daily(y, predictors, formed)
    pd.testing.assert_frame_equal(original.iloc[:-1], changed.iloc[:-1])


def test_constant_or_insufficient_design_is_missing_not_zero():
    y, predictors, formed = fixture()
    predictors["ordinary"].iloc[0] = 1
    formed.iloc[1, :101] = False
    result, fits = regress_daily(y, {"ordinary": predictors["ordinary"]}, formed)
    assert result.iloc[:2].isna().all().all()
    assert len(fits) == 2
