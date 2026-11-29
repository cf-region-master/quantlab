"""价格切割日收益的标量核验、同日信息、完整窗口和M控制。"""
import numpy as np
import pandas as pd
import pytest

from quantlab.research.price_split_momentum import SIGNALS, residualize_formed, split_momentum


def fixture(n=30, stocks=8):
    rng = np.random.default_rng(14)
    dates = pd.bdate_range("2024-01-01", periods=n)
    close = pd.DataFrame(100*np.exp(rng.normal(0, .03, (n, stocks)).cumsum(axis=0)),
                         index=dates, columns=[f"S{i}" for i in range(stocks)])
    return {"close": close, "high": close*1.01, "low": close*.99,
            "volume": close*0+1e6, "suspended": close*0 > 1}


def test_matches_scalar_groups_and_weighted_reconstruction():
    fields = fixture()
    result = split_momentum(fields)
    for t in range(20, len(fields["close"])):
        for code in fields["close"].columns:
            prices = fields["close"][code].iloc[t-19:t+1]
            returns = fields["close"][code].pct_change(fill_method=None).reindex(prices.index)
            order = prices.sort_values(kind="stable").index
            assert result["high_mean"].iloc[t][code] == pytest.approx(returns.loc[order[-5:]].mean())
            assert result["low_mean"].iloc[t][code] == pytest.approx(returns.loc[order[:5]].mean())
            assert result["M20"].iloc[t][code] == pytest.approx(np.prod(1+returns)-1)
    np.testing.assert_allclose(result["mean_return"],
                               .25*(result["high_mean"]+result["low_mean"])+.5*result["middle_mean"], equal_nan=True)
    assert result["M20"].iloc[:20].isna().all().all()


def test_minimum_effective_days_and_missing_previous_close():
    fields = fixture()
    fields["high"].iloc[1:11, 0] = fields["low"].iloc[1:11, 0]  # 有效10天。
    fields["high"].iloc[1:12, 1] = fields["low"].iloc[1:12, 1]  # 有效9天。
    strict = split_momentum(fields)
    paper = split_momentum(fields, min_valid=10)
    assert np.isnan(strict["high_mean"].iloc[20, 0])
    assert paper["n_effective"].iloc[20, 0] == 10
    assert paper["n_group"].iloc[20, 0] == 2
    assert np.isnan(paper["high_mean"].iloc[20, 1])
    fields["close"].iloc[0, 0] = np.nan
    assert np.isnan(split_momentum(fields, min_valid=10)["M20"].iloc[20, 0])


def test_future_changes_and_column_order_leave_past_scores_unchanged():
    fields = fixture()
    before = split_momentum(fields)
    reversed_columns = split_momentum({k: v.iloc[:, ::-1] for k, v in fields.items()})
    for key in SIGNALS:
        pd.testing.assert_frame_equal(before[key], reversed_columns[key].reindex(columns=before[key].columns))
    for key in ("close", "high", "low"):
        fields[key].iloc[-1] *= 1.2
    after = split_momentum(fields)
    for key in SIGNALS:
        pd.testing.assert_frame_equal(before[key].iloc[:-1], after[key].iloc[:-1])


def test_residualization_is_formation_only_and_removes_m_component():
    rng = np.random.default_rng(7)
    x = pd.DataFrame(rng.normal(size=(3, 300)))
    independent = pd.DataFrame(rng.normal(size=(3, 300)))
    mask = x.notna()
    d = 2.+3*x+independent
    residual = residualize_formed(d, x, mask)
    assert np.max(np.abs(residual.mean(axis=1))) < 1e-12
    assert np.max(np.abs(residual.corrwith(x, axis=1))) < 1e-12
    changed = d.copy()
    changed.iloc[-1] *= -10
    pd.testing.assert_frame_equal(residual.iloc[:-1], residualize_formed(changed, x, mask).iloc[:-1])
