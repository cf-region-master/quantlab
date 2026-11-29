"""因子相关性分析：量切割定义、标量相关、共同样本、并列与无前视。"""
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from quantlab.research.reversal_correlations import correlation_tables, high_volume_reversal


def test_volume_score_matches_scalar_and_future_changes_do_not_change_past():
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2024-01-01", periods=30)
    c = pd.DataFrame(100*np.exp(rng.normal(0, .02, (30, 5)).cumsum(axis=0)), index=dates, columns=list("ABCDE"))
    v = pd.DataFrame(rng.integers(100, 1000, (30, 5)), index=dates, columns=c.columns)
    fields = {"close": c, "volume": v}
    actual = high_volume_reversal(fields)
    for t in range(20, len(dates)):
        for code in c.columns:
            order = v[code].iloc[t-19:t+1].sort_values(kind="stable").index[-5:]
            expected = -(c[code]/c[code].shift(1)-1).loc[order].mean()
            np.testing.assert_allclose(actual.iloc[t][code], expected, atol=1e-14)
    v.iloc[-1] *= 100
    pd.testing.assert_frame_equal(actual.iloc[:-1], high_volume_reversal(fields).iloc[:-1])
    v.iloc[5, 0] = 0
    assert np.isnan(high_volume_reversal(fields).iloc[20, 0])


def test_same_sample_correlations_match_independent_scalar_and_overlap():
    idx = pd.bdate_range("2024-01-01", periods=2)
    a = pd.DataFrame(np.tile(np.arange(300), (2, 1)), index=idx, columns=[f"S{i:03d}" for i in range(300)], dtype=float)
    b = a.copy()
    c = -a
    b.iloc[0, 0] = np.nan
    formed = a.notna()
    daily, coverage = correlation_tables({"a": a, "b": b, "c": c}, formed)
    first = daily[daily.date.eq(idx[0])]
    assert first.n_common.eq(299).all()
    row = first[first.factor_b.eq("b")].iloc[0]
    valid = a.iloc[0].notna() & b.iloc[0].notna() & c.iloc[0].notna()
    assert np.isclose(row.pearson, pearsonr(a.iloc[0][valid], b.iloc[0][valid]).statistic)
    assert np.isclose(row.spearman, spearmanr(a.iloc[0][valid], b.iloc[0][valid]).statistic)
    assert row.top_overlap_fraction == 1
    assert first[first.factor_b.eq("c")].top_overlap_fraction.eq(0).all()
    assert coverage.n_common.tolist() == [299, 300]


def test_ties_are_deterministic_under_column_reordering_and_constant_days_skipped():
    rng = np.random.default_rng(5)
    a = pd.DataFrame(rng.integers(0, 4, (3, 250)), columns=[f"S{i:03d}" for i in range(250)])
    b = pd.DataFrame(rng.integers(0, 4, (3, 250)), columns=a.columns)
    a.iloc[-1] = 1
    mask = a.notna()
    original, coverage = correlation_tables({"a": a, "b": b}, mask)
    reverse, _ = correlation_tables({"a": a.iloc[:, ::-1], "b": b.iloc[:, ::-1]}, mask.iloc[:, ::-1])
    pd.testing.assert_frame_equal(original, reverse)
    assert not coverage.evaluated.iloc[-1]
