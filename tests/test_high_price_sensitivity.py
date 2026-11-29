"""分割比例完整窗口核验、100%锚点、同样本、无未来依赖与组合尺度。"""
import numpy as np
import pandas as pd

from quantlab.factors.high_price_reversal import factor
from quantlab.research.high_price_sensitivity import fraction_scores, zscore_on_formation


def fixture():
    rng = np.random.default_rng(61)
    c = pd.DataFrame(100*np.exp(rng.normal(0, .02, (50, 15)).cumsum(axis=0)),
                     index=pd.bdate_range("2024-01-01", periods=50))
    return {"close": c, "high": c*1.01, "low": c*.99, "volume": c*0+1e6}


def test_quarter_matches_frozen_factor_and_full_window_matches_daily_mean():
    fields = fixture()
    result = fraction_scores(fields)
    np.testing.assert_allclose(result[.25], factor(fields), rtol=0, atol=1e-14, equal_nan=True)
    expected = -(fields["close"]/fields["close"].shift(1)-1).rolling(20, min_periods=20).mean()
    np.testing.assert_allclose(result[1.], expected, rtol=0, atol=1e-14, equal_nan=True)
    for frame in result.values():
        pd.testing.assert_frame_equal(frame.notna(), result[.25].notna())


def test_scalar_selection_and_future_invariance():
    fields = fixture()
    result = fraction_scores(fields)
    for f, panel in result.items():
        k = int(20*f)
        c = fields["close"][0]
        r = c/c.shift(1)-1
        for t in (20, 30, 40):
            days = c.iloc[t-19:t+1].sort_values(kind="stable").index[-k:]
            assert np.isclose(panel.iloc[t, 0], -r.loc[days].mean())
    fields["close"].iloc[-1] *= 2
    changed = fraction_scores(fields)
    for f in result:
        pd.testing.assert_frame_equal(result[f].iloc[:-1], changed[f].iloc[:-1])


def test_zscore_uses_formation_not_future_and_common_scale():
    a = fixture()["close"]
    mask = a.notna()
    mask.iloc[:, :2] = False
    z = zscore_on_formation(a, mask, min_samples=10)
    assert z.iloc[:, :2].isna().all().all()
    np.testing.assert_allclose(z.mean(axis=1), 0, atol=1e-12)
    np.testing.assert_allclose(z.std(axis=1, ddof=0), 1, atol=1e-12)
    np.testing.assert_allclose(zscore_on_formation(3*a+5, mask, min_samples=10), z, atol=1e-12, equal_nan=True)
