"""理想换手率：真实换手率输入、时间内价格分组与数据接口单位换算。"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from quantlab.factors.user_code import FactorCodeError, compute_user_factor

CODE = (Path(__file__).resolve().parents[1]/"examples/factors/ideal_turnover.py").read_text()


def fixture(n=20):
    dates = pd.bdate_range("2024-01-01", periods=n)
    close = pd.DataFrame({"000001": np.arange(1, n+1), "000002": np.arange(n, 0, -1),
                          "000003": np.arange(1, n+1), "000004": np.arange(1, n+1)}, index=dates, dtype=float)
    rate = pd.DataFrame(np.tile(np.arange(1, n+1)[:, None]*.001, (1, 4)), index=dates, columns=close.columns)
    return {"close": close, "low": close*.99, "high": close*1.01,
            "volume": pd.DataFrame(1e6, index=dates, columns=close.columns), "turnover_rate": rate}


def test_price_sort_and_positive_direction_match_scalar_reference():
    fields = fixture()
    out = compute_user_factor(CODE, fields)
    assert out.iloc[:19].isna().all().all()
    for code in out.columns:
        order = fields["close"][code].sort_values(kind="stable").index
        expected = fields["turnover_rate"].loc[order[:5], code].mean()-fields["turnover_rate"].loc[order[-5:], code].mean()
        assert out.iloc[-1][code] == pytest.approx(expected)
    assert out.iloc[-1]["000001"] == pytest.approx(-.015)
    assert out.iloc[-1]["000002"] == pytest.approx(.015)


def test_invalid_turnover_and_price_days_are_not_imputed():
    fields = fixture()
    fields["turnover_rate"].iloc[9:, 2] = np.nan
    fields["high"].iloc[10:, 3] = fields["low"].iloc[10:, 3]
    out = compute_user_factor(CODE, fields)
    assert np.isnan(out.iloc[-1]["000003"])
    assert out.iloc[-1]["000004"] == pytest.approx(-.008)
    for bad in (0., -1., np.inf):
        fields["turnover_rate"].iloc[9:, 2] = bad
        assert np.isnan(compute_user_factor(CODE, fields).iloc[-1]["000003"])


def test_future_changes_do_not_change_past_and_volume_is_not_a_substitute():
    fields = fixture(24)
    before = compute_user_factor(CODE, fields)
    fields["turnover_rate"].iloc[-1] *= 10
    fields["close"].iloc[-1] *= 10
    after = compute_user_factor(CODE, fields)
    pd.testing.assert_frame_equal(before.iloc[:-1], after.iloc[:-1])
    del fields["turnover_rate"]
    with pytest.raises(FactorCodeError, match="缺少真实换手率"):
        compute_user_factor(CODE, fields)


def test_daily_basic_adapter_injects_real_fields_in_ratio_units(tmp_path, monkeypatch):
    from quantlab.data import financial_reports, fundamentals
    from quantlab.storage import store
    fields = fixture()
    expected = fields.pop("turnover_rate")
    raw = expected.rename_axis(index="date", columns="code").stack().rename("turnover_rate").reset_index()
    raw["turnover_rate"] *= 100  # Tushare百分数输入。
    raw["turnover_rate_f"] = raw.turnover_rate*2
    path = tmp_path/"daily_basic.parquet"
    raw.to_parquet(path)
    monkeypatch.setattr(fundamentals, "DAILY_BASIC", path)
    monkeypatch.setattr(financial_reports, "REPORTS", tmp_path/"missing_financial.parquet")
    mk = SimpleNamespace(dates=expected.index, codes=expected.columns.tolist(), fields_for=lambda _: fields)
    fundamentals.clear_cache()
    try:
        loaded = store.factor_input_fields(mk)
        np.testing.assert_allclose(loaded["turnover_rate"], expected)
        np.testing.assert_allclose(loaded["turnover_rate_f"], 2*expected)
        assert loaded["turnover"].equals(loaded["turnover_rate"])
        assert compute_user_factor(CODE, loaded).iloc[-1]["000001"] == pytest.approx(-.015)
    finally:
        fundamentals.clear_cache()


def test_missing_conventional_rate_does_not_use_free_float_rate(tmp_path, monkeypatch):
    from quantlab.data import fundamentals
    path = tmp_path/"daily_basic.parquet"
    pd.DataFrame({"date": [pd.Timestamp("2024-01-01")], "code": ["000001"],
                  "turnover_rate_f": [3.]}).to_parquet(path)
    monkeypatch.setattr(fundamentals, "DAILY_BASIC", path)
    fundamentals.clear_cache()
    try:
        fields = fundamentals.turnover_fields(pd.DatetimeIndex(["2024-01-01"]), ["000001"])
        assert "turnover_rate" not in fields and "turnover" not in fields
        assert fields["turnover_rate_f"].iloc[0, 0] == pytest.approx(.03)
    finally:
        fundamentals.clear_cache()
