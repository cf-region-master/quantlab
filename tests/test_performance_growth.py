"""财报PIT、单季转换、加速度及亏损/缺失边界；数据全部为可控合成财报。"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from quantlab.data.financial_reports import build_panels, normalize_reports
from quantlab.factors.performance_growth import op_financial_metric


def reports_fixture():
    rows = []
    quarters = pd.period_range("2021Q1", "2023Q1", freq="Q-DEC")
    profits = [10, 20, 30, 40, 13, 32, 39, 52, 20]
    revenues = [100]*4+[110, 120, 130, 140, 150]
    cumulative_np = cumulative_rev = 0
    for q, profit, revenue in zip(quarters, profits, revenues):
        if q.quarter == 1:
            cumulative_np = cumulative_rev = 0
        cumulative_np += profit
        cumulative_rev += revenue
        end = q.end_time.normalize()
        ann = pd.Timestamp("2022-08-01") if q == pd.Period("2022Q2") else end+pd.Timedelta(days=30)
        rows.append(dict(code="000001", period_end=end, ann_date=ann,
                         net_profit=cumulative_np*1e6, deducted_net_profit=cumulative_np*.8e6,
                         revenue=cumulative_rev*1e6, total_assets=500e6))
    return pd.DataFrame(rows)


def test_single_quarter_yoy_acceleration_and_next_day_availability():
    dates = pd.bdate_range("2022-07-29", "2022-08-03")
    panels = build_panels(reports_fixture(), dates, ["000001"])
    assert panels["np_yoy"].loc["2022-08-01", "000001"] == pytest.approx(.3)
    assert panels["np_yoy"].loc["2022-08-02", "000001"] == pytest.approx(.6)
    assert panels["deducted_np_yoy"].loc["2022-08-02", "000001"] == pytest.approx(.6)
    assert panels["np_yoy_accel"].loc["2022-08-02", "000001"] == pytest.approx(.3)
    assert panels["revenue_yoy"].loc["2022-08-02", "000001"] == pytest.approx(.2)
    assert panels["revenue_yoy_accel"].loc["2022-08-02", "000001"] == pytest.approx(.1)
    assert panels["profit_improvement_assets"].loc["2022-08-02", "000001"] == pytest.approx(12/500)


def test_annual_report_is_fourth_quarter_not_annual_growth():
    p = build_panels(reports_fixture(), pd.bdate_range("2023-01-30", "2023-02-02"), ["000001"])
    assert p["np_yoy"].loc["2023-01-31", "000001"] == pytest.approx(.3)


def test_restatement_updates_only_after_actual_announcement_and_does_not_roll_back_quarter():
    base = reports_fixture()
    revision = base[base.period_end.eq(pd.Timestamp("2021-06-30"))].copy()
    revision["ann_date"] = pd.Timestamp("2021-08-01")
    revision["f_ann_date"] = pd.Timestamp("2022-09-01")
    revision["net_profit"] = 40e6  # 上年Q2单季由20改为30。
    revised = pd.concat([base, revision], ignore_index=True)
    dates = pd.bdate_range("2022-08-30", "2022-09-05")
    p = build_panels(revised, dates, ["000001"])
    old = build_panels(base, dates, ["000001"])
    pd.testing.assert_frame_equal(p["np_yoy"].loc[:"2022-09-01"], old["np_yoy"].loc[:"2022-09-01"])
    assert p["np_yoy"].loc["2022-09-02", "000001"] == pytest.approx(2/30)


def test_missing_adjacent_quarter_stays_missing_and_new_nan_does_not_forward_fill():
    df = reports_fixture()
    df.loc[df.period_end.eq(pd.Timestamp("2022-06-30")), "net_profit"] = np.nan
    # 营收已经披露新季，不应强迫利润也切到尚未公布的季度。
    p = build_panels(df, pd.bdate_range("2022-08-01", "2022-08-03"), ["000001"])
    assert p["np_yoy"].iloc[-1, 0] == pytest.approx(.3)
    df = reports_fixture()
    # 本年Q1利润缺失，Q2虽然有累计值仍无法推导单季度利润。
    df.loc[df.period_end.eq(pd.Timestamp("2022-03-31")), "net_profit"] = np.nan
    p = build_panels(df, pd.bdate_range("2022-08-01", "2022-08-03"), ["000001"])
    assert p["np_yoy"].iloc[-1].isna().all()


@pytest.mark.parametrize("prior,current,expected", [(-10e6, -5e6, .5), (-10e6, 5e6, 1.5), (0., 5e6, np.nan), (1e5, 5e6, np.nan)])
def test_loss_improvement_and_small_profit_base(prior, current, expected):
    df = reports_fixture()
    df.loc[df.period_end.eq(pd.Timestamp("2021-03-31")), "net_profit"] = prior
    df.loc[df.period_end.eq(pd.Timestamp("2022-03-31")), "net_profit"] = current
    p = build_panels(df, pd.DatetimeIndex(["2022-05-02"]), ["000001"])
    actual = p["np_yoy"].iloc[0, 0]
    assert np.isnan(actual) if np.isnan(expected) else actual == pytest.approx(expected)


def test_staleness_and_old_quarter_revision_cannot_refresh_latest_period_age():
    df = reports_fixture()
    df = df[df.period_end <= "2022-06-30"].copy()
    revision = df.iloc[[0]].copy()
    revision["ann_date"] = pd.Timestamp("2023-01-20")
    revision["net_profit"] = 11e6
    p = build_panels(pd.concat([df, revision]), pd.DatetimeIndex(["2023-02-01"]), ["000001"])
    assert p["np_yoy"].isna().all().all()


def test_conflicts_and_invalid_periods_are_rejected():
    df = reports_fixture()
    conflict = df.iloc[[0]].assign(net_profit=123.)
    with pytest.raises(ValueError, match="冲突"):
        normalize_reports(pd.concat([df, conflict]))
    df.loc[0, "ann_date"] = pd.Timestamp("2020-12-31")
    with pytest.raises(ValueError, match="报告期末"):
        normalize_reports(df)


def test_new_quarter_with_unavailable_base_invalidates_previous_score():
    df = reports_fixture()
    df.loc[df.period_end.eq(pd.Timestamp("2021-06-30")), "net_profit"] = np.nan
    p = build_panels(df, pd.bdate_range("2022-07-29", "2022-08-03"), ["000001"])
    assert p["np_yoy"].loc["2022-08-01", "000001"] == pytest.approx(.3)
    assert np.isnan(p["np_yoy"].loc["2022-08-02", "000001"])


def test_delayed_old_report_does_not_roll_back_latest_quarter():
    df = reports_fixture()
    df.loc[df.period_end.eq(pd.Timestamp("2021-12-31")), "ann_date"] = pd.Timestamp("2022-05-15")
    p = build_panels(df, pd.bdate_range("2022-05-13", "2022-05-17"), ["000001"])
    assert p["np_yoy"]["000001"].eq(.3).all()


def test_real_file_adapter_operator_and_user_code(tmp_path, monkeypatch):
    from quantlab.data import financial_reports
    from quantlab.factors.user_code import compute_user_factor
    from quantlab.storage import store
    path = tmp_path/"financial_reports.parquet"
    reports_fixture().to_parquet(path)
    monkeypatch.setattr(financial_reports, "REPORTS", path)
    dates = pd.bdate_range("2022-08-01", "2022-08-03")
    close = pd.DataFrame(100., index=dates, columns=["000001"])
    mk = SimpleNamespace(dates=dates, codes=["000001"], fields_for=lambda _: {"close": close})
    fields = store.factor_input_fields(mk)
    values = op_financial_metric(fields, "deducted_np_yoy_accel")
    assert values.iloc[-1, 0] == pytest.approx(.3)
    from pathlib import Path
    for metric in financial_reports.METRICS:
        code = (Path(__file__).resolve().parents[1]/"examples"/"factors"/f"{metric}.py").read_text()
        result = compute_user_factor(code, fields)
        np.testing.assert_allclose(result, fields[metric])
    with pytest.raises(FileNotFoundError, match="未加载财报"):
        op_financial_metric({"close": close})


def test_factor_recompute_preserves_its_own_base_threshold(tmp_path, monkeypatch):
    from quantlab.data import financial_reports
    from quantlab.storage import store
    path = tmp_path/"financial_reports.parquet"
    reports_fixture().to_parquet(path)
    monkeypatch.setattr(financial_reports, "REPORTS", path)
    dates = pd.bdate_range("2022-08-01", "2022-08-03")
    close = pd.DataFrame(100., index=dates, columns=["000001"])
    mk = SimpleNamespace(dates=dates, codes=["000001"], fields_for=lambda _: {"close": close})
    monkeypatch.setattr(store, "market", lambda: mk)
    f = SimpleNamespace(name="growth", operator="financial_metric", pool_id=None,
                        params={"metric": "np_yoy", "min_profit_base": 15e6, "max_age_days": 180},
                        hypothesis="", expression="g", direction="higher", missing_policy="NaN",
                        failure_modes="", preprocess={}, preprocess_spec={"adjust": "hfq"})
    values = store.recompute_values(f)
    assert np.isnan(values.loc["2022-08-01", "000001"])
    assert values.loc["2022-08-02", "000001"] == pytest.approx(.6)
