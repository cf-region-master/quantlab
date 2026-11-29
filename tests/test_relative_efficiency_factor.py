"""正式因子与研究值一致、严格缺失规则及重算股票池上下文。"""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from quantlab.factors.relative_efficiency import factor
from quantlab.research.conditional_returns import path_features
from quantlab.research.relative_efficiency import form_relative_frame


def fields_fixture():
    rng = np.random.default_rng(31)
    dates = pd.bdate_range("2024-01-01", periods=29)
    codes = [f"S{i:04d}" for i in range(1600)]
    returns = rng.normal(0, .025, (29, len(codes)))
    close = pd.DataFrame(100*np.exp(returns.cumsum(axis=0)), index=dates, columns=codes)
    volume = pd.DataFrame(1e6, index=dates, columns=codes)
    suspended = pd.DataFrame(False, index=dates, columns=codes)
    mask = pd.DataFrame(True, index=dates, columns=codes)
    mask.iloc[:20, :100] = False  # 入池之前的历史仍用于预热。
    mask.iloc[-1, :250] = False
    return {"close": close, "volume": volume, "suspended": suspended, "pool_mask": mask}


def test_matches_research_and_keeps_history_before_joining_pool():
    fields = fields_fixture()
    out = factor(fields)
    features = path_features(fields["close"], fields["volume"], fields["suspended"])
    assert out.iloc[:20].isna().all().all()
    assert out.iloc[20, :100].notna().any()
    for date in out.index[20:]:
        members = fields["pool_mask"].loc[date]
        expected = form_relative_frame(features["momentum"].loc[date, members],
                                       features["efficiency"].loc[date, members])
        actual = out.loc[date].dropna().sort_index()
        assert len(actual) > 0
        np.testing.assert_allclose(actual, expected.relative_E, atol=1e-14)
        assert actual.index.equals(expected.index)
    assert out.iloc[-1, :250].isna().all()


def test_missing_frozen_and_flat_history_do_not_get_scores():
    fields = fields_fixture()
    fields["close"].iloc[10, 0] = np.nan
    fields["volume"].iloc[10, 1] = 0
    fields["suspended"].iloc[10, 2] = True
    fields["close"].iloc[:, 3] = 100
    fields["close"].iloc[10, 4] = 0
    fields["close"].iloc[10, 5] = np.inf
    out = factor(fields)
    assert out.iloc[20:, :6].isna().all().all()
    small = {key: value.iloc[:, :50] for key, value in fields.items()}
    assert factor(small).isna().all().all()


def test_order_and_future_changes_do_not_affect_past_scores():
    fields = fields_fixture()
    before = factor(fields)
    reverse = factor({key: value.iloc[:, ::-1] for key, value in fields.items()})
    pd.testing.assert_frame_equal(before, reverse.reindex(columns=before.columns))
    fields["close"].iloc[-2:] *= 1.2
    fields["pool_mask"].iloc[-2:] = False
    pd.testing.assert_frame_equal(before.iloc[:-2], factor(fields).iloc[:-2])


def test_store_recompute_uses_current_factor_pool(monkeypatch):
    from quantlab.storage import store
    fields = fields_fixture()
    mk = SimpleNamespace(suspended=fields["suspended"], fields_for=lambda _: fields)
    requested = []

    def pool(pool_id, market):
        requested.append(pool_id)
        assert market is mk
        return fields["pool_mask"], "test"

    monkeypatch.setattr(store, "market", lambda: mk)
    monkeypatch.setattr(store, "pool_mask_for", pool)
    f = SimpleNamespace(name="relative E", operator="relative_efficiency", pool_id=123,
                        params={"window": 20}, hypothesis="", expression="q", direction="higher",
                        missing_policy="NaN", failure_modes="", preprocess=[], preprocess_spec={"adjust": "hfq"})
    pd.testing.assert_frame_equal(store.recompute_values(f), factor(fields))
    assert requested == [123]


def test_source_can_run_in_quantlab_user_code_sandbox():
    import inspect
    from quantlab.factors.user_code import compute_user_factor
    fields = fields_fixture()
    actual = compute_user_factor(inspect.getsource(factor), fields)
    expected = factor(fields)
    expected.columns.name = "code"
    pd.testing.assert_frame_equal(actual, expected)


def test_refresh_changes_pool_before_recomputing(monkeypatch):
    from quantlab.storage import store
    from quantlab.storage.db import Factor
    dates = pd.bdate_range("2024-01-01", periods=2)
    f = Factor(id=7, name="relative E", pool_id=1, preprocess={}, notes="",
               value_start=dates[0], value_end=dates[-1])
    session = SimpleNamespace(get=lambda model, fid: f, flush=lambda: None,
                              commit=lambda: None, close=lambda: None)
    observed = []

    def compute(current):
        observed.append(current.pool_id)
        return pd.DataFrame({"A": [0.1, 0.2]}, index=dates)

    monkeypatch.setattr(store, "get_session", lambda: session)
    monkeypatch.setattr(store, "norm_pool_id", lambda pool_id: pool_id)
    monkeypatch.setattr(store, "recompute_values", compute)
    monkeypatch.setattr(store, "market", lambda: None)
    monkeypatch.setattr(store, "pool_mask_for", lambda *args: (None, "test"))
    monkeypatch.setattr(store, "_save_values", lambda *args: "unused")
    monkeypatch.setattr(store, "_compute_and_store_metrics", lambda *args: None)
    result = store.refresh_factor(7, pool_id=2, confirm_pool_change=True)
    assert observed == [2]
    assert result["pool_id"] == 2
