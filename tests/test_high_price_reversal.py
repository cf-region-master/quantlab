"""正式高价态反转与研究-H一致，含缺失、前视及因子库调用路径核验。"""
import inspect
from types import SimpleNamespace

import numpy as np
import pandas as pd

from quantlab.factors.high_price_reversal import factor
from quantlab.factors.user_code import compute_user_factor
from quantlab.research.price_split_momentum import split_momentum


def fields_fixture(n=45, stocks=8):
    rng = np.random.default_rng(52)
    dates = pd.bdate_range("2024-01-01", periods=n)
    c = pd.DataFrame(100*np.exp(rng.normal(0, .02, (n, stocks)).cumsum(axis=0)),
                     index=dates, columns=[f"S{i}" for i in range(stocks)])
    return {"close": c, "high": c*1.01, "low": c*.99, "volume": c*0+1e6,
            "suspended": pd.DataFrame(False, index=dates, columns=c.columns)}


def test_matches_research_and_user_sandbox():
    fields = fields_fixture()
    expected = -split_momentum(fields)["high_mean"]
    actual = factor(fields)
    pd.testing.assert_frame_equal(actual, expected)
    sandbox = compute_user_factor(inspect.getsource(factor), fields)
    expected.columns.name = "code"
    pd.testing.assert_frame_equal(sandbox, expected)
    assert actual.iloc[:20].isna().all().all()


def test_invalid_day_invalidates_complete_window_then_recovers():
    fields = fields_fixture()
    fields["high"].iloc[10, 0] = fields["low"].iloc[10, 0]
    fields["volume"].iloc[10, 1] = 0
    fields["close"].iloc[10, 2] = np.nan
    fields["suspended"].iloc[10, 3] = True
    fields["close"].iloc[10, 4] = 0
    values = factor(fields)
    assert values.iloc[20:30, :5].isna().all().all()
    assert values.iloc[32, :5].notna().all()
    pd.testing.assert_frame_equal(values, -split_momentum(fields)["high_mean"])


def test_future_and_column_order_invariance():
    fields = fields_fixture()
    before = factor(fields)
    reverse = factor({key: value.iloc[:, ::-1] for key, value in fields.items()})
    pd.testing.assert_frame_equal(before, reverse.reindex(columns=before.columns))
    for key in ("close", "high", "low"):
        fields[key].iloc[-1] *= 1.5
    pd.testing.assert_frame_equal(before.iloc[:-1], factor(fields).iloc[:-1])


def test_store_recompute_keeps_suspension_and_applies_pool_after_history(monkeypatch):
    from quantlab.storage import store
    fields = fields_fixture()
    fields["suspended"].iloc[10, 0] = True
    mask = pd.DataFrame(True, index=fields["close"].index, columns=fields["close"].columns)
    mask.iloc[:20, 1] = False
    mask.iloc[-1, 2] = False
    mk = SimpleNamespace(suspended=fields["suspended"])
    without_suspension = {k: v for k, v in fields.items() if k != "suspended"}
    monkeypatch.setattr(store, "market", lambda: mk)
    monkeypatch.setattr(store, "factor_input_fields", lambda *args, **kwargs: without_suspension)
    monkeypatch.setattr(store, "pool_mask_for", lambda *args: (mask, "test"))
    f = SimpleNamespace(name="high reversal", operator="high_price_reversal", params={"window": 20},
                        pool_id=123, preprocess_spec={"adjust": "hfq"}, preprocess=[],
                        expression="-H", hypothesis="", direction="higher", missing_policy="NaN", failure_modes="")
    values = store.recompute_values(f)
    pd.testing.assert_frame_equal(values, factor(fields).where(mask))
    assert pd.notna(values.iloc[20, 1])
    assert np.isnan(values.iloc[20, 0])
    assert np.isnan(values.iloc[-1, 2])
