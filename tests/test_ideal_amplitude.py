"""研报理想振幅：时间内按价格切割、有效日门槛和正向编码。"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantlab.factors.user_code import compute_user_factor

CODE = (Path(__file__).resolve().parents[1]/"examples/factors/ideal_amplitude.py").read_text()


def fixture(n=20):
    idx = pd.bdate_range("2024-01-01", periods=n)
    close = pd.DataFrame({"A": np.arange(1, n+1), "B": np.arange(n, 0, -1),
                          "C": np.arange(1, n+1), "D": np.arange(1, n+1)}, index=idx, dtype=float)
    amplitude = np.arange(1, n+1)[:, None]*.01
    return {"close": close, "low": close.copy(), "high": close*(1+amplitude),
            "volume": pd.DataFrame(1e6, index=idx, columns=close.columns)}


def test_paper_formula_and_positive_direction():
    out = compute_user_factor(CODE, fixture())
    assert out.iloc[:19].isna().all().all()
    assert out.iloc[-1]["A"] == pytest.approx(-.15)
    assert out.iloc[-1]["B"] == pytest.approx(.15)


def test_minimum_valid_days_and_explicit_rounding():
    fields = fixture()
    fields["volume"].iloc[9:, 2] = 0.  # 9个有效日，不可用。
    fields["high"].iloc[10:, 3] = fields["low"].iloc[10:, 3]  # 10个有效日，每端2个。
    out = compute_user_factor(CODE, fields)
    assert np.isnan(out.iloc[-1]["C"])
    assert out.iloc[-1]["D"] == pytest.approx(-.08)


def test_future_prices_do_not_change_past_values_and_invalid_quotes_are_excluded():
    fields = fixture(24)
    fields["low"].iloc[5, 2] = 0
    fields["high"].iloc[6, 3] = np.inf
    before = compute_user_factor(CODE, fields)
    for key in ("close", "high", "low"):
        fields[key].iloc[-1] *= 2
    after = compute_user_factor(CODE, fields)
    pd.testing.assert_frame_equal(before.iloc[:-1], after.iloc[:-1])
    assert np.isfinite(before.iloc[-2]).all()
