"""验证幅度控制能消除机械价差，并能识别已知的交互系数。"""
import numpy as np
import pandas as pd
import pytest

from quantlab.research.controlled_efficiency import ControlConfig, controlled_day, fit_interactions


def equal_magnitude_market():
    rng = np.random.default_rng(5)
    magnitude = np.repeat(np.linspace(.01, .1, 10), 120)
    m = pd.Series(magnitude * np.tile([-1, 1], 600), index=[f"S{i:04d}" for i in range(1200)])
    e = pd.Series(magnitude * 7 + rng.uniform(0, .04, len(m)), index=m.index)
    return m, e, -.04 * m


def test_matching_removes_spread_difference_caused_only_by_magnitude():
    m, e, y = equal_magnitude_market()
    out = controlled_day(m, e, y, ControlConfig())
    rows = pd.DataFrame(out["daily"])
    raw = rows[rows.method == "raw_same_support"].set_index("state")
    matched = rows[rows.method == "magnitude_controlled"].set_index("state")
    assert raw.loc["high", "reversal_spread"] > raw.loc["low", "reversal_spread"]
    assert matched.reversal_spread.max() - matched.reversal_spread.min() == pytest.approx(0, abs=1e-12)
    assert matched.past_return_gap.max() - matched.past_return_gap.min() == pytest.approx(0, abs=1e-12)
    assert out["coverage"]["n_valid_bins"] == 10


def test_future_missing_label_does_not_reassign_cells():
    m, e, y = equal_magnitude_market()
    before = controlled_day(m, e, y, ControlConfig())
    y.iloc[0] = np.nan
    after = controlled_day(m, e, y, ControlConfig())
    cols = ["bin", "side", "state", "n_formed", "mean_M", "mean_abs_M", "mean_E"]
    pd.testing.assert_frame_equal(before["cells"][cols], after["cells"][cols])
    assert before["cells"].n_valid.sum() - after["cells"].n_valid.sum() == 1


@pytest.mark.parametrize("delta", [-.08, 0., .08])
def test_interaction_recovers_known_sign_and_units(delta):
    rng = np.random.default_rng(11)
    m = rng.uniform(-.3, .3, 1200)
    e = rng.uniform(.03, .8, 1200)
    frame = pd.DataFrame({"m": m, "e": e, "y": .003 - .04*m + .001*e + delta*m*e,
                          "cell": (np.floor(np.abs(m) / .03).astype(int)*2 + (m > 0)).astype(str)})
    for row in fit_interactions(frame, ControlConfig()):
        assert row["status"] == "ok"
        assert row["interaction"] == pytest.approx(delta * .1 * .1, abs=1e-12)


def test_fixed_effects_and_nonlinear_magnitude_baseline_not_false_interaction():
    rng = np.random.default_rng(33)
    m = rng.uniform(-.3, .3, 1600)
    e = .1 + np.abs(m)*1.5 + rng.uniform(0, .15, len(m))
    cell = np.floor(np.abs(m)/.03).astype(int)*2 + (m > 0)
    y = -.04*m + .3*m*np.abs(m) + .1*np.abs(m) + cell*.0003 + .002*e
    frame = pd.DataFrame({"m": m, "e": e, "y": y, "cell": cell.astype(str)})
    controlled = [r for r in fit_interactions(frame, ControlConfig()) if r["model"] == "magnitude_controlled"][0]
    assert controlled["status"] == "ok"
    assert controlled["interaction"] == pytest.approx(0., abs=1e-12)


def test_no_opposite_direction_support_does_not_fabricate_reversal():
    m, e, y = equal_magnitude_market()
    out = controlled_day(m.abs(), e, y, ControlConfig())
    assert out["daily"] == []
    assert out["coverage"]["n_supported_bins"] == 0
    assert all(r["status"] == "insufficient" for r in out["regressions"])


def test_support_and_results_ignore_column_order():
    m, e, y = equal_magnitude_market()
    first = controlled_day(m, e, y, ControlConfig())
    second = controlled_day(m.iloc[::-1], e.iloc[::-1], y.iloc[::-1], ControlConfig())
    pd.testing.assert_frame_equal(pd.DataFrame(first["daily"]), pd.DataFrame(second["daily"]))
