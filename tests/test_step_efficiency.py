"""分段搜索的方向自由、共同样本IC、中心化和时间隔离。"""
import numpy as np
import pandas as pd

from quantlab.factors.diagnostics import _cross_corr
from quantlab.research.step_efficiency import batch_ic, candidate_grid, score_matrix, select_parameters


def fixture():
    rng = np.random.default_rng(8)
    n = 180
    return pd.DataFrame({"M": rng.uniform(-.2, .2, n),
                         "relative_E": np.tile((np.arange(60)+.5)/60-.5, 3),
                         "cell": np.repeat([0, 1, 2], 60)})


def test_search_allows_both_directions_and_zero_weights():
    grid = candidate_grid()
    gate = grid[grid.family == "gate"]
    assert (gate.high > gate.low).any() and (gate.high < gate.low).any()
    assert (gate.high*gate.low < 0).any()
    assert gate.low.eq(0).any() and gate.high.eq(0).any()
    assert ((gate.high < 0) & (gate.low < 0)).any()
    add = grid[grid.family == "additive"]
    assert add.M_weight.lt(0).any() and add.M_weight.gt(0).any()
    assert add.step_weight.lt(0).any() and add.step_weight.gt(0).any()
    assert add.M_weight.eq(0).any()
    assert grid.candidate.is_unique
    assert len(grid) == 222


def test_step_centering_is_formation_only_and_formula_is_exact():
    frame = fixture()
    grid = candidate_grid()
    scores = score_matrix(frame, grid)
    ids = {c: i for i, c in enumerate(grid.candidate)}
    pure = grid[(grid.family == "additive") & grid.M_weight.eq(0) & grid.step_weight.eq(1) & grid.tau.eq(.5)].iloc[0]
    s = scores[ids[pure.candidate]]
    assert np.allclose(pd.Series(s).groupby(frame.cell).mean(), 0)
    row = grid[(grid.family == "gate") & grid.low.eq(1) & grid.high.eq(-1) & grid.tau.eq(.5)].iloc[0]
    expected = -frame.M*np.where(frame.relative_E+.5 > .5, -1., 1.)
    assert np.allclose(scores[ids[row.candidate]], expected)
    changed = frame.assign(y=np.arange(len(frame)))
    assert np.array_equal(score_matrix(changed, grid), scores)


def test_vectorized_ic_matches_independent_scalar_calculation_with_ties():
    frame = fixture()
    grid = candidate_grid()
    s = score_matrix(frame, grid)
    y = np.random.default_rng(7).normal(size=len(frame))
    y[0] = np.nan
    ic, ric = batch_ic(s, y, min_samples=100)
    for i in range(len(grid)):
        assert np.isclose(ic[i], _cross_corr(s[i], y, "pearson"), atol=1e-12)
        assert np.isclose(ric[i], _cross_corr(s[i], y, "spearman"), atol=1e-12)


def test_future_metrics_do_not_change_past_parameters_and_ties_use_baseline():
    grid = candidate_grid()
    dates = pd.bdate_range("2022-01-03", periods=160)
    table = pd.DataFrame(.02, index=dates, columns=grid.candidate)
    original, logs = select_parameters(table, grid, train_days=40, min_train_days=30)
    assert original.dropna().eq("reversal").all().all()
    assert (logs[logs.action == "fit"].last_label_date < logs[logs.action == "fit"].date).all()
    candidate = grid[grid.family == "additive"].candidate.iloc[0]
    table.loc[dates[95]:, candidate] = .5
    changed, _ = select_parameters(table, grid, train_days=40, min_train_days=30)
    pd.testing.assert_frame_equal(original.iloc[:95], changed.iloc[:95])
    assert changed.additive_rolling.iloc[-1] == candidate
