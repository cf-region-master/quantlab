"""滚动系数研究的时间边界、选参稳定性与IC基线验证。"""
import numpy as np
import pandas as pd
import pytest

from quantlab.research.coefficient_search import grid_metrics, select_walk_forward


def history():
    dates = pd.bdate_range("2022-01-03", periods=600)
    return pd.DataFrame({-1.: .01, 0.: .03, 1.: .05, 2.: .02}, index=dates)


def test_training_labels_are_observable_before_decision():
    table = history()
    selected, choices = select_walk_forward(table)
    assert selected.first_valid_index() == table.index[258]
    assert choices.train_days.eq(252).all()
    assert (choices.last_training_label_date < choices.date).all()
    assert selected.dropna().eq(1.).all()
    for period, part in selected.dropna().groupby(selected.dropna().index.to_period("M")):
        assert part.nunique() == 1


def test_future_changes_cannot_change_past_selected_parameters():
    table = history()
    original, choices = select_walk_forward(table)
    table.iloc[450:, table.columns.get_loc(2.)] = 1.
    changed, _ = select_walk_forward(table)
    pd.testing.assert_series_equal(original.iloc[:450], changed.iloc[:450])
    assert changed.iloc[-1] == 2.


def test_ties_prefer_unmodified_baseline_and_missing_history_is_not_filled():
    table = history() * 0 + .02
    selected, _ = select_walk_forward(table)
    assert selected.dropna().eq(0.).all()
    table.iloc[0, 0] = np.nan
    selected, _ = select_walk_forward(table)
    assert selected.first_valid_index() == table.index[259]


def test_grid_matches_known_reversal_and_preserves_scale():
    dates = pd.bdate_range("2024-01-01", periods=4)
    m = pd.DataFrame(np.tile(np.linspace(-.2, .2, 30), (4, 1)), index=dates)
    e = m * 0 + .2
    target = -.1 * m
    grid = grid_metrics(m, e, target, ks=(0., 1., 8.))
    assert grid[grid.k.isin([0., 1.])].rank_ic.eq(1.).all()
    assert grid[grid.k.eq(8.)].rank_ic.eq(-1.).all()
    scaled = grid_metrics(m*100, e, target, ks=(0., 1., 8.))
    assert np.allclose(grid[["ic", "rank_ic"]], scaled[["ic", "rank_ic"]])


def test_reject_grid_without_baseline():
    with pytest.raises(ValueError):
        grid_metrics(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), ks=(1., 2.))
