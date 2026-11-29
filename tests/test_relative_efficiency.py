"""相对E增量实验：条件样本、箱内排序、嵌套模型和时间边界。"""
import numpy as np
import pandas as pd

from quantlab.research.relative_efficiency import (
    MODEL_COLUMNS, design, evaluate_same_sample, fit_monthly, form_relative_frame, training_moments,
)


def frame_fixture():
    rng = np.random.default_rng(4)
    magnitude = rng.uniform(.01, .3, 600)
    m = pd.Series(np.r_[-magnitude, magnitude], index=[f"S{i:04d}" for i in range(1200)])
    e = pd.Series(rng.uniform(.02, .8, 1200), index=m.index)
    return form_relative_frame(m, e)


def test_relative_e_is_centered_per_cell_and_invariant_to_input_order():
    frame = frame_fixture()
    assert len(frame) == 1200
    assert frame.relative_E.between(-.5, .5).all()
    assert np.allclose(frame.groupby("cell").relative_E.mean(), 0, atol=1e-14)
    assert frame.groupby("cell").E_group.nunique().eq(3).all()
    reversed_frame = form_relative_frame(frame.M.iloc[::-1], frame.E.iloc[::-1])
    pd.testing.assert_frame_equal(frame, reversed_frame)


def test_m_only_design_does_not_contain_relative_e():
    frame = frame_fixture()
    other = frame.copy()
    other.relative_E *= -1
    assert np.array_equal(design(frame)[:, :22], design(other)[:, :22])
    assert not np.array_equal(design(frame)[:, 22:], design(other)[:, 22:])


def test_training_moments_absorb_day_intercept_and_reject_missing_labels():
    frame = frame_fixture()
    x = design(frame)
    y = .01*frame.relative_E.to_numpy()
    g, c = training_moments(x, y)
    g2, c2 = training_moments(x, y+1.)
    assert np.allclose(g, g2)
    assert np.allclose(c, c2)
    assert training_moments(x, np.full(len(frame), np.nan)) is None


def test_rolling_augmentation_detects_injected_increment_without_future_labels():
    frame = frame_fixture()
    x = design(frame)
    y = .003*x[:, 0] + .005*x[:, 22] + .01*x[:, 23]
    dates = pd.bdate_range("2022-01-03", periods=100)
    moments = [training_moments(x, y)] * len(dates)
    paths, logs = fit_monthly(moments, dates, train_days=40, min_train_days=30)
    assert (logs.last_label_date < logs.date).all()
    assert dates[min(paths)] == dates[46]
    fit = paths[max(paths)]
    a = x[:, MODEL_COLUMNS["M_model"]] @ fit["M_model"]
    b = x @ fit["M_plus_E_interaction"]
    assert np.mean((b-y)**2) < np.mean((a-y)**2) * .02


def test_future_training_moments_cannot_rewrite_past_forecasts():
    frame = frame_fixture()
    x = design(frame)
    dates = pd.bdate_range("2022-01-03", periods=120)
    moments = [training_moments(x, .01*x[:, 22])] * len(dates)
    before, _ = fit_monthly(moments, dates, train_days=40, min_train_days=30)
    changed = moments[:]
    changed[80:] = [training_moments(x, -.02*x[:, 22])] * 40
    after, _ = fit_monthly(changed, dates, train_days=40, min_train_days=30)
    for i in before:
        if i < 80:
            for model in before[i]:
                assert np.array_equal(before[i][model], after[i][model])


def test_all_methods_share_the_same_labels_and_conditional_cells():
    frame = frame_fixture()
    y = (.01*frame.relative_E*frame.sign).to_numpy(copy=True)
    scores = {"baseline": -frame.M.to_numpy(), "relative": (frame.sign*frame.relative_E).to_numpy()}
    first, _ = evaluate_same_sample(frame, y, scores)
    y[0] = np.nan
    second, conditional = evaluate_same_sample(frame, y, scores)
    assert {r["n_valid"] for r in first} == {1200}
    assert {r["n_valid"] for r in second} == {1199}
    assert len({r["n_common_cells"] for r in second}) == 1
    table = pd.DataFrame(conditional)
    assert table.groupby("method").cell.apply(tuple).nunique() == 1
    # 跨箱百分位存在近浮点同值，缩放后可能合并少量并列秩。
    assert np.isclose(second[1]["rank_ic"], 1., atol=1e-5, rtol=0)


def test_missing_training_window_carries_last_past_coefficients():
    frame = frame_fixture()
    x = design(frame)
    dates = pd.bdate_range("2022-01-03", periods=150)
    moments = [training_moments(x, .01*x[:, 22])] * len(dates)
    moments[60:] = [None] * 90
    paths, logs = fit_monthly(moments, dates, train_days=40, min_train_days=30)
    assert logs.action.eq("carry").any()
    assert np.array_equal(paths[max(paths)]["M_plus_relative_E"], paths[min(paths)]["M_plus_relative_E"])
