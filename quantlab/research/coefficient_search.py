"""(-1+kE)M的有限参数网格与按月滚动选参；只识别IC所需的比例k=b/a。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..factors.diagnostics import ic_table

DEFAULT_K = (-2., -1., -.5, 0., .25, .5, .75, 1., 1.5, 2., 3., 4., 6., 8.)


def grid_metrics(momentum, efficiency, target, *, min_samples=25, min_coverage=.8, ks=DEFAULT_K):
    if len(set(ks)) != len(ks) or 0. not in ks or 1. not in ks or not np.isfinite(ks).all():
        raise ValueError("系数须有限、唯一，且包含基线0及固定衰减1")
    for frame in (efficiency, target):
        if not frame.index.equals(momentum.index) or not frame.columns.equals(momentum.columns):
            raise ValueError("输入面板必须完全对齐")
    rows = []
    n_formed = (np.isfinite(momentum) & np.isfinite(efficiency)).sum(axis=1)
    for k in ks:
        table = ic_table((-1 + k * efficiency) * momentum, target, min_samples, "pearson")
        table["n_formed"] = n_formed
        table["label_coverage"] = table.n_valid / n_formed.replace(0, np.nan)
        table.loc[table.label_coverage < min_coverage, ["ic", "rank_ic"]] = np.nan
        rows.append(table.assign(k=k).reset_index())
    return pd.concat(rows, ignore_index=True)


def select_walk_forward(rank_ic, *, horizon=5, train_days=252):
    """在形成日i只读取j+h+1<i的训练标签；每月首个可用日选参并持有至下月。"""
    if horizon < 1 or train_days < 20:
        raise ValueError("horizon>=1、train_days>=20")
    if (not isinstance(rank_ic.index, pd.DatetimeIndex) or rank_ic.index.has_duplicates
            or not rank_ic.index.is_monotonic_increasing):
        raise ValueError("须使用唯一、递增的完整形成日历")
    candidates = list(rank_ic.columns)
    if 0. not in candidates:
        raise ValueError("需要k=0基线")
    selected = pd.Series(np.nan, index=rank_ic.index, name="selected_k")
    choices = []
    chosen, month = None, None
    for i, date in enumerate(rank_ic.index):
        new_month = (date.year, date.month)
        if chosen is None or new_month != month:
            # end为开区间。最后训练形成日j=i-h-2，其标签结束于i-1的开盘。
            end = i - horizon - 1
            start = end - train_days
            if start < 0:
                continue
            window = rank_ic.iloc[start:end]
            if len(window) != train_days or not np.isfinite(window.to_numpy()).all():
                continue
            means = window.mean()
            best = means.max()
            ties = [k for k in candidates if np.isclose(means[k], best, rtol=0, atol=1e-12)]
            chosen = min(ties, key=lambda k: (abs(k), k))
            month = new_month
            choices.append({"date": date, "k": chosen,
                            "train_start": rank_ic.index[start], "train_end": rank_ic.index[end-1],
                            "last_training_label_date": rank_ic.index[end-1+horizon+1],
                            "train_days": train_days, "train_rank_ic": float(means[chosen]),
                            "baseline_train_rank_ic": float(means[0.]),
                            "boundary": chosen in (min(candidates), max(candidates))})
        selected.iloc[i] = chosen
    return selected, pd.DataFrame(choices)
