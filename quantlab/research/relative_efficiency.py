"""同幅度、同方向中的相对E；同样本条件IC与成熟标签滚动嵌套回归。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..factors.diagnostics import _cross_corr
from .conditional_returns import equal_count_groups

MODEL_COLUMNS = {"M_model": list(range(22)), "M_plus_relative_E": list(range(23)),
                 "M_plus_E_interaction": list(range(24))}


def form_relative_frame(momentum, efficiency, *, bins=10, min_cell=30, min_bins=5):
    """仅使用形成日特征。相对E=(平均秩-0.5)/n-0.5，箱内均值为零。"""
    if bins != 10:
        raise ValueError("本实验固定10个幅度箱，与原控制实验保持一致")
    frame = pd.DataFrame({"M": momentum, "E": efficiency})
    frame = frame[np.isfinite(frame.M) & np.isfinite(frame.E) & frame.M.ne(0)].copy()
    frame["bin"] = equal_count_groups(frame.M.abs(), bins)
    frame = frame.dropna(subset=["bin"])
    frame["bin"] = frame.bin.astype(int)
    frame["sign"] = np.where(frame.M > 0, 1, -1)
    counts = frame.groupby(["bin", "sign"]).size().unstack("sign").reindex(columns=[-1, 1]).fillna(0)
    usable = counts.index[counts.min(axis=1) >= min_cell]
    # 与旧实验一致，还要求每个方向的E至少有三个不同值。
    unique = frame.groupby(["bin", "sign"]).E.nunique().unstack("sign").reindex(columns=[-1, 1]).fillna(0)
    usable = usable.intersection(unique.index[unique.min(axis=1) >= 3])
    if len(usable) < min_bins:
        return frame.iloc[:0].assign(relative_E=np.nan, E_group=np.nan, cell=np.nan)
    frame = frame[frame.bin.isin(usable)].copy()
    frame["cell"] = (frame.bin - 1) * 2 + (frame.sign > 0).astype(int)
    frame["relative_E"] = np.nan
    frame["E_group"] = 0
    for cell, part in frame.groupby("cell"):
        frame.loc[part.index, "relative_E"] = (part.E.rank(method="average") - .5) / len(part) - .5
        frame.loc[part.index, "E_group"] = equal_count_groups(part.E, 3)
    return frame.sort_index()


def design(frame):
    """前22列为M-only：M,|M|,M|M|及19个箱方向指示；末两列为z与M*z。"""
    m = frame.M.to_numpy(dtype=float) / .1
    z = frame.relative_E.to_numpy(dtype=float)
    cell = frame.cell.to_numpy(dtype=int)
    dummy = (cell[:, None] == np.arange(1, 20)).astype(float)
    return np.column_stack([m, np.abs(m), m*np.abs(m), dummy, z, m*z])


def training_moments(x, y, *, min_samples=200, min_coverage=.8):
    valid = np.isfinite(y)
    if valid.sum() < min_samples or valid.mean() < min_coverage:
        return None
    xv, yv = x[valid], y[valid]
    xv, yv = xv - xv.mean(axis=0), yv - yv.mean()
    # 每个形成日等权；日内去均值吸收训练期日期截距。
    return xv.T @ xv / len(yv), xv.T @ yv / len(yv)


def fit_monthly(moments, dates, *, horizon=5, train_days=252, min_train_days=180, ridge=.001):
    if train_days < 20 or not 1 <= min_train_days <= train_days or ridge <= 0 or horizon < 1:
        raise ValueError("训练长度、最少有效日、ridge或horizon无效")
    if len(moments) != len(dates) or not dates.is_monotonic_increasing or dates.has_duplicates:
        raise ValueError("训练矩须与唯一递增的完整日历对齐")
    paths, logs = {}, []
    fits, month = None, None
    for i, date in enumerate(dates):
        period = (date.year, date.month)
        if fits is None or period != month:
            end = i - horizon - 1
            start = end - train_days
            if start < 0:
                continue
            history = [v for v in moments[start:end] if v is not None]
            if len(history) < min_train_days:
                if fits is not None:
                    logs.append({"date": date, "action": "carry", "n_train_days": len(history)})
                    month = period
            else:
                gram = np.mean([v[0] for v in history], axis=0)
                cross = np.mean([v[1] for v in history], axis=0)
                fits = {}
                for name, columns in MODEL_COLUMNS.items():
                    g = gram[np.ix_(columns, columns)]
                    fits[name] = np.linalg.solve(g + ridge*np.eye(len(columns)), cross[columns])
                    if not np.isfinite(fits[name]).all():
                        raise ValueError("回归产生无效系数")
                logs.append({"date": date, "action": "fit", "n_train_days": len(history),
                             "window_start": dates[start], "window_end": dates[end-1],
                             "last_label_date": dates[end-1+horizon+1],
                             "relative_E_coef": fits["M_plus_relative_E"][-1],
                             "interaction_model_E_coef": fits["M_plus_E_interaction"][-2],
                             "interaction_coef": fits["M_plus_E_interaction"][-1]})
                month = period
        if fits is not None:
            paths[i] = {name: value.copy() for name, value in fits.items()}
    return paths, pd.DataFrame(logs)


def evaluate_same_sample(frame, y, scores, *, min_samples=200, min_cell=10, min_coverage=.8):
    """所有方法共用同一标签掩码、同一可用箱。未来y只在此处用于评价。"""
    score_matrix = np.column_stack(list(scores.values()))
    valid = np.isfinite(y) & np.isfinite(score_matrix).all(axis=1)
    if valid.sum() < min_samples or valid.mean() < min_coverage:
        return [], []
    yv, sv = y[valid], score_matrix[valid]
    if np.std(yv) < 1e-12 or (np.std(sv, axis=0) < 1e-12).any():
        return [], []
    cell = frame.cell.to_numpy()[valid]
    conditional = []
    for c in np.unique(cell):
        mask = cell == c
        if mask.sum() < min_cell or np.std(yv[mask]) < 1e-12 or (np.std(sv[mask], axis=0) < 1e-12).any():
            continue
        for j, method in enumerate(scores):
            conditional.append({"cell": int(c), "method": method, "n_valid": int(mask.sum()),
                                "ic": _cross_corr(sv[mask, j], yv[mask], "pearson"),
                                "rank_ic": _cross_corr(sv[mask, j], yv[mask], "spearman")})
    ctable = pd.DataFrame(conditional)
    rows = []
    for j, method in enumerate(scores):
        rows.append({"method": method, "n_formed": len(frame), "n_valid": int(valid.sum()),
                     "label_coverage": float(valid.mean()),
                     "ic": _cross_corr(sv[:, j], yv, "pearson"),
                     "rank_ic": _cross_corr(sv[:, j], yv, "spearman"),
                     "conditional_ic": ctable[ctable.method == method].ic.mean() if len(ctable) else np.nan,
                     "conditional_rank_ic": ctable[ctable.method == method].rank_ic.mean() if len(ctable) else np.nan,
                     "n_common_cells": len(ctable) // len(scores)})
    return rows, conditional
