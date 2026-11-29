"""相对E的两类分段评分：有限、双向参数搜索和成熟标签按月选参。"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

THRESHOLDS = (.2, .35, .5, .65, .8)


def candidate_grid():
    raw = (-2., -1., -.5, 0., .5, 1., 2.)
    directions = set()
    for a in raw:
        for b in raw:
            scale = max(abs(a), abs(b))
            if scale:
                directions.add((a/scale, b/scale))
    directions = sorted(directions)
    rows = [dict(candidate="reversal", family="shared", tau=np.nan,
                 low=1., high=1., M_weight=1., step_weight=0., complexity=0.),
            dict(candidate="momentum", family="shared", tau=np.nan,
                 low=-1., high=-1., M_weight=-1., step_weight=0., complexity=0.)]
    for tau in THRESHOLDS:
        for a, b in directions:
            if a != b:  # 两个恒定门控已由shared基线表示
                rows.append(dict(candidate=f"gate_t{tau:g}_l{a:g}_h{b:g}", family="gate", tau=tau,
                                 low=a, high=b, M_weight=np.nan, step_weight=np.nan,
                                 complexity=abs(a-b)))
            if b != 0:  # 无加分项的两种方向已由shared基线表示
                rows.append(dict(candidate=f"add_t{tau:g}_m{a:g}_s{b:g}", family="additive", tau=tau,
                                 low=np.nan, high=np.nan, M_weight=a, step_weight=b,
                                 complexity=abs(b)))
    return pd.DataFrame(rows)


def score_matrix(frame, candidates):
    """阈值与箱内中心化仅使用形成日成员，未来标签不参与评分。"""
    m = frame.M.to_numpy(dtype=float)
    p = frame.relative_E.to_numpy(dtype=float) + .5
    cell = frame.cell.to_numpy(dtype=int)
    matrices = np.empty((len(candidates), len(frame)), dtype=float)
    steps = {}
    for tau in candidates.tau.dropna().unique():
        high = (p > tau).astype(float)
        total = np.bincount(cell, weights=high, minlength=20)
        count = np.bincount(cell, minlength=20)
        mean = np.divide(total, count, out=np.zeros(20), where=count > 0)
        steps[tau] = (high, high-mean[cell])
    for i, row in enumerate(candidates.itertuples(index=False)):
        if row.candidate == "reversal":
            matrices[i] = -m
        elif row.candidate == "momentum":
            matrices[i] = m
        elif row.family == "gate":
            high, _ = steps[row.tau]
            matrices[i] = -m*(row.low + (row.high-row.low)*high)
        else:
            _, step = steps[row.tau]
            matrices[i] = row.M_weight*(-m/.1) + row.step_weight*step
    return matrices


def batch_ic(scores, y, *, min_samples=200, min_coverage=.8):
    valid = np.isfinite(y) & np.isfinite(scores).all(axis=0)
    if valid.sum() < min_samples or valid.mean() < min_coverage:
        return np.full(scores.shape[0], np.nan), np.full(scores.shape[0], np.nan)
    s, target = scores[:, valid], y[valid]

    def correlate(x, t):
        x = x-x.mean(axis=1, keepdims=True)
        t = t-t.mean()
        nx, nt = np.linalg.norm(x, axis=1), np.linalg.norm(t)
        result = np.full(len(x), np.nan)
        ok = (nx/np.sqrt(len(t)) >= 1e-12) & (nt/np.sqrt(len(t)) >= 1e-12)
        result[ok] = (x[ok] @ t) / (nx[ok]*nt)
        return result

    return correlate(s, target), correlate(rankdata(s, axis=1, method="average"), rankdata(target, method="average"))


def select_parameters(rank_ic, candidates, *, horizon=5, train_days=252, min_train_days=180):
    if not rank_ic.index.is_monotonic_increasing or rank_ic.index.has_duplicates:
        raise ValueError("日历须唯一且递增")
    if not 1 <= min_train_days <= train_days or horizon < 1:
        raise ValueError("无效训练窗口")
    info = candidates.set_index("candidate")
    if set(rank_ic.columns) != set(info.index) or "reversal" not in info.index:
        raise ValueError("参数表与IC列不一致，或缺少基线")
    families = {"gate_rolling": info.index[info.family.isin(["shared", "gate"])].tolist(),
                "additive_rolling": info.index[info.family.isin(["shared", "additive"])].tolist(),
                "joint_rolling": info.index.tolist()}
    selected = pd.DataFrame(index=rank_ic.index, columns=list(families), dtype=object)
    choices, logs = None, []
    month = None
    for i, date in enumerate(rank_ic.index):
        period = (date.year, date.month)
        if choices is None or period != month:
            end = i-horizon-1
            start = end-train_days
            if start < 0:
                continue
            window = rank_ic.iloc[start:end]
            usable = np.isfinite(window.to_numpy()).all(axis=1)
            n = int(usable.sum())
            if n < min_train_days:
                if choices is not None:
                    for name, choice in choices.items():
                        logs.append(dict(date=date, strategy=name, action="carry", candidate=choice, n_train_days=n))
                    month = period
            else:
                means = window.loc[usable].mean()
                choices = {}
                for name, ids in families.items():
                    best = means.loc[ids].max()
                    tied = [c for c in ids if np.isclose(means[c], best, atol=1e-12, rtol=0)]
                    choice = min(tied, key=lambda c: (c != "reversal", info.loc[c, "complexity"], c))
                    choices[name] = choice
                    logs.append(dict(date=date, strategy=name, action="fit", candidate=choice,
                                     n_train_days=n, train_start=rank_ic.index[start],
                                     train_end=rank_ic.index[end-1],
                                     last_label_date=rank_ic.index[end-1+horizon+1],
                                     train_rank_ic=float(means[choice]), baseline_train_rank_ic=float(means.reversal)))
                month = period
        if choices is not None:
            for name, choice in choices.items():
                selected.at[date, name] = choice
    return selected, pd.DataFrame(logs)
