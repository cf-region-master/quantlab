"""反转评分之间的相关性与选股重合度；不接受或读取未来收益。"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def high_volume_reversal(fields, *, window=20, fraction=.25):
    """与此前可复制代码的high模式一致：高量5日日收益负均值，完整20日窗口。"""
    if window < 4 or not 0 < fraction < .5:
        raise ValueError("window>=4，0<fraction<0.5")
    close = fields["close"]
    c = close.to_numpy(dtype=float)
    v = fields["volume"].reindex_like(close).to_numpy(dtype=float)
    quoted = np.isfinite(c) & (c > 0) & np.isfinite(v) & (v > 0)
    if fields.get("suspended") is not None:
        quoted &= ~fields["suspended"].reindex_like(close).fillna(True).to_numpy(dtype=bool)
    previous = np.full(c.shape, np.nan)
    previous[1:] = c[:-1]
    prior_ok = np.zeros(c.shape, dtype=bool)
    prior_ok[1:] = quoted[:-1]
    valid = quoted & prior_ok
    returns = np.full(c.shape, np.nan)
    np.divide(c, previous, out=returns, where=valid)
    returns -= 1
    out = np.full(c.shape, np.nan)
    k = max(1, int(window*fraction))
    for t in range(window, len(close)):
        start = t-window+1
        good = valid[start:t+1]
        order = np.argsort(np.where(good, v[start:t+1], np.inf), axis=0, kind="stable")
        selected = np.take_along_axis(returns[start:t+1], order, axis=0)[-k:]
        out[t] = np.where(good.all(axis=0), -selected.mean(axis=0), np.nan)
    return pd.DataFrame(out, index=close.index, columns=close.columns)


def correlation_tables(signals, formed, *, min_samples=200, top_fraction=.1):
    """每天三个评分共用同一股票集合；相关系数与Top10%重合比例。"""
    if len(signals) < 2 or not 0 < top_fraction <= .5:
        raise ValueError("至少两个评分，0<top_fraction<=0.5")
    reference = next(iter(signals.values()))
    if reference.index.has_duplicates or reference.columns.has_duplicates or not reference.index.is_monotonic_increasing:
        raise ValueError("日期须唯一递增、股票列须唯一")
    for panel in (*signals.values(), formed):
        if not panel.index.equals(reference.index) or not panel.columns.equals(reference.columns):
            raise ValueError("评分和成员面板必须完全对齐")
    names, columns = list(signals), sorted(reference.columns)
    arrays = np.array([signals[name].reindex(columns=columns).to_numpy(dtype=float) for name in names])
    members = formed.reindex(columns=columns).fillna(False).to_numpy(dtype=bool)
    rows, coverage = [], []
    for t, date in enumerate(reference.index):
        valid = members[t] & np.isfinite(arrays[:, t, :]).all(axis=0)
        n = int(valid.sum())
        scores = arrays[:, t, :][:, valid]
        usable = n >= min_samples and (np.std(scores, axis=1) >= 1e-12).all()
        coverage.append({"date": date, "n_common": n, "evaluated": bool(usable)})
        if not usable:
            continue
        pearson = np.corrcoef(scores)
        spearman = np.corrcoef(rankdata(scores, axis=1, method="average"))
        k = max(1, int(n*top_fraction))
        selected = np.argsort(-scores, axis=1, kind="stable")[:, :k]
        for i, j in combinations(range(len(names)), 2):
            overlap = len(np.intersect1d(selected[i], selected[j]))
            rows.append({"date": date, "factor_a": names[i], "factor_b": names[j], "n_common": n,
                         "pearson": float(pearson[i, j]), "spearman": float(spearman[i, j]),
                         "top_k": k, "n_top_overlap": overlap, "top_overlap_fraction": overlap/k,
                         "top_jaccard": overlap/(2*k-overlap)})
    return pd.DataFrame(rows), pd.DataFrame(coverage)
