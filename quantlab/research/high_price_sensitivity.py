"""完整20日有效窗口下同时计算多个高价切割比例；不进行择优或符号搜索。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def fraction_scores(fields, fractions=(.1, .2, .25, .3, .4, .5, .75, 1.), *, window=20):
    if window < 4 or len(set(fractions)) != len(fractions) or not all(0 < f <= 1 for f in fractions):
        raise ValueError("window>=4，分割比例唯一且在(0,1]内")
    close = fields["close"]
    c = close.to_numpy(dtype=float)
    h = fields["high"].reindex_like(close).to_numpy(dtype=float)
    l = fields["low"].reindex_like(close).to_numpy(dtype=float)
    v = fields["volume"].reindex_like(close).to_numpy(dtype=float)
    quote = np.isfinite(c) & (c > 0) & np.isfinite(v) & (v > 0)
    if fields.get("suspended") is not None:
        quote &= ~fields["suspended"].reindex_like(close).fillna(True).to_numpy(dtype=bool)
    previous = np.full(c.shape, np.nan)
    previous[1:] = c[:-1]
    prior_ok = np.zeros(c.shape, dtype=bool)
    prior_ok[1:] = quote[:-1]
    valid = quote & prior_ok & np.isfinite(h) & np.isfinite(l) & (l > 0) & (h > l) & (c >= l) & (c <= h)
    r = np.full(c.shape, np.nan)
    np.divide(c, previous, out=r, where=valid)
    r -= 1
    result = {f: np.full(c.shape, np.nan) for f in fractions}
    for t in range(window, len(close)):
        begin = t-window+1
        ok = valid[begin:t+1]
        order = np.argsort(np.where(ok, c[begin:t+1], np.inf), axis=0, kind="stable")
        sorted_return = np.take_along_axis(r[begin:t+1], order, axis=0)
        supported = ok.all(axis=0)
        for fraction in fractions:
            k = max(1, int(window*fraction))
            result[fraction][t] = np.where(supported, -sorted_return[-k:].mean(axis=0), np.nan)
    return {key: pd.DataFrame(value, index=close.index, columns=close.columns) for key, value in result.items()}


def zscore_on_formation(values, formed, *, min_samples=200):
    scoped = values.where(formed)
    mean = scoped.mean(axis=1)
    std = scoped.std(axis=1, ddof=0)
    usable = (scoped.count(axis=1) >= min_samples) & (std > 1e-12)
    return scoped.sub(mean, axis=0).div(std.where(usable), axis=0)
