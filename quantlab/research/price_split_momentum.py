"""按同一股票过去20日价格位置切割日收益；只使用形成日及以前信息。"""
from __future__ import annotations

import numpy as np
import pandas as pd

SIGNALS = ("M20", "mean_return", "high_mean", "low_mean", "middle_mean", "high_minus_low")


def split_momentum(fields, *, window=20, fraction=.25, min_valid=20):
    if window < 4 or not 0 < fraction < .5 or not 3 <= min_valid <= window:
        raise ValueError("window>=4、0<fraction<0.5、3<=min_valid<=window")
    close = fields["close"]
    if not close.index.is_monotonic_increasing or close.index.has_duplicates or close.columns.has_duplicates:
        raise ValueError("日期须唯一递增，股票代码须唯一")
    arrays = {k: fields[k].reindex_like(close).to_numpy(dtype=float) for k in ("high", "low", "volume")}
    c, h, l, v = close.to_numpy(dtype=float), arrays["high"], arrays["low"], arrays["volume"]
    quote_ok = np.isfinite(c) & (c > 0) & np.isfinite(v) & (v > 0)
    if fields.get("suspended") is not None:
        quote_ok &= ~fields["suspended"].reindex_like(close).fillna(True).to_numpy(dtype=bool)
    previous = np.full_like(c, np.nan)
    previous[1:] = c[:-1]
    previous_ok = np.zeros_like(quote_ok)
    previous_ok[1:] = quote_ok[:-1]
    eligible = (quote_ok & previous_ok & np.isfinite(h) & np.isfinite(l) & (l > 0)
                & (h > l) & (c >= l) & (c <= h))
    daily_return = np.full_like(c, np.nan)
    np.divide(c, previous, out=daily_return, where=eligible)
    daily_return -= 1
    panels = {k: np.full_like(c, np.nan) for k in (*SIGNALS, "n_effective", "n_group")}
    position = np.arange(window)[:, None]
    for t in range(window, len(close)):
        begin = t-window+1
        ok = eligible[begin:t+1]
        n = ok.sum(axis=0)
        k = np.maximum(1, np.floor(n*fraction).astype(int))
        order = np.argsort(np.where(ok, c[begin:t+1], np.inf), axis=0, kind="stable")
        r = np.take_along_axis(daily_return[begin:t+1], order, axis=0)
        low = np.where(position < k, r, 0).sum(axis=0)/k
        high = np.where((position >= n-k) & (position < n), r, 0).sum(axis=0)/k
        middle = np.where((position >= k) & (position < n-k), r, 0).sum(axis=0)/np.maximum(n-2*k, 1)
        mean = np.where(position < n, r, 0).sum(axis=0)/np.maximum(n, 1)
        supported = (n >= min_valid) & quote_ok[t] & quote_ok[t-window]
        momentum = np.full(c.shape[1], np.nan)
        np.divide(c[t], c[t-window], out=momentum, where=supported)
        momentum -= 1
        for name, value in {"M20": momentum, "mean_return": mean, "high_mean": high,
                            "low_mean": low, "middle_mean": middle, "high_minus_low": high-low,
                            "n_effective": n, "n_group": k}.items():
            panels[name][t] = np.where(supported, value, np.nan)
    return {k: pd.DataFrame(value, index=close.index, columns=close.columns) for k, value in panels.items()}


def residualize_formed(candidate, momentum, formed, *, min_samples=200):
    """形成日截面用[1,M20]解释候选，残差无需未来标签。"""
    out = pd.DataFrame(np.nan, index=candidate.index, columns=candidate.columns)
    for date in candidate.index:
        mask = formed.loc[date].to_numpy(dtype=bool, copy=True)
        x, d = momentum.loc[date].to_numpy(), candidate.loc[date].to_numpy()
        mask &= np.isfinite(x) & np.isfinite(d)
        if mask.sum() < min_samples or np.std(x[mask]) < 1e-12:
            continue
        xc, dc = x[mask]-x[mask].mean(), d[mask]-d[mask].mean()
        slope = (xc @ dc)/(xc @ xc)
        out.loc[date, mask] = dc-slope*xc
    return out
