"""20日高价态反转；原始评分为高价日平均日收益取负。"""


def factor(fields, window=20, fraction=0.25, min_valid=20):
    """按自身窗口内收盘价选最高25%日，返回这些日收益的负均值。

    默认需20个有效收益日（21日收盘历史），最高5天；不减低价段、不取绝对值。
    缺价、停牌及一字价格日剔除；默认任一收益日无效则窗口记NaN。
    """
    import numpy as np
    import pandas as pd

    if window < 4 or not 0 < fraction < 0.5 or not 3 <= min_valid <= window:
        raise ValueError("window>=4、0<fraction<0.5、3<=min_valid<=window")
    close = fields["close"]
    if not close.index.is_monotonic_increasing or close.index.has_duplicates or close.columns.has_duplicates:
        raise ValueError("日期须唯一递增，股票代码须唯一")
    c = close.to_numpy(dtype=float)
    h = fields["high"].reindex_like(close).to_numpy(dtype=float)
    l = fields["low"].reindex_like(close).to_numpy(dtype=float)
    v = fields["volume"].reindex_like(close).to_numpy(dtype=float)
    quote_ok = np.isfinite(c) & (c > 0) & np.isfinite(v) & (v > 0)
    suspended = fields.get("suspended")
    if suspended is not None:
        quote_ok &= ~suspended.reindex_like(close).fillna(True).to_numpy(dtype=bool)
    previous = np.full(c.shape, np.nan)
    previous[1:] = c[:-1]
    previous_ok = np.zeros(c.shape, dtype=bool)
    previous_ok[1:] = quote_ok[:-1]
    eligible = (quote_ok & previous_ok & np.isfinite(h) & np.isfinite(l)
                & (l > 0) & (h > l) & (c >= l) & (c <= h))
    daily_return = np.full(c.shape, np.nan)
    np.divide(c, previous, out=daily_return, where=eligible)
    daily_return -= 1
    result = np.full(c.shape, np.nan)
    position = np.arange(window)[:, None]
    for t in range(window, len(close)):
        start = t-window+1
        valid = eligible[start:t+1]
        n = valid.sum(axis=0)
        k = np.maximum(1, np.floor(n*fraction).astype(int))
        order = np.argsort(np.where(valid, c[start:t+1], np.inf), axis=0, kind="stable")
        r = np.take_along_axis(daily_return[start:t+1], order, axis=0)
        high_mean = np.where((position >= n-k) & (position < n), r, 0.).sum(axis=0)/k
        supported = (n >= min_valid) & quote_ok[t] & quote_ok[t-window]
        result[t] = np.where(supported, -high_mean, np.nan)
    return pd.DataFrame(result, index=close.index, columns=close.columns)
