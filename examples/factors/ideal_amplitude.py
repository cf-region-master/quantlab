def factor(fields):
    """开源证券《振幅因子的隐藏结构》：理想振幅的正向评分(-V)。

    V=高价态振幅均值-低价态振幅均值，日振幅=high/low-1。
    有效日不足10记缺失；high==low的全部一字价格日均保守排除。
    组人数floor(有效日数*25%)；同收盘价按窗口内日期稳定排序。
    """
    import numpy as np
    import pandas as pd

    window, fraction, min_valid = 20, 0.25, 10
    close = fields["close"]
    high = fields["high"].reindex_like(close).to_numpy(dtype=float)
    low = fields["low"].reindex_like(close).to_numpy(dtype=float)
    volume = fields["volume"].reindex_like(close).to_numpy(dtype=float)
    price = close.to_numpy(dtype=float)
    valid = (np.isfinite(high) & np.isfinite(low) & np.isfinite(price)
             & np.isfinite(volume) & (volume > 0) & (low > 0) & (high > low)
             & (price >= low) & (price <= high))
    suspended = fields.get("suspended")
    if suspended is not None:
        valid &= ~suspended.reindex_like(close).fillna(True).to_numpy(dtype=bool)
    amplitude = np.full(price.shape, np.nan, dtype=float)
    np.divide(high, low, out=amplitude, where=valid)
    amplitude -= 1
    result = np.full(price.shape, np.nan, dtype=float)
    position = np.arange(window)[:, None]
    for t in range(window-1, len(close)):
        begin = t-window+1
        eligible = valid[begin:t+1]
        n = eligible.sum(axis=0)
        k = np.maximum(1, np.floor(n*fraction).astype(int))
        # 每列是一只股票：按其自身窗口内的收盘价排序，非有效日放末尾。
        order = np.argsort(np.where(eligible, price[begin:t+1], np.inf), axis=0, kind="stable")
        sorted_amp = np.take_along_axis(amplitude[begin:t+1], order, axis=0)
        low_mean = np.where(position < k, sorted_amp, 0.).sum(axis=0)/k
        high_mean = np.where((position >= n-k) & (position < n), sorted_amp, 0.).sum(axis=0)/k
        # QuantLab约定分数越高越优：返回-V。保留论文原始符号可改为high_mean-low_mean。
        result[t] = np.where(n >= min_valid, low_mean-high_mean, np.nan)
    return pd.DataFrame(result, index=close.index, columns=close.columns)
