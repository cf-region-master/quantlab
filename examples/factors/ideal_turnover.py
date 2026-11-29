def factor(fields):
    """理想换手率的正向评分：低价态平均换手率-高价态平均换手率。

    按每只股票自身20日窗口内的收盘价切割，默认各取25%，人数向下取整。
    至少10个有效日；排除无行情、停牌及全部一字价格日。
    turnover_rate为比例（0.03=3%），不是成交量。
    """
    import numpy as np
    import pandas as pd

    window, fraction, min_valid = 20, 0.25, 10
    if "turnover_rate" not in fields:
        raise ValueError("缺少真实换手率turnover_rate；请先准备data/raw/daily_basic.parquet，不能用volume替代")
    close = fields["close"]
    high = fields["high"].reindex_like(close).to_numpy(dtype=float)
    low = fields["low"].reindex_like(close).to_numpy(dtype=float)
    volume = fields["volume"].reindex_like(close).to_numpy(dtype=float)
    price = close.to_numpy(dtype=float)
    turnover = fields["turnover_rate"].reindex_like(close).to_numpy(dtype=float)
    valid = (np.isfinite(high) & np.isfinite(low) & np.isfinite(price)
             & np.isfinite(volume) & (volume > 0) & (low > 0) & (high > low)
             & (price >= low) & (price <= high) & np.isfinite(turnover) & (turnover > 0))
    suspended = fields.get("suspended")
    if suspended is not None:
        valid &= ~suspended.reindex_like(close).fillna(True).to_numpy(dtype=bool)
    result = np.full(price.shape, np.nan, dtype=float)
    position = np.arange(window)[:, None]
    for t in range(window-1, len(close)):
        begin = t-window+1
        eligible = valid[begin:t+1]
        n = eligible.sum(axis=0)
        k = np.maximum(1, np.floor(n*fraction).astype(int))
        order = np.argsort(np.where(eligible, price[begin:t+1], np.inf), axis=0, kind="stable")
        sorted_turnover = np.take_along_axis(turnover[begin:t+1], order, axis=0)
        low_mean = np.where(position < k, sorted_turnover, 0.).sum(axis=0)/k
        high_mean = np.where((position >= n-k) & (position < n), sorted_turnover, 0.).sum(axis=0)/k
        result[t] = np.where(n >= min_valid, low_mean-high_mean, np.nan)
    return pd.DataFrame(result, index=close.index, columns=close.columns)
