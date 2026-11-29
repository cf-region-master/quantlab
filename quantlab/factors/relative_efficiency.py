"""20日收益方向、幅度条件下的相对趋势效率；仅使用形成日及以前信息。"""


def factor(fields, window=20, bins=10, min_cell=30, min_bins=5):
    """返回date×code的箱内相对E；本函数也可作为手写因子源码导入。

    pool_mask仅限制形成日成员，不抹去入池之前的真实行情历史。
    suspended可选；未提供时仍以正价格、正成交量约束整个window+1日窗口。
    """
    import numpy as np
    import pandas as pd

    if window < 2 or bins != 10 or min_cell < 3 or not 1 <= min_bins <= bins:
        raise ValueError("要求window>=2、bins=10、min_cell>=3、1<=min_bins<=10")
    close = fields["close"]
    if (not close.index.is_monotonic_increasing or close.index.has_duplicates
            or close.columns.has_duplicates):
        raise ValueError("行情日期须唯一递增，股票代码须唯一")
    volume = fields["volume"].reindex(index=close.index, columns=close.columns)
    valid = np.isfinite(close) & close.gt(0) & np.isfinite(volume) & volume.gt(0)
    suspended = fields.get("suspended")
    if suspended is not None:
        valid &= ~suspended.reindex(index=close.index, columns=close.columns).fillna(True).astype(bool)
    price = close.where(valid)
    log_return = np.log(price / price.shift(1))
    total = log_return.rolling(window, min_periods=window).sum()
    absolute = log_return.abs().rolling(window, min_periods=window).sum()
    efficiency = (total.abs() / absolute.where(absolute > 0)).clip(0, 1)
    momentum = price / price.shift(window) - 1
    members = fields.get("pool_mask")
    if members is not None:
        members = members.reindex(index=close.index, columns=close.columns).fillna(False).astype(bool)
    out = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    for date in close.index:
        frame = pd.DataFrame({"M": momentum.loc[date], "E": efficiency.loc[date]})
        eligible = np.isfinite(frame.M) & np.isfinite(frame.E) & frame.M.ne(0)
        if members is not None:
            eligible &= members.loc[date]
        frame = frame.loc[eligible].sort_index()
        if len(frame) < bins or frame.M.abs().nunique() < bins:
            continue
        # 同幅度并列按代码稳定排序；箱号与研究脚本完全一致。
        order = frame.M.abs().sort_values(kind="stable").index
        frame["bin"] = pd.Series(np.arange(len(order))*bins//len(order)+1, index=order)
        frame["sign"] = np.where(frame.M > 0, 1, -1)
        groups = frame.groupby(["bin", "sign"])
        counts = groups.size().unstack("sign").reindex(columns=[-1, 1]).fillna(0)
        unique = groups.E.nunique().unstack("sign").reindex(columns=[-1, 1]).fillna(0)
        supported = counts.index[(counts.min(axis=1) >= min_cell) & (unique.min(axis=1) >= 3)]
        if len(supported) < min_bins:
            continue
        frame = frame[frame.bin.isin(supported)]
        groups = frame.groupby(["bin", "sign"])
        q = (groups.E.rank(method="average")-.5)/groups.E.transform("size")-.5
        out.loc[date, q.index] = q
    return out
