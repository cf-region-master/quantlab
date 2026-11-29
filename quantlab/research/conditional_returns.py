"""收益路径状态下的动量/反转诊断，收益标签为次日开盘起的 h 日收益。

输出是含重叠标签的描述性统计，不是可执行组合净值。分组只使用形成日信息；
未来缺价只影响标签覆盖率，不重新分组，也不将缺失收益填零。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ExperimentConfig:
    lookback: int = 20
    horizon: int = 5
    return_groups: int = 5
    min_samples: int = 25
    min_leg_samples: int = 3
    min_coverage: float = 0.8
    bootstrap_samples: int = 1000
    block_days: int = 26
    seed: int = 7

    def __post_init__(self):
        if self.lookback < 2 or self.horizon < 1 or self.return_groups < 2:
            raise ValueError("lookback>=2、horizon>=1、return_groups>=2")
        if self.min_samples < self.return_groups or self.min_leg_samples < 1:
            raise ValueError("min_samples须不少于收益组数，min_leg_samples>=1")
        if not 0 < self.min_coverage <= 1:
            raise ValueError("min_coverage须在(0,1]内")
        if self.bootstrap_samples < 1 or self.block_days < self.horizon + 1:
            raise ValueError("bootstrap_samples>=1，block_days须至少为horizon+1")


def path_features(close: pd.DataFrame, volume: pd.DataFrame,
                  suspended: pd.DataFrame, lookback: int = 20) -> dict[str, pd.DataFrame]:
    """完整的 L+1 日行情窗口；零路径不制造趋势效率或收益集中度。"""
    valid = (np.isfinite(close) & (close > 0) & np.isfinite(volume)
             & (volume > 0) & ~suspended.fillna(True).astype(bool))
    price = close.where(valid)
    log_return = np.log(price / price.shift(1))
    total = log_return.rolling(lookback, min_periods=lookback).sum()
    absolute = log_return.abs().rolling(lookback, min_periods=lookback).sum()
    squares = log_return.pow(2).rolling(lookback, min_periods=lookback).sum()
    denominator = absolute.where(absolute > 0)
    return {
        "momentum": price / price.shift(lookback) - 1,
        "efficiency": (total.abs() / denominator).clip(0, 1),
        "concentration": squares / denominator.pow(2),
    }


def open_forward_return(open_price: pd.DataFrame, volume: pd.DataFrame,
                        suspended: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """t收盘形成，t+1开盘进入，t+h+1开盘退出；端点无法交易则标签缺失。"""
    valid = (np.isfinite(open_price) & (open_price > 0) & np.isfinite(volume)
             & (volume > 0) & ~suspended.fillna(True).astype(bool))
    p = open_price.where(valid)
    return (p.shift(-(horizon + 1)) / p.shift(-1) - 1).replace([np.inf, -np.inf], np.nan)


def equal_count_groups(values: pd.Series, groups: int) -> pd.Series:
    """按值升序等人数分组；同值按代码排序，完全常数或不同值太少时不强分。"""
    v = values[np.isfinite(values)].sort_index()
    if len(v) < groups or v.nunique() < groups:
        return pd.Series(dtype="int64")
    order = v.sort_values(kind="stable").index
    labels = np.minimum(np.arange(len(order)) * groups // len(order) + 1, groups)
    return pd.Series(labels, index=order)


def _state_row(momentum: pd.Series, label: pd.Series, cfg: ExperimentConfig):
    # 先固定形成日分组，再读未来标签。绝不能按未来收益是否缺失重新切组。
    buckets = equal_count_groups(momentum, cfg.return_groups)
    label = label.where(np.isfinite(label))
    valid = np.isfinite(label)
    n, nv = len(momentum), int(valid.sum())
    coverage = nv / n if n else 0.0
    ic = beta = np.nan
    if nv >= cfg.min_samples and coverage >= cfg.min_coverage:
        x, y = momentum[valid], label[valid]
        if x.nunique() > 1 and y.nunique() > 1:
            ic = x.rank(method="average").corr(y.rank(method="average"))
        variance = float(x.var(ddof=0))
        if variance > 1e-16:
            beta = float(((x - x.mean()) * (y - y.mean())).mean() / variance)
    legs = []
    for group in range(1, cfg.return_groups + 1):
        members = buckets.index[buckets == group]
        y = label.reindex(members)
        count = int(np.isfinite(y).sum())
        cov = count / len(members) if len(members) else 0.0
        mean = (float(y.mean()) if count >= cfg.min_leg_samples
                and cov >= cfg.min_coverage else np.nan)
        legs.append({"return_group": group, "n_formed": len(members),
                     "n_valid": count, "coverage": cov, "mean_forward_return": mean})
    spread = legs[-1]["mean_forward_return"] - legs[0]["mean_forward_return"]
    if n < cfg.min_samples or coverage < cfg.min_coverage:
        spread = np.nan
    return {"n_formed": n, "n_valid": nv, "coverage": coverage,
            "rank_ic": ic, "beta": beta, "momentum_spread": spread,
            "reversal_spread": -spread}, legs


def mean_interval(values: pd.Series, *, samples: int, block_days: int, seed: int) -> dict:
    """沿交易日顺序的循环移动区块bootstrap，保留缺失日期及其时间间隔。"""
    x = values.to_numpy(dtype=float)
    n_valid = int(np.isfinite(x).sum())
    result = {"n_days": n_valid, "mean": float(np.nanmean(x)) if n_valid else None,
              "ci_low": None, "ci_high": None}
    if n_valid < max(10, 2 * block_days):
        return result
    rng = np.random.default_rng(seed)
    estimates = []
    n_blocks = int(np.ceil(len(x) / block_days))
    for _ in range(samples):
        starts = rng.integers(0, len(x), size=n_blocks)
        idx = ((starts[:, None] + np.arange(block_days)) % len(x)).ravel()[:len(x)]
        chosen = x[idx]
        if np.isfinite(chosen).any():
            estimates.append(float(np.nanmean(chosen)))
    if estimates:
        result["ci_low"], result["ci_high"] = map(float, np.quantile(estimates, [0.025, 0.975]))
    return result


def run_experiments(close: pd.DataFrame, open_price: pd.DataFrame, volume: pd.DataFrame,
                    suspended: pd.DataFrame, pool_mask: pd.DataFrame,
                    cfg: ExperimentConfig, *, start=None, end=None) -> dict:
    if not isinstance(close.index, pd.DatetimeIndex) or not close.index.is_monotonic_increasing:
        raise ValueError("行情须按交易日升序排列")
    if close.index.has_duplicates or close.columns.has_duplicates:
        raise ValueError("日期或股票代码重复")
    for name, frame in (("open", open_price), ("volume", volume),
                        ("suspended", suspended), ("pool", pool_mask)):
        if not frame.index.equals(close.index) or not frame.columns.equals(close.columns):
            raise ValueError(f"{name}面板须与收盘价完全对齐")
    features = path_features(close, volume, suspended, cfg.lookback)
    target = open_forward_return(open_price, volume, suspended, cfg.horizon)
    # 最末h+1天缺少完整的日历跨度，不作为已经成熟的预测样本。
    dates = close.index[:max(0, len(close.index) - cfg.horizon - 1)]
    if start is not None:
        dates = dates[dates >= pd.Timestamp(start)]
    if end is not None:
        dates = dates[dates <= pd.Timestamp(end)]
    common = (pool_mask.fillna(False).astype(bool)
              & np.isfinite(features["momentum"])
              & np.isfinite(features["efficiency"])
              & np.isfinite(features["concentration"]))
    daily, legs, coverage = [], [], []
    for date in dates:
        members = common.columns[common.loc[date]]
        coverage.append({"date": date, "n_pool": int(pool_mask.loc[date].fillna(False).sum()),
                         "n_feature_valid": len(members),
                         "n_label_valid": int(np.isfinite(target.loc[date, members]).sum())})
        if len(members) < cfg.min_samples:
            continue
        m, y = features["momentum"].loc[date, members], target.loc[date, members]
        for experiment in ("efficiency", "concentration"):
            labels = equal_count_groups(features[experiment].loc[date, members], 3)
            subsets = {"all": members, **{
                state: labels.index[labels == i]
                for i, state in enumerate(("low", "mid", "high"), 1)}}
            for state, stocks in subsets.items():
                if not len(stocks):
                    continue
                stats, bins = _state_row(m.loc[stocks], y.loc[stocks], cfg)
                keys = {"date": date, "experiment": experiment, "state": state}
                daily.append({**keys, **stats})
                legs.extend({**keys, **leg} for leg in bins)
    if not daily:
        raise ValueError("无可研究样本：检查行情长度、股票池、起止日期和最低样本数")
    daily = pd.DataFrame(daily)
    summaries, contrasts = [], []
    for (experiment, state), part in daily.groupby(["experiment", "state"], sort=True):
        record = {"experiment": experiment, "state": state,
                  "n_formed_total": int(part.n_formed.sum()),
                  "label_coverage": float(part.n_valid.sum() / part.n_formed.sum())}
        # 缺失日期补回完整日历，bootstrap不把相隔数月的有效日拼成连续日。
        for metric in ("rank_ic", "beta", "momentum_spread", "reversal_spread"):
            series = part.set_index("date")[metric].reindex(dates)
            record.update({f"{metric}_{key}": value for key, value in mean_interval(
                series, samples=cfg.bootstrap_samples, block_days=cfg.block_days,
                seed=cfg.seed).items()})
        summaries.append(record)
    for experiment in ("efficiency", "concentration"):
        p = daily[daily.experiment == experiment]
        for metric in ("rank_ic", "momentum_spread"):
            table = p.pivot(index="date", columns="state", values=metric).reindex(dates)
            diff = table.get("high", pd.Series(np.nan, index=dates)) - table.get(
                "low", pd.Series(np.nan, index=dates))
            contrasts.append({"experiment": experiment, "metric": metric,
                              "contrast": "high_minus_low", **mean_interval(
                                  diff, samples=cfg.bootstrap_samples, block_days=cfg.block_days,
                                  seed=cfg.seed)})
    return {"config": asdict(cfg), "daily": daily, "legs": pd.DataFrame(legs),
            "coverage": pd.DataFrame(coverage), "summary": pd.DataFrame(summaries),
            "contrasts": pd.DataFrame(contrasts)}
