"""版本化财报 -> 单季度业绩状态 -> 日频PIT面板；金额单位统一为元。

输入每行是当时实际披露的版本，ann_date不能用报告期替代。
同一报告期的修订必须保留原版本并另加实际修订公告日。
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import ROOT

REPORTS = ROOT / "data" / "raw" / "financial_reports.parquet"
VALUE_FIELDS = ("net_profit", "deducted_net_profit", "revenue", "total_assets")
METRICS = {
    "np_yoy": ("归母净利润单季度同比增速", "net_profit"),
    "deducted_np_yoy": ("扣非归母净利润单季度同比增速", "deducted_net_profit"),
    "revenue_yoy": ("营业收入单季度同比增速", "revenue"),
    "np_yoy_accel": ("归母净利润同比增速变化", "net_profit"),
    "deducted_np_yoy_accel": ("扣非归母净利润同比增速变化", "deducted_net_profit"),
    "revenue_yoy_accel": ("营业收入同比增速变化", "revenue"),
    "profit_improvement_assets": ("归母净利润同比改善/去年同期总资产", "net_profit"),
}


def normalize_reports(reports: pd.DataFrame) -> pd.DataFrame:
    required = {"code", "period_end", "ann_date"}
    if not required.issubset(reports.columns):
        raise ValueError(f"财报缺少列：{sorted(required-set(reports.columns))}")
    if not any(f in reports.columns for f in VALUE_FIELDS):
        raise ValueError(f"至少提供一项金额字段：{VALUE_FIELDS}")
    df = reports.copy()
    df["code"] = df.code.astype(str).str.upper().str.replace(r"^(SH|SZ|BJ)", "", regex=True).str.split(".").str[0].str.zfill(6)
    if not df.code.str.fullmatch(r"\d{6}").all():
        raise ValueError("code必须为六位A股代码或Tushare ts_code")
    for key in ("period_end", "ann_date"):
        df[key] = pd.to_datetime(df[key].astype(str), format="mixed", errors="raise").dt.normalize()
        if df[key].isna().any():
            raise ValueError(f"{key}不能缺失")
    # 如提供实际公告日，采用两者较晚者，不能被原始ann_date回填到过去。
    if "f_ann_date" in df:
        actual = pd.to_datetime(df.f_ann_date.astype("string"), format="mixed", errors="raise").dt.normalize()
        df["ann_date"] = pd.concat([df.ann_date, actual], axis=1).max(axis=1)
    if not df.period_end.dt.is_quarter_end.all() or (df.ann_date < df.period_end).any():
        raise ValueError("period_end须为自然季度末，公告日不得早于报告期末")
    for key in VALUE_FIELDS:
        df[key] = pd.to_numeric(df[key], errors="raise") if key in df else np.nan
        if np.isinf(df[key].to_numpy(dtype=float)).any():
            raise ValueError(f"{key}存在无穷值")
    keys = ["code", "period_end", "ann_date"]
    # 同日不同报表可互补列；同一字段冲突则拒绝，不任意选一条。
    grouped = df.groupby(keys, sort=True)
    if (grouped[list(VALUE_FIELDS)].nunique() > 1).any().any():
        raise ValueError("同代码、报告期及公告日的字段冲突；请明确版本，不能任意去重")
    return grouped[list(VALUE_FIELDS)].first().reset_index()


def read_reports(path: Path = REPORTS) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"缺少财报版本数据 {path}；格式及准备步骤见docs/PERFORMANCE_GROWTH_FACTORS.md")
    raw = pd.read_csv(path, dtype={"code": str}) if path.suffix.lower() == ".csv" else pd.read_parquet(path)
    return normalize_reports(raw)


def build_panels(reports, dates, codes, *, min_profit_base=1e6, min_revenue_base=1e6, max_age_days=180):
    """收盘形成信号，公告次个交易日起可用；最新可知版本逐事件重算。

    前三项利润/营收输入必须为年初至今累计值；total_assets是期末存量。
    q的单季度值只允许用同年相邻累计值相减，不跨年、不以最近可用季度替代。
    """
    dates = pd.DatetimeIndex(dates)
    if (not dates.is_monotonic_increasing or dates.has_duplicates or dates.hasnans
            or dates.tz is not None or not dates.equals(dates.normalize())):
        raise ValueError("交易日须为唯一递增、无时区的日频日期")
    if min_profit_base < 0 or min_revenue_base < 0 or max_age_days < 1:
        raise ValueError("基数门槛须>=0，max_age_days须>=1")
    if len(set(codes)) != len(codes):
        raise ValueError("股票代码重复")
    df = normalize_reports(reports)
    out = {key: pd.DataFrame(np.nan, index=dates, columns=codes) for key in METRICS}
    if len(dates) == 0:
        return out
    for code, stock in df[df.code.isin(codes) & (df.ann_date < dates[-1])].groupby("code"):
        state = {field: {} for field in VALUE_FIELDS}
        releases = {field: {} for field in VALUE_FIELDS}
        event_dates, events, anchors = [], [], []

        def quarter_value(field, quarter):
            values = state[field]
            current = values.get(quarter, np.nan)
            return current if quarter.quarter == 1 else current-values.get(quarter-1, np.nan)

        def growth(field, quarter):
            current, previous = quarter_value(field, quarter), quarter_value(field, quarter-4)
            floor = min_revenue_base if field == "revenue" else min_profit_base
            denominator = previous if field == "revenue" else abs(previous)
            if not np.isfinite(current) or not np.isfinite(denominator) or denominator <= 0 or denominator < floor:
                return np.nan
            return (current-previous)/denominator

        for ann, revisions in stock.groupby("ann_date", sort=True):
            for row in revisions.itertuples(index=False):
                quarter = row.period_end.to_period("Q-DEC")
                for field in VALUE_FIELDS:
                    value = getattr(row, field)
                    if pd.notna(value):
                        state[field][quarter] = float(value)
                        releases[field][quarter] = ann
            scores, timestamps = {}, {}
            for metric, (_, field) in METRICS.items():
                if not state[field]:
                    scores[metric], timestamps[metric] = np.nan, pd.NaT
                    continue
                q = max(state[field])  # 旧报告晚到或修订，不得让最新季度倒退。
                timestamps[metric] = releases[field][q]
                if metric == "profit_improvement_assets":
                    assets = state["total_assets"].get(q-4, np.nan)
                    scores[metric] = ((quarter_value(field, q)-quarter_value(field, q-4))/assets
                                      if np.isfinite(assets) and assets > 0 else np.nan)
                elif metric.endswith("_accel"):
                    scores[metric] = growth(field, q)-growth(field, q-1)
                else:
                    scores[metric] = growth(field, q)
            event_dates.append(ann)
            events.append(scores)
            anchors.append(timestamps)
        if not events:
            continue
        # searchsorted避免ffill把明确NaN事件错误填成上一期有效评分。
        pos = pd.DatetimeIndex(event_dates).searchsorted(dates, side="left")-1
        observable = pos >= 0
        for metric in METRICS:
            values = np.full(len(dates), np.nan)
            ix = pos[observable]
            scores = np.array([e[metric] for e in events], dtype=float)[ix]
            published = pd.DatetimeIndex([a[metric] for a in anchors])[ix]
            age = (dates[observable]-published).days.to_numpy()
            scores[(age > max_age_days) | pd.isna(published)] = np.nan
            values[observable] = scores
            out[metric][code] = values
    return out


@lru_cache(maxsize=2)
def _cached(path, mtime_ns, size, dates, codes, min_profit_base, min_revenue_base, max_age_days):
    return build_panels(read_reports(Path(path)), pd.DatetimeIndex(dates), list(codes),
                        min_profit_base=min_profit_base, min_revenue_base=min_revenue_base,
                        max_age_days=max_age_days)


def panels(dates, codes, path: Path = REPORTS, *, min_profit_base=1e6, min_revenue_base=1e6, max_age_days=180):
    """默认门槛：利润/营收去年单季基数至少100万元，最新本期公告不超过180自然日。"""
    path = Path(path)
    if not path.exists():
        read_reports(path)  # 统一缺数据提示，不创建替代数据。
    stat = path.stat()
    return _cached(str(path.resolve()), stat.st_mtime_ns, stat.st_size, tuple(dates), tuple(codes),
                   min_profit_base, min_revenue_base, max_age_days)


def clear_cache():
    _cached.cache_clear()
