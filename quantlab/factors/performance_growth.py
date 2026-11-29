"""财报状态因子：原始增速和加速度，不预设动量/反转交互方向。"""
from __future__ import annotations

import numpy as np

from ..data.financial_reports import METRICS


def op_financial_metric(fields, metric="deducted_np_yoy", **_):
    if metric not in METRICS:
        raise ValueError(f"未知财报因子{metric}；可选：{', '.join(METRICS)}")
    if metric not in fields:
        raise FileNotFoundError("未加载财报PIT面板；请准备data/raw/financial_reports.parquet，见docs/PERFORMANCE_GROWTH_FACTORS.md")
    ref = fields["close"]
    return fields[metric].reindex(index=ref.index, columns=ref.columns).replace([np.inf, -np.inf], np.nan).copy()
