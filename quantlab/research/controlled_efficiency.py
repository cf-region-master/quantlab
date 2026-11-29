"""以方向×收益幅度分箱控制M分布，再研究趋势效率；不进行交易或因果推断。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .conditional_returns import ExperimentConfig, _state_row, equal_count_groups


@dataclass(frozen=True)
class ControlConfig:
    magnitude_bins: int = 10
    min_cell: int = 30
    min_leg_valid: int = 5
    min_common_bins: int = 5
    min_coverage: float = .8
    min_regression: int = 200

    def __post_init__(self):
        if self.magnitude_bins < 2 or not 1 <= self.min_common_bins <= self.magnitude_bins:
            raise ValueError("幅度箱数>=2，最低共同箱数须在[1,幅度箱数]内")
        if self.min_cell < 3 * self.min_leg_valid or self.min_leg_valid < 1:
            raise ValueError("min_cell须至少为3×min_leg_valid，min_leg_valid>=1")
        if not 0 < self.min_coverage <= 1 or self.min_regression < 20:
            raise ValueError("覆盖率须在(0,1]内，回归样本至少20只")


def fit_interactions(frame: pd.DataFrame, cfg: ControlConfig) -> list[dict]:
    """两模型用同一有效样本。M按10个百分点、E按0.1缩放，交互项便于用bp解释。"""
    valid = frame[np.isfinite(frame.y)].copy()
    base = {"n_formed": len(frame), "n_valid": len(valid),
            "coverage": len(valid) / len(frame) if len(frame) else 0.}
    records = []
    if len(valid) < cfg.min_regression or base["coverage"] < cfg.min_coverage:
        return [{**base, "model": name, "status": "insufficient", "interaction": np.nan}
                for name in ("linear", "magnitude_controlled")]
    m = valid.m / .1
    # 中心点只由形成日的完整支持样本计算，不受未来标签缺失影响。
    e = (valid.e - frame.e.mean()) / .1
    interaction = m * e
    for name in ("linear", "magnitude_controlled"):
        if name == "linear":
            x = pd.DataFrame({"intercept": 1., "M": m, "E": e, "interaction": interaction})
            y = valid.y
        else:
            x = pd.DataFrame({"M": m, "E": e, "interaction": interaction,
                              "abs_M": m.abs(), "M_abs_M": m * m.abs()})
            # FWL吸收方向×幅度箱固定效应；加入连续幅度及非线性基线。
            cell = valid.cell
            x = x - x.groupby(cell).transform("mean")
            y = valid.y - valid.y.groupby(cell).transform("mean")
        coef, _, rank, singular = np.linalg.lstsq(x.to_numpy(), y.to_numpy(), rcond=None)
        condition = float(singular[0] / singular[-1]) if singular[-1] > 0 else np.inf
        good = rank == x.shape[1] and condition < 1e10
        record = {**base, "model": name, "status": "ok" if good else "rank_deficient",
                  "rank": int(rank), "condition": condition}
        record.update({col: float(v) if good else np.nan for col, v in zip(x.columns, coef)})
        records.append(record)
    return records


def controlled_day(momentum: pd.Series, efficiency: pd.Series, target: pd.Series,
                   cfg: ControlConfig) -> dict:
    frame = pd.DataFrame({"m": momentum, "e": efficiency, "y": target})
    frame.y = frame.y.where(np.isfinite(frame.y))
    frame = frame[np.isfinite(frame.m) & np.isfinite(frame.e) & frame.m.ne(0)].copy()
    bins = equal_count_groups(frame.m.abs(), cfg.magnitude_bins)
    frame["bin"] = bins
    frame = frame.dropna(subset=["bin"])
    frame["bin"] = frame.bin.astype(int)
    frame["sign"] = np.where(frame.m > 0, "winner", "loser")
    frame["cell"] = frame.bin.astype(str) + "_" + frame.sign
    cells, support_bins = [], []
    for bin_id in range(1, cfg.magnitude_bins + 1):
        sides = [frame[(frame.bin == bin_id) & (frame.sign == side)] for side in ("loser", "winner")]
        if any(len(part) < cfg.min_cell or part.e.nunique() < 3 for part in sides):
            continue
        support_bins.append(bin_id)
        for side, part in zip(("loser", "winner"), sides):
            groups = equal_count_groups(part.e, 3)  # 在未来标签检查前固定成员
            for i, state in enumerate(("low", "mid", "high"), 1):
                member = part.loc[groups.index[groups == i]]
                nv = int(member.y.notna().sum())
                coverage = nv / len(member)
                good = nv >= cfg.min_leg_valid and coverage >= cfg.min_coverage
                cells.append({"bin": bin_id, "side": side, "state": state,
                              "n_formed": len(member), "n_valid": nv, "coverage": coverage,
                              "future_return": member.y.mean() if good else np.nan,
                              "mean_M": member.m.mean(), "mean_abs_M": member.m.abs().mean(),
                              "mean_E": member.e.mean()})
    supported = frame[frame.bin.isin(support_bins)]
    regression = fit_interactions(supported, cfg)
    rows, matched = [], []
    cells = pd.DataFrame(cells)
    valid_bins = []
    if len(cells):
        valid_bins = [int(b) for b, part in cells.groupby("bin")
                      if len(part) == 6 and part.future_return.notna().all()]
    diagnostics = {"n_formed": len(frame), "n_support": len(supported),
                   "support_fraction": len(supported) / len(frame) if len(frame) else 0.,
                   "n_supported_bins": len(support_bins), "n_valid_bins": len(valid_bins),
                   "label_coverage": supported.y.notna().mean() if len(supported) else np.nan}
    if len(valid_bins) < cfg.min_common_bins:
        return {"daily": rows, "matched": matched, "cells": cells,
                "regressions": regression, "coverage": diagnostics}
    # 三个状态使用相同的幅度箱、相同箱权重；比较只在统计有效的共同箱上进行。
    # 原始比较组在形成日支持样本中固定；未来标签缺失不能导致重切E组。
    common = supported
    raw_groups = equal_count_groups(common.e, 3)
    for i, state in enumerate(("low", "mid", "high"), 1):
        raw = common.loc[raw_groups.index[raw_groups == i]]
        stats, _ = _state_row(raw.m, raw.y, ExperimentConfig(
            min_samples=25, min_coverage=cfg.min_coverage))
        m_groups = equal_count_groups(raw.m, 5)
        rows.append({"method": "raw_same_support", "state": state,
                     "reversal_spread": stats["reversal_spread"],
                     "past_return_gap": raw.m.reindex(m_groups.index[m_groups == 5]).mean()
                     - raw.m.reindex(m_groups.index[m_groups == 1]).mean(),
                     "mean_E": raw.e.mean(), "n_bins": len(valid_bins)})
        for bin_id in valid_bins:
            part = cells[(cells.bin == bin_id) & (cells.state == state)].set_index("side")
            matched.append({"bin": bin_id, "state": state,
                            "reversal_spread": part.loc["loser", "future_return"] - part.loc["winner", "future_return"],
                            "past_return_gap": part.loc["winner", "mean_M"] - part.loc["loser", "mean_M"],
                            "mean_E": part.mean_E.mean(),
                            "mean_abs_M_loser": part.loc["loser", "mean_abs_M"],
                            "mean_abs_M_winner": part.loc["winner", "mean_abs_M"]})
        subset = [r for r in matched if r["state"] == state]
        rows.append({"method": "magnitude_controlled", "state": state,
                     "reversal_spread": float(np.mean([r["reversal_spread"] for r in subset])),
                     "past_return_gap": float(np.mean([r["past_return_gap"] for r in subset])),
                     "mean_E": float(np.mean([r["mean_E"] for r in subset])), "n_bins": len(valid_bins)})
    return {"daily": rows, "matched": matched, "cells": cells,
            "regressions": regression, "coverage": diagnostics}
