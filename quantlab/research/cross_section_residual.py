"""逐形成日截面OLS残差：自变量和因变量均为当天可知的因子。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def regress_daily(dependent, predictors, formed, *, min_samples=200):
    if not predictors or min_samples < len(predictors)+2:
        raise ValueError("至少一个解释变量，样本门槛需足够")
    for frame in (*predictors.values(), formed):
        if not frame.index.equals(dependent.index) or not frame.columns.equals(dependent.columns):
            raise ValueError("输入面板须完全对齐")
    if dependent.index.has_duplicates or dependent.columns.has_duplicates or not dependent.index.is_monotonic_increasing:
        raise ValueError("日期须唯一递增，股票列须唯一")
    residual = pd.DataFrame(np.nan, index=dependent.index, columns=dependent.columns)
    fits = []
    names = list(predictors)
    for date in dependent.index:
        y = dependent.loc[date].to_numpy(dtype=float)
        x = np.column_stack([predictors[k].loc[date].to_numpy(dtype=float) for k in names])
        valid = formed.loc[date].fillna(False).to_numpy(dtype=bool) & np.isfinite(y) & np.isfinite(x).all(axis=1)
        if valid.sum() < min_samples:
            continue
        xv, yv = x[valid], y[valid]
        xc, yc = xv-xv.mean(axis=0), yv-yv.mean()
        scale = xc.std(axis=0)
        if (scale < 1e-12).any() or yc.std() < 1e-12:
            continue
        standardized = xc/scale
        if np.linalg.matrix_rank(standardized) < len(names):
            continue
        beta = np.linalg.lstsq(standardized, yc, rcond=None)[0]/scale
        intercept = float(yv.mean()-xv.mean(axis=0)@beta)
        e = yc-xc@beta
        residual.loc[date, valid] = e
        r2 = 1-float(e@e)/float(yc@yc)
        fits.append({"date": date, "n_formed": int(valid.sum()), "intercept": intercept,
                     **{f"beta_{k}": float(b) for k, b in zip(names, beta)},
                     "r_squared": r2, "std_dependent": float(yc.std()), "std_residual": float(e.std()),
                     "std_retention": float(e.std()/yc.std()), "mean_residual": float(e.mean()),
                     **{f"corr_residual_{k}": float(np.corrcoef(e, xv[:, j])[0, 1]) for j, k in enumerate(names)}})
    return residual, pd.DataFrame(fits)
