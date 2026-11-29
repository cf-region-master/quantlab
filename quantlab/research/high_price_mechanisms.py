"""价格×时间诊断：原高低价5日的可加分解，以及每半窗口固定5日对照。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from quantlab.factors.high_price_reversal import factor


def price_time_scores(fields):
    close = fields['close']
    c = close.to_numpy(dtype=float)
    b = factor(fields, window=20, fraction=.25, min_valid=20)
    supported = np.isfinite(b.to_numpy())
    r = close.div(close.shift(1)).sub(1).to_numpy(dtype=float)
    names = ['L', 'H_old_contrib', 'H_recent_contrib', 'L_old_contrib', 'L_recent_contrib',
             'H_old_balanced', 'L_old_balanced', 'H_recent_balanced', 'L_recent_balanced']
    audit_names = ['H_age', 'L_age', 'H_recent_share', 'L_recent_share',
                   'H_old_age', 'L_old_age', 'H_recent_age', 'L_recent_age']
    values = {name: np.full(c.shape, np.nan) for name in names+audit_names}
    ages = np.arange(19, -1, -1)[:, None]
    for t in range(20, len(close)):
        cw, rw = c[t-19:t+1], r[t-19:t+1]
        ok = supported[t]
        order = np.argsort(cw, axis=0, kind='stable')
        masks = {}
        for prefix, selected in (('H', order[-5:]), ('L', order[:5])):
            mask = np.zeros(cw.shape, dtype=bool)
            np.put_along_axis(mask, selected, True, axis=0)
            masks[prefix] = mask
            selected_r = np.where(mask, rw, 0.)
            for half, sl in (('old', slice(0, 10)), ('recent', slice(10, 20))):
                values[f'{prefix}_{half}_contrib'][t] = np.where(ok, -selected_r[sl].sum(axis=0)/5, np.nan)
                local_order = np.argsort(cw[sl], axis=0, kind='stable')
                chosen = local_order[-5:] if prefix == 'H' else local_order[:5]
                local_mean = -np.take_along_axis(rw[sl], chosen, axis=0).mean(axis=0)
                values[f'{prefix}_{half}_balanced'][t] = np.where(ok, local_mean, np.nan)
                local_age = np.take_along_axis(np.broadcast_to(ages[sl], cw[sl].shape), chosen, axis=0).mean(axis=0)
                values[f'{prefix}_{half}_age'][t] = np.where(ok, local_age, np.nan)
            values[f'{prefix}_age'][t] = np.where(ok, (mask*ages).sum(axis=0)/5, np.nan)
            values[f'{prefix}_recent_share'][t] = np.where(ok, mask[10:].sum(axis=0)/5, np.nan)
        values['L'][t] = np.where(ok, -np.where(masks['L'], rw, 0.).sum(axis=0)/5, np.nan)
    panels = {k: pd.DataFrame(v, index=close.index, columns=close.columns) for k, v in values.items()}
    if not np.allclose(b, panels['H_old_contrib']+panels['H_recent_contrib'], atol=1e-13, equal_nan=True):
        raise ValueError('原高价因子未被贡献项准确分解')
    if not np.allclose(panels['L'], panels['L_old_contrib']+panels['L_recent_contrib'], atol=1e-13, equal_nan=True):
        raise ValueError('原低价因子未被贡献项准确分解')
    return {'B': b, **{k: panels[k] for k in names}}, {k: panels[k] for k in audit_names}
