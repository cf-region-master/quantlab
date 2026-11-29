"""将已准备的真实财报计算为业绩增速/加速度因子，幂等导入QuantLab。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from quantlab.data.financial_reports import METRICS, REPORTS, panels
from quantlab.factors.operators import FactorCard, factor_hash
from quantlab.factors.preprocess import normalize_spec
from quantlab.storage import store
from quantlab.storage.db import init_db


FORMULAS = {
    "np_yoy": "(NP_q-NP_(q-4))/abs(NP_(q-4))",
    "deducted_np_yoy": "(DeductedNP_q-DeductedNP_(q-4))/abs(DeductedNP_(q-4))",
    "revenue_yoy": "(Revenue_q-Revenue_(q-4))/Revenue_(q-4)",
    "np_yoy_accel": "np_yoy_q-np_yoy_(q-1)",
    "deducted_np_yoy_accel": "deducted_np_yoy_q-deducted_np_yoy_(q-1)",
    "revenue_yoy_accel": "revenue_yoy_q-revenue_yoy_(q-1)",
    "profit_improvement_assets": "(NP_q-NP_(q-4))/TotalAssets_(q-4)",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", choices=list(METRICS), nargs="+", default=list(METRICS))
    parser.add_argument("--pool-id", type=int, default=0, help="默认全部本地资产；可选已有股票池ID")
    parser.add_argument("--min-profit-base", type=float, default=1e6, help="去年单季度利润绝对值门槛，元")
    parser.add_argument("--min-revenue-base", type=float, default=1e6, help="去年单季度营收门槛，元")
    parser.add_argument("--max-age-days", type=int, default=180, help="本期公告最大自然日年龄")
    args = parser.parse_args()
    if not REPORTS.exists():
        parser.error(f"缺少{REPORTS}；请先用prepare_financial_reports.py准备实际公告版本数据")
    mk = store.market()
    settings = {"min_profit_base": args.min_profit_base, "min_revenue_base": args.min_revenue_base,
                "max_age_days": args.max_age_days}
    values = panels(mk.dates, mk.codes, **settings)
    init_db()
    store.ensure_default_pools()
    if args.pool_id != 0 and not store.get_pool(args.pool_id):
        parser.error("股票池不存在")
    pool_id = store.norm_pool_id(args.pool_id)
    _, note = store.pool_mask_for(pool_id, mk)
    selected = list(dict.fromkeys(args.metrics))
    scoped = {key: store._apply_pool(values[key], pool_id, mk)[0] for key in selected}
    for key, value in scoped.items():
        if not np.isfinite(value.to_numpy()).any():
            parser.error(f"{key}没有有效数据；请检查字段、历史长度、基数和公告日期，未导入本批因子")
    spec = normalize_spec({"fillna_method": "none", "outlier_method": "none", "normalize_method": "none",
                           "neutralize_method": "none", "adjust": "hfq", "ic_method": "pearson",
                           "horizons": "5,20", "quantile": 5})
    for metric in selected:
        name = METRICS[metric][0]
        card = FactorCard(
            key=metric, name=name, hypothesis="基本面状态候选；增速主效应及其与过去收益的交互须另做样本外检验",
            formula=FORMULAS[metric], fields=[METRICS[metric][1]], window=0,
            direction="分数高表示增长更快或改善更强；尚未确认未来收益方向，不自动翻转",
            missing_policy=("按实际公告版本，公告次个交易日起使用；累计转单季需相邻季度；"
                            f"利润基数绝对值至少{args.min_profit_base:g}元、营收基数至少{args.min_revenue_base:g}元；"
                            f"本期最新公告超过{args.max_age_days}自然日及分母无效记NaN，不填补；"
                            "资产缩放项仅要求去年同期总资产>0，不使用利润基数门槛"),
            failure_modes=["同比增速受亏损和小基数影响，需分盈利状态研究", "行业会计口径及重述会影响可比性",
                           "只有最新重述快照而没有历史版本不能支持PIT回测"],
            operator="financial_metric", params={"metric": metric, **settings}, preprocess=spec)
        f, created = store.register_factor(
            name=name, hash_code=factor_hash(card, scoped[metric]), source="builtin", expression=card.formula,
            hypothesis=card.hypothesis, direction=card.direction, missing_policy=card.missing_policy,
            failure_modes=card.failure_modes, operator=card.operator, params=card.params, preprocess=spec,
            values=scoped[metric], pool_id=pool_id, universe_note=note,
            notes="年初至今累计利润/营收转单季度；比例0.30=30%，加速度0.20=20个百分点。"
                  "这些是状态因子，尚未估计beta(z)；平台诊断用收盘收益。")
        print(json.dumps({"metric": metric, "id": f.id, "name": name, "created": created}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
