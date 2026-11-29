"""计算并幂等导入20日箱内相对E；默认使用300+500+1000动态成分并集。"""
from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from quantlab.factors.operators import FactorCard, compute_factor, factor_hash
from quantlab.factors.preprocess import normalize_spec
from quantlab.factors.relative_efficiency import factor
from quantlab.storage import store
from quantlab.storage.db import init_db


def verify_research(values, run):
    """核对形成日成员及分数，而非仅比较聚合IC。"""
    observations = pd.read_parquet(run / "observations.parquet")
    max_error = 0.0
    for date, part in observations.groupby("date"):
        expected = part.set_index("code").relative_E.sort_index()
        actual = values.loc[date].dropna().sort_index()
        if not actual.index.equals(expected.index):
            raise ValueError(f"{date}: 与原实验的形成日成员不一致")
        error = float(np.abs(actual.to_numpy()-expected.to_numpy()).max())
        if not np.isfinite(error) or error > 1e-12:
            raise ValueError(f"{date}: 与原实验分数不一致，最大误差{error}")
        max_error = max(max_error, error)
    if observations.empty:
        raise ValueError("原实验逐股观测为空")
    return {"n_dates": int(observations.date.nunique()), "n_observations": len(observations),
            "max_abs_error": max_error}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool-id", type=int, help="默认按定义寻找三指数动态并集；0为全部资产")
    parser.add_argument("--verify-run", type=Path, help="与原实验observations.parquet逐股核对")
    args = parser.parse_args()
    init_db()
    store.ensure_default_pools()
    pools = store.list_pools()
    if args.pool_id is None:
        matches = [p for p in pools if p["kind"] == "index"
                   and set(p["indices"]) == {"csi300", "csi500", "csi1000"}]
        if not matches:
            parser.error("未找到三指数动态并集股票池")
        pool_id = matches[0]["id"]
    else:
        if args.pool_id != 0 and not any(p["id"] == args.pool_id for p in pools):
            parser.error("股票池不存在")
        pool_id = store.norm_pool_id(args.pool_id)
    mk = store.market()
    mask, note = store.pool_mask_for(pool_id, mk)
    spec = normalize_spec({"adjust": "hfq", "fillna_method": "none", "outlier_method": "none",
                           "normalize_method": "none", "neutralize_method": "none",
                           "min_n": 200, "horizons": "5,20", "quantile": 5, "ic_method": "pearson"})
    params = {"window": 20, "bins": 10, "min_cell": 30, "min_bins": 5}
    name = "20日箱内相对趋势效率E"
    card = FactorCard(
        key=name, name=name, hypothesis="在同方向、相近20日收益幅度的股票中，高趋势效率可能提供正向增量预测",
        formula="F=(rank_average(E | date, sign(M), abs(M)_decile)-0.5)/N_cell-0.5; "
                "M=C/C.shift(20)-1; E=abs(sum20(log(C/C.shift(1))))/sum20(abs(log(C/C.shift(1))))",
        fields=["close", "volume", "suspended", "pool_mask"], window=20,
        direction="分数越高，预期收益越高；不再乘M、不翻转符号",
        missing_policy="完整21日有效正价正量且无停牌；M=0或零路径记NaN。10个幅度箱内两方向各至少30只、"
                       "E各至少3个不同值，至少5个有效幅度箱；不合格箱及池外记NaN，不填补",
        failure_modes=["相对E效应存在时期变化，历史回放尚需未见数据验证", "小股票池可能无足够共同支持，整日无值",
                       "未控制市值、行业、波动率及流动性；IC不代表可实现交易收益"],
        operator="relative_efficiency", params=params, preprocess=spec)
    fields = {**mk.fields_for("hfq"), "suspended": mk.suspended, "pool_mask": mask}
    print(f"计算{name}；股票池：{note}", flush=True)
    values = compute_factor(card, fields)
    if not np.isfinite(values.to_numpy()).any():
        parser.error("因子全为NaN；请检查股票池规模和完整行情，不会降低实验门槛")
    verification = verify_research(values, args.verify_run) if args.verify_run else None
    if verification:
        print("逐股复核："+json.dumps(verification, ensure_ascii=False), flush=True)
    notes = ("原始评分q=p-0.5，未加M。形成日先按PIT股票池选成员，历史窗口保留入池前行情。"
             "平台原生诊断使用当日收盘到未来收盘收益；研究实验使用次日开盘起5日收益，指标不可直接混比。")
    f, created = store.register_factor(
        name=name, hash_code=factor_hash(card, values), source="builtin", expression=card.formula,
        hypothesis=card.hypothesis, direction=card.direction, missing_policy=card.missing_policy,
        failure_modes=card.failure_modes, operator=card.operator, params=params, preprocess=spec,
        values=values, pool_id=pool_id, universe_note=note, code=inspect.getsource(factor), notes=notes)
    print(json.dumps({"id": f.id, "created": created, "name": name, "url": f"/factors/{f.id}",
                      "pool_id": pool_id, "n_valid_dates": int(values.notna().any(axis=1).sum()),
                      "n_values": int(values.notna().sum().sum()), "verification": verification}, ensure_ascii=False))


if __name__ == "__main__":
    main()
