"""将20日高价态反转(-H)幂等导入因子库，默认沿用三指数PIT并集及完整有效窗口。"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from quantlab.factors.diagnostics import ic_table
from quantlab.factors.high_price_reversal import factor
from quantlab.factors.operators import FactorCard, compute_factor, factor_hash, values_digest
from quantlab.factors.preprocess import normalize_spec
from quantlab.research.conditional_returns import open_forward_return
from quantlab.research.price_split_momentum import split_momentum
from quantlab.storage import store
from quantlab.storage.db import init_db


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_research(values, fields, mask, mk, run):
    metadata = json.loads((run/"manifest.json").read_text())
    for path, digest in metadata["input_sha256"].items():
        if sha(path) != digest:
            raise ValueError(f"研究输入已变化：{path}")
    for name, digest in metadata["outputs"].items():
        if sha(run/name) != digest:
            raise ValueError(f"研究产物已变化：{name}")
    expected = -split_momentum(fields)["high_mean"]
    if mask is not None:
        expected = expected.where(mask.reindex_like(expected).fillna(False))
    if not np.allclose(values, expected, rtol=0, atol=1e-12, equal_nan=True):
        raise ValueError("正式因子与研究-H的逐股评分不一致")
    error = float(np.nanmax(np.abs(values.to_numpy()-expected.to_numpy())))
    daily = pd.read_csv(run/"daily.csv", parse_dates=["date"])
    reference = daily[(daily.cohort == "strict20") & (daily.factor == "high_mean")]
    if reference.empty:
        raise ValueError("缺少完整有效窗口的高价日研究记录")
    targets = {h: open_forward_return(mk.price("open", "hfq"), mk.volume, mk.suspended, h) for h in (5, 20)}
    common = np.isfinite(targets[5]) & np.isfinite(targets[20])
    metrics = {}
    for horizon in (5, 20):
        ref = reference[reference.horizon == horizon].set_index("date")
        sample = values.reindex(ref.index)
        table = ic_table(sample, targets[horizon].where(common).reindex(ref.index), 200)
        if not np.allclose(table[["ic", "rank_ic"]], -ref[["ic", "rank_ic"]], rtol=0, atol=1e-12):
            raise ValueError(f"{horizon}日研究IC无法复现；检查股票池及评分")
        if not np.array_equal(table.n_valid.to_numpy(), ref.n_valid.to_numpy()):
            raise ValueError("研究评价样本数量不一致")
        if not np.array_equal(sample.notna().sum(axis=1).to_numpy(), ref.n_formed.to_numpy()):
            raise ValueError("研究形成日成员数量不一致")
        metrics[str(horizon)] = {"ic": float(table.ic.mean()), "rank_ic": float(table.rank_ic.mean()),
                                 "n_dates": len(table), "n_valid": int(table.n_valid.sum())}
    return {"run": str(run.resolve()), "manifest_sha256": sha(run/"manifest.json"),
            "n_values_checked": int(values.notna().sum().sum()), "max_abs_score_error": error,
            "research_open_label_metrics": metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool-id", type=int, help="默认三指数PIT并集；0为全部本地资产")
    parser.add_argument("--verify-run", type=Path, help="核对价格切割动量研究评分、样本及开盘收益IC")
    args = parser.parse_args()
    init_db()
    store.ensure_default_pools()
    pools = store.list_pools()
    if args.pool_id is None:
        matches = [p for p in pools if p["kind"] == "index" and set(p["indices"]) == {"csi300", "csi500", "csi1000"}]
        if not matches:
            parser.error("未找到三指数PIT并集")
        pool_id = matches[0]["id"]
    else:
        if args.pool_id != 0 and not any(p["id"] == args.pool_id for p in pools):
            parser.error("股票池不存在")
        pool_id = store.norm_pool_id(args.pool_id)
    mk = store.market()
    mask, note = store.pool_mask_for(pool_id, mk)
    params = {"window": 20, "fraction": .25, "min_valid": 20}
    spec = normalize_spec({"adjust": "hfq", "fillna_method": "none", "outlier_method": "none",
                           "normalize_method": "none", "neutralize_method": "none", "min_n": 200,
                           "horizons": "5,20", "quantile": 5, "ic_method": "pearson"})
    name = "20日高价态反转"
    card = FactorCard(
        key=name, name=name, hypothesis="同一股票过去20日内，收盘价较高日的平均日收益越高，后续收益可能越弱",
        formula="-mean(C(s)/C(s-1)-1 | s in top 25% closing-price days of trailing 20 sessions)",
        fields=["close", "high", "low", "volume", "suspended"], window=20,
        direction="-H：高价日平均收益取负，分数越高越优；不是高低价差或绝对股价筛选",
        missing_policy="需完整20个有效收益日及21日收盘历史；正价正量、无停牌，排除high==low一字日；"
                       "选收盘价最高5日，价格并列按日期稳定排序；不足记NaN，不填补",
        failure_modes=["2025年历史比较中弱于普通20日反转，未获独立样本外确认",
                       "含波动率暴露，尚未控制行业、市值及流动性", "未完成费用及完整可交易性检验"],
        operator="high_price_reversal", params=params, preprocess=spec)
    fields = {**mk.fields_for("hfq"), "suspended": mk.suspended}
    print(f"计算{name}；{note}", flush=True)
    values = compute_factor(card, fields)
    if mask is not None:
        values = values.where(mask.reindex_like(values).fillna(False))
    if not values.notna().any().any():
        parser.error("因子全为缺失，不导入")
    verification = verify_research(values, fields, mask, mk, args.verify_run) if args.verify_run else None
    if verification:
        print("研究复核："+json.dumps(verification, ensure_ascii=False), flush=True)
    notes = ("来自价格切割动量实验的strict20高价态反转-H：高价5日的日收益取负均值，股票池在计算后过滤。"
             "默认保留原始评分，不去极值、不标准化、不做中性化。平台原生诊断使用收盘收益，研究使用次日开盘起收益，数值不能直接混比。")
    f, created = store.register_factor(
        name=name, hash_code=factor_hash(card, values), source="builtin", expression=card.formula,
        hypothesis=card.hypothesis, direction=card.direction, missing_policy=card.missing_policy,
        failure_modes=card.failure_modes, operator=card.operator, params=params, preprocess=spec,
        values=values, pool_id=pool_id, universe_note=note, code=inspect.getsource(factor), notes=notes)
    result = {"id": f.id, "created": created, "name": name, "url": f"/factors/{f.id}", "pool_id": pool_id,
              "n_valid_dates": int(values.notna().any(axis=1).sum()), "n_values": int(values.notna().sum().sum()),
              "values_digest": values_digest(values), "verification": verification,
              "code_sha256": sha(Path(inspect.getfile(factor)))}
    audit = Path(store.ROOT)/"data/store/factor_imports/high_price_reversal.json"
    audit.parent.mkdir(parents=True, exist_ok=True)
    audit.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
