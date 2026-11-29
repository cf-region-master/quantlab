"""普通反转、高价反转、高量反转之间的相关性；不使用未来收益。"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from quantlab.data.clean import MarketData
from quantlab.data.universe import resolve_pool
from quantlab.factors.high_price_reversal import factor as price_reversal
from quantlab.research.conditional_returns import mean_interval
from quantlab.research import reversal_correlations as analysis

NAMES = {"ordinary": "普通20日反转", "price_high": "高价日反转", "volume_high": "高成交量日反转"}
PAIRS = [("ordinary", "price_high"), ("ordinary", "volume_high"), ("price_high", "volume_high")]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plots(summary, daily, output):
    from plot_return_states import setup_font, save
    import matplotlib.pyplot as plt
    setup_font()
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 4.5))
    names = list(NAMES)
    for ax, metric, title in zip(axes, ("pearson", "spearman"), ("数值相关 Pearson", "排序相关 Spearman")):
        matrix = np.eye(3)
        for row in summary[summary.metric.eq(metric)].itertuples(index=False):
            i, j = names.index(row.factor_a), names.index(row.factor_b)
            matrix[i, j] = matrix[j, i] = row.mean
        ax.imshow(matrix, vmin=-1, vmax=1, cmap="RdBu_r")
        ax.set_xticks(range(3), [NAMES[n] for n in names], rotation=20, ha="right", fontsize=10)
        ax.set_yticks(range(3), [NAMES[n] for n in names], fontsize=10)
        ax.set_title(title, loc="left")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{matrix[i,j]:.3f}", ha="center", va="center", fontsize=13,
                        color="white" if abs(matrix[i,j]) > .6 else "#303b48")
    fig.suptitle("反转因子之间的相关性：同日同股票截面，逐日等权平均", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, .91))
    save(fig, output, "01_correlations")
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for (a, b), group in daily.groupby(["factor_a", "factor_b"], sort=False):
        ax.plot(group.date, group.spearman.rolling(63, min_periods=42).mean(), label=f"{NAMES[a]} / {NAMES[b]}")
    ax.axhline(0, color="#67727c", linewidth=.8)
    ax.set_ylabel("每日截面Spearman的63日滚动均值")
    ax.set_title("因子排序相似度随时间变化", loc="left")
    ax.grid(alpha=.15)
    ax.legend(frameon=False, fontsize=10)
    fig.tight_layout()
    save(fig, output, "02_rolling_similarity")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("输出目录须为空")
    source = json.loads((args.source_run/"manifest.json").read_text())
    for path, expected in source["input_sha256"].items():
        if sha(path) != expected:
            parser.error(f"冻结输入已变化：{path}")
    market = MarketData(source["clean_dir"])
    fields = {**market.fields_for("hfq"), "suspended": market.suspended}
    close = fields["close"]
    signals = {"ordinary": -(close/close.shift(20)-1), "price_high": price_reversal(fields),
               "volume_high": analysis.high_volume_reversal(fields)}
    pool, note = resolve_pool(market, source["pool"])
    if pool is None:
        pool = pd.DataFrame(True, index=market.dates, columns=market.codes)
    formed = pool.reindex(index=market.dates, columns=market.codes).fillna(False)
    daily, coverage = analysis.correlation_tables(signals, formed)
    if daily.empty:
        raise ValueError("没有足够的共同形成样本")
    calendar = market.dates[(market.dates >= daily.date.min()) & (market.dates <= daily.date.max())]
    summary = []
    for (a, b), part in daily.groupby(["factor_a", "factor_b"], sort=False):
        for metric in ("pearson", "spearman", "top_overlap_fraction", "top_jaccard"):
            series = part.set_index("date")[metric].reindex(calendar)
            summary.append({"factor_a": a, "factor_b": b, "metric": metric,
                            **mean_interval(series, samples=1000, block_days=41, seed=7),
                            "median": float(series.median()), "p10": float(series.quantile(.1)), "p90": float(series.quantile(.9))})
    summary = pd.DataFrame(summary)
    annual = daily.assign(year=daily.date.dt.year).groupby(["year", "factor_a", "factor_b"])[
        ["pearson", "spearman", "top_overlap_fraction", "top_jaccard"]].mean().reset_index()
    # 独立标量复算选定日期的三对相关，不调用矩阵相关函数。
    from scipy.stats import pearsonr, spearmanr
    audit = []
    for date in pd.DatetimeIndex(daily.date.unique())[::20]:
        available = formed.loc[date].copy()
        for values in signals.values():
            available &= np.isfinite(values.loc[date])
        for a, b in PAIRS:
            x, y = signals[a].loc[date, available], signals[b].loc[date, available]
            row = daily[daily.date.eq(date) & daily.factor_a.eq(a) & daily.factor_b.eq(b)].iloc[0]
            pe, se = abs(pearsonr(x, y).statistic-row.pearson), abs(spearmanr(x, y).statistic-row.spearman)
            if max(pe, se) > 1e-12:
                raise ValueError("独立相关性复算不一致")
            audit.append({"date": date, "factor_a": a, "factor_b": b, "pearson_error": pe, "spearman_error": se})
    args.output.mkdir(parents=True, exist_ok=True)
    for name, table in (("daily", daily), ("coverage", coverage), ("summary", summary), ("annual", annual),
                        ("independent_audit", pd.DataFrame(audit))):
        table.to_csv(args.output/f"{name}.csv", index=False)
    plots(summary, daily, args.output)
    sample = coverage[coverage.evaluated]
    lines = ["# 普通反转、价格切割反转、成交量切割反转的相关性", "",
             "只分析因子之间的相关性，不读取未来收益，不计算IC。",
             "普通反转=−(C/C.shift(20)−1)；高价反转=最高收盘价5日日收益负均值；高量反转=最高成交量5日日收益负均值。",
             "三者均为同股票内20日窗口；完整有效窗口，PIT三指数成分并集，共同样本形成后再比较。",
             f"样本：{daily.date.min().date()}—{daily.date.max().date()}，{sample.shape[0]}日，{int(sample.n_common.sum()):,}条共同观测。",
             "本次无未来标签，故使用行情末端所有已可计算因子的日期。", "",
             "![相关矩阵](01_correlations.png)", "",
             "| 因子A | 因子B | 指标 | 均值 | 95%区间 | 中位数 | 单日P10 | 单日P90 |",
             "|---|---|---|---:|---|---:|---:|---:|"]
    for row in summary.itertuples(index=False):
        lines.append(f"| {NAMES[row.factor_a]} | {NAMES[row.factor_b]} | {row.metric} | {row.mean:.5f} | [{row.ci_low:.5f},{row.ci_high:.5f}] | {row.median:.5f} | {row.p10:.5f} | {row.p90:.5f} |")
    lines += ["", "![滚动相似度](02_rolling_similarity.png)", "", "## 解释边界", "",
              "- Pearson衡量数值线性相似度；Spearman衡量选股排序相似度，均为逐日截面计算后日期等权平均。",
              "- Top10%重合比例=共同入选数量/每组入选数量；随机等规模选择的期望约10%，不是0。并列按股票代码稳定排序。",
              "- 95%区间为41日循环移动区块、1000次bootstrap、seed=7，保留完整交易日历间隔。",
              "- 高价代码过滤一字价格日，高量代码原定义不要求该过滤；本次统一取三个因子均可计算的共同集合。",
              "- 相关性低不等于预测增量、收益改善或组合风险下降；本次未作这些检验。",
              "- 三者共享历史收益及部分交易日，自然存在结构性相关；没有中性化或调整组合权重。", ""]
    (args.output/"report.md").write_text("\n".join(lines), encoding="utf-8")
    manifest = {"source_manifest_sha256": sha(args.source_run/"manifest.json"), "input_sha256": source["input_sha256"],
                "pool": source["pool"], "pool_note": note, "uses_future_return": False,
                "protocol": {"window": 20, "fraction": .25, "top_fraction": .1, "min_samples": 200,
                             "bootstrap_samples": 1000, "block_days": 41, "seed": 7},
                "code_sha256": {str(p): sha(p) for p in (Path(__file__), Path(analysis.__file__), Path(sys.modules[price_reversal.__module__].__file__))},
                "outputs": {p.name: sha(p) for p in args.output.iterdir() if p.is_file()}}
    (args.output/"manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary.to_string(index=False), flush=True)
    print(f"完成：{args.output/'report.md'}", flush=True)


if __name__ == "__main__":
    main()
