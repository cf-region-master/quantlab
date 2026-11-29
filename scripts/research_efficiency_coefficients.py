"""研究(-a+bE)M的可识别比例k=b/a，固定a=1，滚动252日按月选k。"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from quantlab.data.clean import MarketData
from quantlab.data.universe import resolve_pool
from quantlab.research import coefficient_search as search
from quantlab.research.conditional_returns import mean_interval, open_forward_return, path_features


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plots(grid_summary, choices, summary, output):
    from plot_return_states import setup_font, save
    import matplotlib.pyplot as plt

    setup_font()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, metric, title in zip(axes, ("ic", "rank_ic"), ("Pearson IC", "RankIC")):
        part = grid_summary[grid_summary.metric == metric].sort_values("k")
        ax.plot(part.k, part["mean"], "o-", color="#20898b")
        ax.fill_between(part.k, part.ci_low, part.ci_high, color="#20898b", alpha=.15)
        ax.axvline(0, color="#637180", linestyle="--", linewidth=1)
        ax.axhline(0, color="#637180", linewidth=.8)
        ax.set_title(title, loc="left")
        ax.set_xlabel("k=b/a；a固定为1")
        ax.grid(alpha=.15)
    fig.suptitle("全历史系数曲线：描述性扫描，不作为选参后的验证结果", fontsize=15)
    fig.text(.5, -.02, "预设14个候选；阴影为点态95%区块区间，未校正参数搜索。", ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .03, 1, .94))
    save(fig, output, "01_grid_curve")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    axes[0].step(choices.date, choices.k, where="post", color="#20898b")
    axes[0].scatter(choices.date, choices.k, color="#20898b", s=13)
    axes[0].axhline(0, color="#637180", linestyle="--", linewidth=1)
    axes[0].set_title("滚动训练后，每月实际选择的k", loc="left")
    axes[0].set_ylabel("k")
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].grid(alpha=.15)
    labels = {"baseline_k0": "普通反转", "fixed_k1": "固定k=1", "frozen_first": "首次选参后固定", "walk_forward": "滚动选参"}
    part = summary[summary.metric == "rank_ic"].set_index("strategy").loc[list(labels)]
    m, lo, hi = (part[col].to_numpy() for col in ("mean", "ci_low", "ci_high"))
    axes[1].bar(list(labels.values()), m, color=["#8b99a7", "#d4ae73", "#a58aaf", "#20898b"])
    axes[1].errorbar(range(4), m, yerr=[m-lo, hi-m], fmt="none", color="#35414c", capsize=4)
    axes[1].axhline(0, color="#637180", linewidth=.8)
    axes[1].set_title("相同后续区间的平均RankIC", loc="left")
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].grid(axis="y", alpha=.15)
    axes[1].set_axisbelow(True)
    fig.suptitle("按时间顺序回放：252日训练、6日隔离、按月更新", fontsize=15)
    fig.text(.5, -.06, "历史已看过；时间顺序回放不等于最终独立样本外验证。收益标签重叠，未计交易成本。", ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .03, 1, .94))
    save(fig, output, "02_walk_forward")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-days", type=int, default=252)
    args = parser.parse_args()
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("输出目录必须为空")
    metadata = json.loads((args.source_run / "manifest.json").read_text(encoding="utf-8"))
    for path, expected in metadata["input_sha256"].items():
        if sha(path) != expected:
            parser.error(f"原始输入已变化：{path}")
    for name, expected in metadata["outputs"].items():
        if sha(args.source_run / name) != expected:
            parser.error(f"原始产物已变化：{name}")
    config = metadata["config"]
    cfg = {"samples": config["bootstrap_samples"], "block_days": config["block_days"], "seed": config["seed"]}
    market = MarketData(metadata["clean_dir"])
    features = path_features(market.price("close", "hfq"), market.volume, market.suspended, config["lookback"])
    y = open_forward_return(market.price("open", "hfq"), market.volume, market.suspended, config["horizon"])
    pool, _ = resolve_pool(market, metadata["pool"])
    if pool is None:
        pool = pd.DataFrame(True, index=market.dates, columns=market.codes)
    pool = pool.reindex(index=market.dates, columns=market.codes).fillna(False)
    common = pool & np.isfinite(features["momentum"]) & np.isfinite(features["efficiency"]) & np.isfinite(features["concentration"])
    dates = pd.DatetimeIndex(pd.read_csv(args.source_run / "coverage.csv", parse_dates=["date"]).date)
    m, e = (features[key].where(common).reindex(dates) for key in ("momentum", "efficiency"))
    print(f"[coefficients] evaluating {len(search.DEFAULT_K)} preset k values", flush=True)
    grid = search.grid_metrics(m, e, y.reindex(dates), min_samples=config["min_samples"],
                               min_coverage=config["min_coverage"])
    grid_stats = []
    for k, part in grid.groupby("k"):
        for metric in ("ic", "rank_ic"):
            grid_stats.append({"k": k, "metric": metric, "switch_E": 1/k if k > 0 else np.nan,
                               **mean_interval(part.set_index("date")[metric].reindex(dates), **cfg)})
    grid_summary = pd.DataFrame(grid_stats)
    ic = grid.pivot(index="date", columns="k", values="ic").reindex(dates)
    rank = grid.pivot(index="date", columns="k", values="rank_ic").reindex(dates)
    selected, choices = search.select_walk_forward(rank, horizon=config["horizon"], train_days=args.train_days)
    if choices.empty:
        raise ValueError("没有足够历史训练窗口，不能进行滚动系数验证")
    first_k = float(choices.iloc[0].k)
    eval_dates = selected.index[selected.notna()]
    daily = []
    for date in eval_dates:
        k = float(selected.loc[date])
        for strategy, value in (("baseline_k0", 0.), ("fixed_k1", 1.),
                                ("frozen_first", first_k), ("walk_forward", k)):
            n = int(common.loc[date].sum())
            share = int(((-1+value*e.loc[date]) > 0).sum()) / n if n else np.nan
            daily.append({"date": date, "strategy": strategy, "k": value,
                          "ic": ic.at[date, value], "rank_ic": rank.at[date, value],
                          "momentum_share": share})
    daily = pd.DataFrame(daily)
    summaries, contrasts = [], []
    for strategy, part in daily.groupby("strategy"):
        for metric in ("ic", "rank_ic"):
            series = part.set_index("date")[metric].reindex(eval_dates)
            summaries.append({"strategy": strategy, "metric": metric, **mean_interval(series, **cfg)})
    for metric in ("ic", "rank_ic"):
        table = daily.pivot(index="date", columns="strategy", values=metric).reindex(eval_dates)
        for strategy in ("fixed_k1", "frozen_first", "walk_forward"):
            contrasts.append({"strategy": strategy, "metric": metric,
                              **mean_interval(table[strategy]-table.baseline_k0, **cfg)})
    summary, contrasts = pd.DataFrame(summaries), pd.DataFrame(contrasts)
    args.output.mkdir(parents=True, exist_ok=True)
    frequency = choices.groupby("k").size().rename("n_refits").reset_index()
    daily["year"] = daily.date.dt.year
    annual = daily.groupby(["year", "strategy"])[["ic", "rank_ic"]].mean().reset_index()
    for name, frame in (("grid_daily", grid), ("grid_summary", grid_summary), ("choices", choices),
                        ("daily", daily), ("summary", summary), ("contrasts", contrasts),
                        ("coefficient_frequency", frequency), ("annual", annual)):
        frame.to_csv(args.output / f"{name}.csv", index=False)
    plots(grid_summary, choices, summary, args.output)
    best = grid_summary[grid_summary.metric == "rank_ic"].sort_values("mean", ascending=False).iloc[0]
    lines = ["# (-a+bE)M系数研究", "",
             "在a>0的反转底座约定下，IC只识别k=b/a；固定a=1，研究(-1+kE)M。绝对预测收益系数不由IC校准。", "",
             f"预设网格：{list(search.DEFAULT_K)}。负k作为方向对照，0是普通反转，1是固定衰减。",
             f"全历史RankIC最高候选k={best.k:g}，均值{best['mean']:.5f}；这是看过全历史后的描述性最大值，不能作为验证收益。", "",
             "![参数扫描](01_grid_curve.png)", "",
             f"每次过去{args.train_days}个完整有效形成日，按月更新；训练最后标签结束于形成日前一交易日。",
             "选择训练平均有符号RankIC最高的k；同分优先|k|小者。数据不足不选参，不用未来回填。",
             f"后续回放区间：{eval_dates.min().date()}—{eval_dates.max().date()}，共{len(eval_dates)}个形成日，{len(choices)}次选参。",
             f"首个窗口选k={first_k:g}。固定首窗参数与滚动参数均按相同区间比较。", "",
             "![滚动选参](02_walk_forward.png)", "",
             "| 方法 | 指标 | 均值 | 95%下限 | 95%上限 | 天数 |", "|---|---|---:|---:|---:|---:|"]
    for row in summaries:
        lines.append(f"| {row['strategy']} | {row['metric']} | {row['mean']:.5f} | {row['ci_low']:.5f} | {row['ci_high']:.5f} | {row['n_days']} |")
    lines += ["", "## 相对普通反转的配对增量", ""]
    for row in contrasts.to_dict("records"):
        lines.append(f"- {row['strategy']} / {row['metric']}：{row['mean']:.5f}，区间[{row['ci_low']:.5f}, {row['ci_high']:.5f}]。")
    lines += ["", "## 系数稳定性", ""]
    for row in frequency.to_dict("records"):
        lines.append(f"- k={row['k']:g}：{row['n_refits']}次更新。")
    changed = int(choices.k.ne(choices.k.shift()).iloc[1:].sum())
    momentum = daily[daily.strategy == "walk_forward"].momentum_share.mean()
    lines += [f"- 相邻更新实际换k次数：{changed}；落在网格边界的更新：{int(choices.boundary.sum())}次。",
              f"- 滚动策略平均动量方向股票比例：{momentum:.2%}。", "",
              "## 限制", "",
              "- 选参严格只读过去，但本研究设计是在已经看过2022—2025历史结果后提出，属于时间顺序回放，仍需全新数据确认。",
              "- 网格参数和训练长度固定，未根据后续区间改网格、挑窗口或翻转符号。边界最优不代表全局最优。",
              "- 单点网格区间未校正参数搜索；评估区间区块bootstrap对已实现的系数路径做条件推断，未重复估计整条选参流程。",
              "- k>0时E>1/k才转向动量；k<=0时仍为反转。a,b的共同正倍数对IC没有影响，不能从本实验分别识别绝对a,b。",
              "- 高低E与M幅度相关；此处直接检验可用评分，不将它解释为控制其他特征后的因果系数。",
              "- 保留原股票池与标签门槛，无中性化、未计费用、未验证完整交易约束，IC不等于可实现收益。", ""]
    (args.output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    manifest = {"created_at": datetime.now(timezone.utc).isoformat(),
                "source_manifest_sha256": sha(args.source_run / "manifest.json"),
                "train_days": args.train_days, "purge_days": config["horizon"]+1,
                "objective": "mean_train_rank_ic", "ks": search.DEFAULT_K,
                "code_sha256": {str(p): sha(p) for p in (Path(__file__), Path(search.__file__))},
                "outputs": {p.name: sha(p) for p in args.output.iterdir() if p.is_file()}}
    (args.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))
    print(f"[coefficients] 完成：{args.output / 'report.md'}")


if __name__ == "__main__":
    main()
