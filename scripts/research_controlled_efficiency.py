"""控制过去收益幅度后的趋势效率研究；沿用已完成实验的数据、标签和区块推断。"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from quantlab.data.clean import MarketData
from quantlab.data.universe import resolve_pool
from quantlab.research import controlled_efficiency as control
from quantlab.research.conditional_returns import mean_interval, open_forward_return, path_features


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summarize(daily, regression, dates, config):
    kwargs = {"samples": config["bootstrap_samples"], "block_days": config["block_days"], "seed": config["seed"]}
    summaries, contrasts, regressions = [], [], []
    for (method, state), part in daily.groupby(["method", "state"]):
        summaries.append({"method": method, "state": state,
                          "past_return_gap": part.past_return_gap.mean(), "mean_E": part.mean_E.mean(),
                          **mean_interval(part.set_index("date").reversal_spread.reindex(dates), **kwargs)})
    for method, part in daily.groupby("method"):
        table = part.pivot(index="date", columns="state", values="reversal_spread").reindex(dates)
        contrasts.append({"method": method, **mean_interval(table.high - table.low, **kwargs)})
    for model, part in regression.groupby("model"):
        regressions.append({"model": model, "n_failed_days": int(part.status.ne("ok").sum()),
                            **mean_interval(part.set_index("date").interaction.reindex(dates), **kwargs)})
    return pd.DataFrame(summaries), pd.DataFrame(contrasts), pd.DataFrame(regressions)


def make_figures(daily, summary, contrasts, regression_summary, output):
    from plot_return_states import setup_font, save, COLORS, STATES, LABELS
    import matplotlib.pyplot as plt

    setup_font()
    methods = [("raw_same_support", "支持样本内：直接按E分组"),
               ("magnitude_controlled", "方向×幅度窄箱内：按E分组")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.9))
    x = np.arange(3)
    for i, (method, label) in enumerate(methods):
        table = summary[summary.method == method].set_index("state").loc[STATES]
        axes[0].bar(x+(i-.5)*.35, table.past_return_gap*100, width=.33,
                    color=["#7b8997", "#20898b"][i], label=label)
    axes[0].set_xticks(x, LABELS)
    axes[0].set_ylabel("赢家−输家过去20日收益差（百分点）")
    axes[0].set_title("先检查收益幅度是否更平衡", loc="left")
    axes[0].legend(frameon=False, fontsize=8)
    for i, (method, label) in enumerate(methods):
        table = summary[summary.method == method].set_index("state").loc[STATES]
        mean, lo, hi = (table[c].to_numpy()*10000 for c in ("mean", "ci_low", "ci_high"))
        axes[1].bar(x+(i-.5)*.35, mean, width=.33, color=["#7b8997", "#20898b"][i], label=label)
        axes[1].errorbar(x+(i-.5)*.35, mean, yerr=[mean-lo, hi-mean], fmt="none", color="#35414e", capsize=3)
    axes[1].set_xticks(x, LABELS)
    axes[1].set_ylabel("反转价差：输家−赢家（bp / 5日）")
    axes[1].set_title("再比较反转价差", loc="left")
    axes[1].axhline(0, color="#576573", linewidth=.8)
    for ax in axes:
        ax.set_xlabel("趋势效率：低 / 中 / 高")
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
    fig.suptitle("控制过去收益幅度后的趋势效率实验", fontsize=16)
    fig.text(.5, -.03, "箱内高低E为条件分组；等权幅度箱，分组定义与原全市场E分组不同。\n"
             "收益为重叠5日标签、未扣费，误差线为95%区块bootstrap区间。", ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .03, 1, .93))
    save(fig, output, "01_control_comparison")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for ax, table, names, title in (
        (axes[0], contrasts.set_index("method"), [x[0] for x in methods], "高E−低E的反转价差增量"),
        (axes[1], regression_summary.set_index("model"), ["linear", "magnitude_controlled"], "M×E交互系数")
    ):
        for i, name in enumerate(names):
            row = table.loc[name]
            mean, lo, hi = (row[c]*10000 for c in ("mean", "ci_low", "ci_high"))
            ax.plot([lo, hi], [i, i], color=COLORS[i*2], linewidth=3)
            ax.plot(mean, i, "o", color=COLORS[i*2])
        ax.axvline(0, color="#63717f", linestyle="--")
        ax.set_yticks([0, 1], ["未控制", "幅度控制"])
        ax.set_ylim(-.6, 1.6)
        ax.set_title(title, loc="left")
        ax.grid(axis="x", alpha=.15)
    axes[0].set_xlabel("bp / 5日；正值表示高E反转更强")
    axes[1].set_xlabel("bp；E增加0.1时，M增加10个百分点的额外收益")
    fig.text(.5, -.015, "交互系数为负，才支持E越高、反转斜率越负；区间跨零表示证据不足。", ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .05, 1, 1))
    save(fig, output, "02_paired_and_interaction")
    annual = daily.copy()
    annual["year"] = annual.date.dt.year
    annual = annual.groupby(["method", "year", "state"]).reversal_spread.mean().unstack("state")
    annual["high_minus_low"] = annual.high - annual.low
    annual.to_csv(output / "annual.csv")


def write_report(output, summary, contrasts, regression, coverage, config):
    def fmt(value, scale=1.):
        return "—" if pd.isna(value) else f"{value*scale:.3f}"
    lines = ["# 控制过去收益幅度后的趋势效率实验", "",
             "在已看过的2022—2025样本上做探索性控制，不是独立样本外检验。", "",
             f"每日按|M|分{config['magnitude_bins']}箱，再分过去上涨/下跌；每个方向×幅度箱至少{config['min_cell']}只。",
             "在每个箱内按E重新分低/中/高；分别计算输家端、赢家端未来5日均值，差值在共同有效幅度箱等权平均。",
             "箱内高E不等于上一轮全市场高E；控制为窄箱近似，不是精确匹配。", "",
             "![幅度与反转价差](01_control_comparison.png)", "",
             "| 方法 | E组 | 过去赢家−输家差(百分点) | 反转价差(bp) | 95%下限 | 95%上限 | 天数 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for row in summary.to_dict("records"):
        lines.append(f"| {row['method']} | {row['state']} | {fmt(row['past_return_gap'],100)} | "
                     f"{fmt(row['mean'],10000)} | {fmt(row['ci_low'],10000)} | {fmt(row['ci_high'],10000)} | {row['n_days']} |")
    lines += ["", "![配对增量和交互回归](02_paired_and_interaction.png)", "",
              "## 高E减低E的反转价差", ""]
    for row in contrasts.to_dict("records"):
        lines.append(f"- {row['method']}：{fmt(row['mean'],10000)}bp，95%区间[{fmt(row['ci_low'],10000)}, {fmt(row['ci_high'],10000)}]bp。")
    lines += ["", "## 交互回归", "",
              "线性模型：y=alpha+b*m+gamma*e+delta*m*e。m=M/0.1，e=(E−当日支持样本均值)/0.1。",
              "控制模型：方向×幅度箱固定效应+b*m+gamma*e+delta*m*e+c*|m|+d*m*|m|。",
              "通过箱内去均值吸收固定效应，两模型每天使用相同有效股票；没有将E主效应遗漏。",
              "delta×10000表示E增加0.1时，过去收益增加10个百分点带来的额外5日收益(bp)。负值支持更强反转斜率。", ""]
    for row in regression.to_dict("records"):
        lines.append(f"- {row['model']}：{fmt(row['mean'],10000)}bp，95%区间[{fmt(row['ci_low'],10000)}, {fmt(row['ci_high'],10000)}]bp；有效{row['n_days']}天，失败{row['n_failed_days']}天。")
    lines += ["", "## 覆盖与限制", "",
              f"- 支持股票比例的逐日均值：{coverage.support_fraction.mean():.2%}；共同标签有效箱数均值：{coverage.n_valid_bins.mean():.2f}。",
              "- 分箱、方向、E分组只用形成日数据；未来标签缺失不重切任何箱内E组。",
              "- 每个箱须同时拥有两方向及三状态的可用标签；三个状态使用同一箱集合和同一箱权重。",
              "- 原始对照的E分组使用当日支持样本；比较只保留控制价差也可计算的日期，不直接混用上一轮全样本均值。",
              "- 标签有效性门槛会影响统计样本，不是实时可执行的选股规则；保留cells.csv及coverage.csv供审计。",
              "- 窄箱可能残留幅度不平衡，past_return_gap和各方向mean_abs_M用于检查。",
              "- 回归仅控制收益幅度，未控制行业、市值、流动性和波动率；E还与总绝对日波动有结构联系。",
              "- 区间使用原实验的循环移动区块bootstrap；未校正多重比较，不能解释为因果证据。",
              "- 收益标签重叠、不年化、未扣费，也未验证完整的退市退出或卖空可行性。", ""]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--magnitude-bins", type=int, default=10)
    parser.add_argument("--min-common-bins", type=int, default=5)
    args = parser.parse_args(argv)
    try:
        if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
            raise ValueError("输出目录须为空")
        metadata = json.loads((args.source_run / "manifest.json").read_text(encoding="utf-8"))
        for path, expected in metadata["input_sha256"].items():
            if sha(path) != expected:
                raise ValueError(f"原实验输入已变化：{path}")
        cfg = control.ControlConfig(magnitude_bins=args.magnitude_bins, min_common_bins=args.min_common_bins)
        market = MarketData(metadata["clean_dir"])
        old = metadata["config"]
        f = path_features(market.price("close", "hfq"), market.volume, market.suspended, old["lookback"])
        y = open_forward_return(market.price("open", "hfq"), market.volume, market.suspended, old["horizon"])
        pool, _ = resolve_pool(market, metadata["pool"])
        if pool is None:
            pool = pd.DataFrame(True, index=market.dates, columns=market.codes)
        pool = pool.reindex(index=market.dates, columns=market.codes).fillna(False)
        common = pool & np.isfinite(f["momentum"]) & np.isfinite(f["efficiency"]) & np.isfinite(f["concentration"])
        source_coverage = pd.read_csv(args.source_run / "coverage.csv", parse_dates=["date"])
        dates = pd.DatetimeIndex(source_coverage.date)
        daily, matched, cells, regressions, coverage = [], [], [], [], []
        for index, date in enumerate(dates):
            members = common.columns[common.loc[date]]
            if len(members) < cfg.min_regression:
                continue
            result = control.controlled_day(f["momentum"].loc[date, members],
                                            f["efficiency"].loc[date, members], y.loc[date, members], cfg)
            daily.extend({"date": date, **r} for r in result["daily"])
            matched.extend({"date": date, **r} for r in result["matched"])
            cells.extend({"date": date, **r} for r in result["cells"].to_dict("records"))
            regressions.extend({"date": date, **r} for r in result["regressions"])
            coverage.append({"date": date, **result["coverage"]})
            if index % 100 == 0:
                print(f"[control] {index+1}/{len(dates)} dates", flush=True)
        if not daily:
            raise ValueError("没有满足共同支持和标签门槛的样本")
        frames = {"daily": pd.DataFrame(daily), "matched_bins": pd.DataFrame(matched),
                  "cells": pd.DataFrame(cells), "regression_daily": pd.DataFrame(regressions),
                  "coverage": pd.DataFrame(coverage)}
        summary, contrasts, regression = summarize(frames["daily"], frames["regression_daily"], dates, old)
        args.output.mkdir(parents=True, exist_ok=True)
        frames.update({"summary": summary, "contrasts": contrasts, "regression_summary": regression})
        for name, frame in frames.items():
            frame.to_csv(args.output / f"{name}.csv", index=False)
        make_figures(frames["daily"], summary, contrasts, regression, args.output)
        write_report(args.output, summary, contrasts, regression, frames["coverage"], asdict(cfg))
        manifest = {"source_manifest_sha256": sha(args.source_run / "manifest.json"),
                    "source_run": str(args.source_run.resolve()), "control_config": asdict(cfg),
                    "original_config": old,
                    "code_sha256": {str(p): sha(p) for p in (Path(__file__), Path(control.__file__))},
                    "outputs": {p.name: sha(p) for p in args.output.iterdir() if p.is_file()}}
        (args.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    except (ValueError, FileNotFoundError) as exc:
        print(f"[control] 无法运行：{exc}", file=sys.stderr)
        return 2
    print(f"[control] 完成：{args.output / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
