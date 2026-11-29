"""两类相对E分段函数：自由方向有限网格、按月选参、同一535日比较。"""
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
from quantlab.research import step_efficiency as step
from quantlab.research.conditional_returns import mean_interval, open_forward_return, path_features
from quantlab.research.relative_efficiency import evaluate_same_sample, form_relative_frame

METRICS = ("ic", "rank_ic", "conditional_ic", "conditional_rank_ic")
NAMES = {"plain_reversal": "普通反转", "continuous_q": "连续相对E", "gate_rolling": "分段门控",
         "additive_rolling": "分段加分", "joint_rolling": "训练期联合选择"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def describe(row):
    if row.candidate == "reversal":
        return "普通反转，不使用E"
    if row.candidate == "momentum":
        return "普通动量，不使用E"
    if row.family == "gate":
        return f"τ={row.tau:g}, w低={row.low:g}, w高={row.high:g}"
    return f"τ={row.tau:g}, M权重c={row.M_weight:g}, 分段权重d={row.step_weight:g}"


def plots(summary, choices, output):
    from plot_return_states import setup_font, save
    import matplotlib.pyplot as plt
    setup_font()
    methods = list(NAMES)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, metric, title in zip(axes, ("rank_ic", "conditional_rank_ic"), ("同样本整体RankIC", "共同箱内RankIC")):
        table = summary[summary.metric == metric].set_index("strategy").loc[methods]
        mean, lo, hi = (table[k].to_numpy() for k in ("mean", "ci_low", "ci_high"))
        ax.bar([NAMES[m] for m in methods], mean, color=["#98a6b4", "#c6ab7e", "#4d999b", "#c66b75", "#9c84ad"])
        ax.errorbar(range(len(methods)), mean, yerr=[mean-lo, hi-mean], fmt="none", color="#35414e", capsize=4)
        ax.axhline(0, color="#677480", linewidth=.8)
        ax.set_title(title, loc="left")
        ax.tick_params(axis="x", rotation=20, labelsize=9)
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
    fig.suptitle("相对E分段模型：自由方向搜索后的时间顺序回放", fontsize=16)
    fig.text(.5, -.035, "候选包含相反方向及零权重；只在训练窗口选参。误差线为95%区块bootstrap区间。\n"
             "同一股票、标签、评价日期；历史已看过，尚非最终独立样本外验证。", ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .03, 1, .94))
    save(fig, output, "01_performance")
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    for col, strategy in enumerate(("gate_rolling", "additive_rolling")):
        part = choices[choices.strategy == strategy]
        axes[0, col].step(part.date, part.tau, where="post", color="#20898b", label="箱内百分位阈值")
        axes[0, col].set_ylim(0, 1)
        axes[0, col].set_title(NAMES[strategy], loc="left")
        axes[0, col].set_ylabel("阈值τ；无E基线处留空")
        if strategy == "gate_rolling":
            values = [("low", "低组权重"), ("high", "高组权重")]
        else:
            values = [("M_weight", "-M/0.1权重c"), ("step_weight", "分段加分权重d")]
        for key, label in values:
            axes[1, col].step(part.date, part[key], where="post", label=label)
        axes[1, col].axhline(0, color="#677480", linewidth=.8)
        axes[1, col].set_ylabel("归一化权重")
        axes[1, col].legend(frameon=False, fontsize=9)
        axes[1, col].tick_params(axis="x", rotation=25)
    for ax in axes.flat:
        ax.grid(alpha=.15)
    fig.suptitle("训练选择的阈值和权重路径：不预设高组或低组更好", fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, .94))
    save(fig, output, "02_parameters")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controlled-run", type=Path, required=True)
    parser.add_argument("--reference-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("输出目录须为空")
    controlled = json.loads((args.controlled_run / "manifest.json").read_text(encoding="utf-8"))
    source = Path(controlled["source_run"])
    original = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    for path, expected in original["input_sha256"].items():
        if sha(path) != expected:
            parser.error(f"原始输入已变化：{path}")
    for folder in (source, args.controlled_run, args.reference_run):
        metadata = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        for name, expected in metadata["outputs"].items():
            if sha(folder / name) != expected:
                parser.error(f"来源校验失败：{folder/name}")
    config = original["config"]
    kwargs = {"samples": config["bootstrap_samples"], "block_days": config["block_days"], "seed": config["seed"]}
    market = MarketData(original["clean_dir"])
    f = path_features(market.price("close", "hfq"), market.volume, market.suspended, config["lookback"])
    y = open_forward_return(market.price("open", "hfq"), market.volume, market.suspended, config["horizon"])
    pool, _ = resolve_pool(market, original["pool"])
    if pool is None:
        pool = pd.DataFrame(True, index=market.dates, columns=market.codes)
    common = pool.reindex(index=market.dates, columns=market.codes).fillna(False)
    for key in ("momentum", "efficiency", "concentration"):
        common &= np.isfinite(f[key])
    dates = pd.DatetimeIndex(pd.read_csv(source / "coverage.csv", parse_dates=["date"]).date)
    candidates = step.candidate_grid()
    ids = candidates.candidate.tolist()
    frames = {}
    ic = pd.DataFrame(np.nan, index=dates, columns=ids)
    rank_ic = ic.copy()
    reference = pd.read_csv(args.reference_run / "daily.csv", parse_dates=["date"])
    ref_all = reference[(reference["sample"] == "full_conditional_cohort") & (reference.method == "plain_reversal")].set_index("date")
    print(f"[step] {len(candidates)} unique candidates; computing IC on frozen conditional cohort", flush=True)
    for i, date in enumerate(dates):
        members = common.columns[common.loc[date]]
        frame = form_relative_frame(f["momentum"].loc[date, members], f["efficiency"].loc[date, members])
        if frame.empty:
            continue
        frame["y"] = y.loc[date].reindex(frame.index)
        scores = step.score_matrix(frame, candidates)
        a, b = step.batch_ic(scores, frame.y.to_numpy())
        if date not in ref_all.index or len(frame) != ref_all.at[date, "n_formed"]:
            raise ValueError(f"与上一轮条件样本不一致：{date}")
        if not np.isclose(b[ids.index("reversal")], ref_all.at[date, "rank_ic"], atol=1e-12):
            raise ValueError("基线IC无法复现")
        ic.loc[date] = a
        rank_ic.loc[date] = b
        frames[i] = frame
        if i % 100 == 0:
            print(f"[step] prepared {i+1}/{len(dates)} dates", flush=True)
    if {dates[i] for i in frames} != set(ref_all.index):
        raise ValueError("条件形成日与上一轮不同")
    selected, choices = step.select_parameters(rank_ic, candidates, horizon=config["horizon"])
    info = candidates.set_index("candidate")
    choices = choices.merge(candidates, on="candidate", how="left", validate="many_to_one")
    daily, conditional, selected_rows = [], [], []
    for i, date in enumerate(dates):
        if i not in frames or selected.loc[date].isna().any():
            continue
        frame = frames[i]
        parameters = selected.loc[date]
        unique = list(dict.fromkeys(parameters.tolist()))
        block = step.score_matrix(frame, info.loc[unique].reset_index())
        lookup = {c: block[j] for j, c in enumerate(unique)}
        scores = {"plain_reversal": -frame.M.to_numpy(), "continuous_q": frame.relative_E.to_numpy(),
                  **{name: lookup[c] for name, c in parameters.items()}}
        rows, boxes = evaluate_same_sample(frame, frame.y.to_numpy(), scores)
        daily.extend({"date": date, **r} for r in rows)
        conditional.extend({"date": date, **r} for r in boxes)
        selected_rows.append({"date": date, **parameters.to_dict()})
    daily = pd.DataFrame(daily).rename(columns={"method": "strategy"})
    if daily.empty:
        raise ValueError("没有足够的训练或评价数据")
    ref_eval = reference[reference["sample"] == "rolling_shared"]
    if set(daily.date.unique()) != set(ref_eval.date.unique()):
        raise ValueError("与上一轮535日评价区间不同；停止避免错配比较")
    for strategy, method in (("plain_reversal", "plain_reversal"), ("continuous_q", "relative_E_only")):
        a = daily[daily.strategy == strategy].set_index("date")
        b = ref_eval[ref_eval.method == method].set_index("date").reindex(a.index)
        if not np.allclose(a[["ic", "rank_ic"]], b[["ic", "rank_ic"]], atol=1e-12) or not a.n_valid.equals(b.n_valid):
            raise ValueError("上一轮基线样本或整体IC不一致")
    evaluation_calendar = dates[(dates >= daily.date.min()) & (dates <= daily.date.max())]
    summary, contrasts = [], []
    for strategy, part in daily.groupby("strategy"):
        for metric in METRICS:
            summary.append({"strategy": strategy, "metric": metric,
                            **mean_interval(part.set_index("date")[metric].reindex(evaluation_calendar), **kwargs)})
    for metric in METRICS:
        table = daily.pivot(index="date", columns="strategy", values=metric).reindex(evaluation_calendar)
        for candidate in ("gate_rolling", "additive_rolling", "joint_rolling"):
            for baseline in ("plain_reversal", "continuous_q"):
                contrasts.append({"candidate": candidate, "baseline": baseline, "metric": metric,
                                  **mean_interval(table[candidate]-table[baseline], **kwargs)})
        contrasts.append({"candidate": "additive_rolling", "baseline": "gate_rolling", "metric": metric,
                          **mean_interval(table.additive_rolling-table.gate_rolling, **kwargs)})
    summary, contrasts = pd.DataFrame(summary), pd.DataFrame(contrasts)
    full_scan = candidates.copy()
    full_scan["mean_ic"] = ic.mean().reindex(ids).to_numpy()
    full_scan["mean_rank_ic"] = rank_ic.mean().reindex(ids).to_numpy()
    full_scan["n_days"] = rank_ic.count().reindex(ids).to_numpy()
    args.output.mkdir(parents=True, exist_ok=True)
    pd.concat({"ic": ic, "rank_ic": rank_ic}, names=["metric", "date"]).to_parquet(args.output / "grid_daily.parquet")
    frequency = choices[choices.action == "fit"].groupby(["strategy", "candidate"]).size().rename("n_refits").reset_index().merge(candidates, on="candidate")
    annual = daily.assign(year=daily.date.dt.year).groupby(["year", "strategy"])[list(METRICS)].mean().reset_index()
    for name, table in (("candidates", candidates), ("full_scan", full_scan), ("choices", choices),
                        ("daily", daily), ("conditional_daily", pd.DataFrame(conditional)),
                        ("summary", summary), ("contrasts", contrasts),
                        ("frequency", frequency), ("annual", annual), ("selected", pd.DataFrame(selected_rows))):
        table.to_csv(args.output / f"{name}.csv", index=False)
    plots(summary, choices, args.output)
    lines = ["# 相对E的分段门控与分段加分", "",
             "p=q+0.5为同一天、同方向、同收益幅度箱内的E百分位。阈值由形成日信息计算。",
             "门控：S=-M[w低+(w高-w低)I(p>τ)]。权重允许正、负、零，不预设高组更好。",
             "加分：S=c(-M/0.1)+d gτ(p)，g为I(p>τ)在形成日箱内去均值。c,d均允许任意方向及零。",
             "M/0.1按10个百分点缩放；加分参数不能与未经缩放M的λ直接混读。共同正倍数不影响IC，已去重。",
             f"预设阈值{list(step.THRESHOLDS)}，{len(candidates)}个唯一候选；门控/加分各含112个（共享2个无E基线）。",
             "训练窗口252交易日、至少180有效形成日、6日标签隔离，按月选平均有符号RankIC最高者。",
             "联合选择也只看训练期，在两个家族中共同选参。未根据评价期改网格、改方向或重新设权重。",
             f"共同评价：{daily.date.min().date()}—{daily.date.max().date()}，{daily.date.nunique()}个形成日；与上一轮样本和整体IC完全核对。", "",
             "![后续回放](01_performance.png)", "",
             "| 方法 | 指标 | 均值 | 95%下限 | 95%上限 | 天数 |", "|---|---|---:|---:|---:|---:|"]
    for row in summary.to_dict("records"):
        lines.append(f"| {NAMES[row['strategy']]} | {row['metric']} | {row['mean']:.5f} | {row['ci_low']:.5f} | {row['ci_high']:.5f} | {row['n_days']} |")
    lines += ["", "## 配对RankIC增量", ""]
    for row in contrasts[contrasts.metric == "rank_ic"].to_dict("records"):
        lines.append(f"- {NAMES[row['candidate']]}减{NAMES[row['baseline']]}：{row['mean']:.5f}，95%区间[{row['ci_low']:.5f},{row['ci_high']:.5f}]。")
    lines += ["", "![参数路径](02_parameters.png)", "", "## 全历史描述性最大值（不作为验证）", ""]
    for family in ("gate", "additive"):
        best = full_scan[full_scan.family.isin(["shared", family])].sort_values("mean_rank_ic", ascending=False).iloc[0]
        lines.append(f"- {family}：{describe(best)}，全历史平均RankIC={best.mean_rank_ic:.5f}。")
    lines += ["", "## 滚动训练参数频率", ""]
    for strategy, part in frequency.groupby("strategy"):
        lines.append(f"- {NAMES[strategy]}，共{part.n_refits.sum()}次成功更新：")
        for row in part.sort_values("n_refits", ascending=False).head(8).itertuples(index=False):
            lines.append(f"  - {describe(row)}：{row.n_refits}次。")
    lines += ["", "## 限制", "",
              "- 样本完全沿用同一条件实验，不覆盖缺少共同支持的市场日期。箱内IC仅用本次所有评分共同有变动的箱。",
              "- 222候选增加参数选择不确定性；训练最高IC和全样本最大值均不能当作后续预测证据。没有进行网格外全局优化。",
              "- 时间顺序选参严格只读成熟标签，但历史已看过；尚需未见新数据验证。区间未作多重比较校正。",
              "- 区块bootstrap对已实现的选择路径作条件推断，未在每条bootstrap路径中重训。",
              "- 阶跃会引入并列分数及阈值附近跳变；本次未检验调仓成本、完整退市退出或交易可行性。",
              "- 相对E可能包含波动率、流动性、市值和行业信息，未据此作因果解释。", ""]
    (args.output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    manifest = {"source_manifest_sha256": sha(source / "manifest.json"),
                "reference_manifest_sha256": sha(args.reference_run / "manifest.json"),
                "thresholds": step.THRESHOLDS, "n_unique_candidates": len(candidates),
                "protocol": {"train_days": 252, "min_train_days": 180, "horizon": config["horizon"],
                             "objective": "mean_train_rank_ic", "baseline_scale": .1},
                "code_sha256": {str(p): sha(p) for p in (Path(__file__), Path(step.__file__))},
                "outputs": {p.name: sha(p) for p in args.output.iterdir() if p.is_file()}}
    (args.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary[summary.metric.isin(["rank_ic", "conditional_rank_ic"])].to_string(index=False))
    print(f"[step] 完成：{args.output / 'report.md'}")


if __name__ == "__main__":
    main()
