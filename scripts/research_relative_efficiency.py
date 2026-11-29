"""箱内相对E的增量预测：同条件分组、同样本全体/箱内IC、成熟标签滚动模型。"""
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
from quantlab.research import relative_efficiency as relative
from quantlab.research.conditional_returns import mean_interval, open_forward_return, path_features

METRICS = ("ic", "rank_ic", "conditional_ic", "conditional_rank_ic")
LABELS = {"plain_reversal": "普通反转", "relative_E_only": "箱内相对E", "signed_relative_E": "方向×箱内相对E",
          "M_model": "M模型", "M_plus_relative_E": "M模型+相对E", "M_plus_E_interaction": "M模型+相对E+交互"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summaries(daily, dates, config):
    args = {"samples": config["bootstrap_samples"], "block_days": config["block_days"], "seed": config["seed"]}
    rows, contrasts = [], []
    for (sample, method), part in daily.groupby(["sample", "method"]):
        bounds = daily[daily["sample"] == sample].date
        calendar = dates if sample == "full_conditional_cohort" else dates[
            (dates >= bounds.min()) & (dates <= bounds.max())]
        for metric in METRICS:
            rows.append({"sample": sample, "method": method, "metric": metric,
                         **mean_interval(part.set_index("date")[metric].reindex(calendar), **args)})
    evaluation = daily[daily["sample"] == "rolling_shared"]
    for metric in METRICS:
        table = evaluation.pivot(index="date", columns="method", values=metric)
        # 留下不满足条件的日期间隔，避免压缩时间序列。
        calendar = dates[(dates >= table.index.min()) & (dates <= table.index.max())]
        table = table.reindex(calendar)
        for a, b in (("M_plus_relative_E", "M_model"), ("M_plus_E_interaction", "M_model"),
                     ("M_plus_E_interaction", "M_plus_relative_E"), ("M_plus_E_interaction", "plain_reversal")):
            contrasts.append({"candidate": a, "baseline": b, "metric": metric,
                              **mean_interval(table[a]-table[b], **args)})
    return pd.DataFrame(rows), pd.DataFrame(contrasts)


def make_plots(summary, contrasts, groups, output):
    from plot_return_states import setup_font, save
    import matplotlib.pyplot as plt
    setup_font()
    order = ["plain_reversal", "signed_relative_E", "M_model", "M_plus_relative_E", "M_plus_E_interaction"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, metric, title in zip(axes, ("rank_ic", "conditional_rank_ic"), ("相同股票样本：整体RankIC", "同一方向×幅度箱：平均箱内RankIC")):
        part = summary[(summary["sample"] == "rolling_shared") & (summary.metric == metric)].set_index("method").loc[order]
        mean, lo, hi = (part[col].to_numpy() for col in ("mean", "ci_low", "ci_high"))
        ax.bar([LABELS[k] for k in order], mean, color=["#9aa7b3", "#c6ac81", "#a59aaa", "#54a4a1", "#20898b"])
        ax.errorbar(range(len(order)), mean, yerr=[mean-lo, hi-mean], color="#35414e", fmt="none", capsize=4)
        ax.axhline(0, color="#63717e", linewidth=.8)
        ax.set_title(title, loc="left")
        ax.tick_params(axis="x", rotation=25, labelsize=9)
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
    fig.suptitle("箱内相对E：局部关系能否转化为增量预测", fontsize=16)
    fig.text(.5, -.055, "所有方法使用同一评价股票与日期；252日历史窗口、标签隔离、按月估计。\n"
             "误差线为95%区块bootstrap区间；历史已看过，不是最终独立样本外验证。", ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .04, 1, .94))
    save(fig, output, "01_same_sample_ic")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    pairs = [("M_plus_relative_E", "M_model", "+相对E"),
             ("M_plus_E_interaction", "M_model", "+相对E及交互"),
             ("M_plus_E_interaction", "M_plus_relative_E", "交互项的额外贡献")]
    for ax, metric, title in zip(axes, ("rank_ic", "conditional_rank_ic"), ("整体RankIC增量", "箱内RankIC增量")):
        for i, (a, b, label) in enumerate(pairs):
            row = contrasts[(contrasts.candidate == a) & (contrasts.baseline == b) & (contrasts.metric == metric)].iloc[0]
            ax.plot([row.ci_low, row.ci_high], [i, i], linewidth=3, color="#20898b")
            ax.plot(row["mean"], i, "o", color="#20898b")
        ax.axvline(0, linestyle="--", color="#697786")
        ax.set_yticks(range(3), [p[2] for p in pairs], fontsize=9)
        ax.set_title(title, loc="left")
        ax.set_ylim(-.5, 2.5)
        ax.grid(axis="x", alpha=.15)
    fig.tight_layout()
    save(fig, output, "02_increment_intervals")
    actual = groups.groupby(["date", "state"]).realized_reversal_spread.mean().groupby("state").mean().reindex([1, 2, 3]) * 10000
    predicted = groups.groupby(["date", "state"]).M_plus_E_interaction.mean().groupby("state").mean().reindex([1, 2, 3]) * 10000
    fig, ax = plt.subplots(figsize=(7, 4.3))
    x = np.arange(3)
    ax.bar(x-.18, actual, width=.34, label="实现的条件反转价差", color="#cd6871")
    ax.bar(x+.18, predicted, width=.34, label="增量模型预测价差", color="#20898b")
    ax.set_xticks(x, ["箱内低E", "箱内中E", "箱内高E"])
    ax.set_ylabel("输家−赢家（bp / 5日）")
    ax.axhline(0, color="#63717e", linewidth=.8)
    ax.set_title("同一评价样本、同一分组：观察值与预测值")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=.15)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, output, "03_same_groups")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controlled-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("输出目录须为空")
    controlled = json.loads((args.controlled_run / "manifest.json").read_text(encoding="utf-8"))
    source = Path(controlled["source_run"])
    metadata = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    for path, expected in metadata["input_sha256"].items():
        if sha(path) != expected:
            parser.error(f"原始输入已变化：{path}")
    for path in (source, args.controlled_run):
        info = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        for name, expected in info["outputs"].items():
            if sha(path / name) != expected:
                parser.error(f"原实验产物已变化：{path / name}")
    config = metadata["config"]
    market = MarketData(metadata["clean_dir"])
    features = path_features(market.price("close", "hfq"), market.volume, market.suspended, config["lookback"])
    labels = open_forward_return(market.price("open", "hfq"), market.volume, market.suspended, config["horizon"])
    pool, _ = resolve_pool(market, metadata["pool"])
    if pool is None:
        pool = pd.DataFrame(True, index=market.dates, columns=market.codes)
    common = pool.reindex(index=market.dates, columns=market.codes).fillna(False)
    for key in ("momentum", "efficiency", "concentration"):
        common &= np.isfinite(features[key])
    dates = pd.DatetimeIndex(pd.read_csv(source / "coverage.csv", parse_dates=["date"]).date)
    old_cells = pd.read_csv(args.controlled_run / "cells.csv", parse_dates=["date"])
    old_cells["sign"] = old_cells.side.map({"loser": -1, "winner": 1})
    old_cells["group"] = old_cells.state.map({"low": 1, "mid": 2, "high": 3})
    old_cells = old_cells.set_index(["date", "bin", "sign", "group"])
    old_daily = pd.read_csv(args.controlled_run / "daily.csv", parse_dates=["date"])
    expected_dates = set(old_daily[old_daily.method == "magnitude_controlled"].date)
    frames, moments, diagnostic = {}, [None]*len(dates), []
    for i, date in enumerate(dates):
        stocks = common.columns[common.loc[date]]
        frame = relative.form_relative_frame(features["momentum"].loc[date, stocks], features["efficiency"].loc[date, stocks])
        if frame.empty:
            continue
        frame["y"] = labels.loc[date].reindex(frame.index)
        # 逐箱、逐方向、逐E组校验形成数和标签均值，确认没有悄悄换样本。
        for (b, sign, group), part in frame.groupby(["bin", "sign", "E_group"]):
            old = old_cells.loc[(date, b, sign, group)]
            if len(part) != old.n_formed or not np.isclose(part.y.mean(), old.future_return, equal_nan=True, atol=1e-12):
                raise ValueError(f"旧实验条件样本未能复现：{date}/{b}/{sign}/{group}")
        x = relative.design(frame)
        y = frame.y.to_numpy()
        moments[i] = relative.training_moments(x, y)
        frames[i] = (frame, x, y)
        scores = {"plain_reversal": -frame.M.to_numpy(), "relative_E_only": frame.relative_E.to_numpy(),
                  "signed_relative_E": (frame.sign*frame.relative_E).to_numpy()}
        rows, _ = relative.evaluate_same_sample(frame, y, scores)
        diagnostic.extend({"date": date, "sample": "full_conditional_cohort", **r} for r in rows)
        if i % 150 == 0:
            print(f"[relative E] preparing {i+1}/{len(dates)} dates", flush=True)
    if {dates[i] for i in frames} != expected_dates:
        raise ValueError("形成日与原控制实验不一致；停止以免混用样本")
    print(f"[relative E] reproduced {len(frames)} conditional dates and every original cell", flush=True)
    paths, fits = relative.fit_monthly(moments, dates, horizon=config["horizon"])
    daily, conditional, observations, groups = [], [], [], []
    for i, coefficients in paths.items():
        if i not in frames:
            continue
        frame, x, y = frames[i]
        scores = {"plain_reversal": -frame.M.to_numpy(), "relative_E_only": frame.relative_E.to_numpy(),
                  "signed_relative_E": (frame.sign*frame.relative_E).to_numpy()}
        for name, columns in relative.MODEL_COLUMNS.items():
            scores[name] = x[:, columns] @ coefficients[name]
        rows, cells = relative.evaluate_same_sample(frame, y, scores)
        if not rows:
            continue
        daily.extend({"date": dates[i], "sample": "rolling_shared", **r} for r in rows)
        conditional.extend({"date": dates[i], **r} for r in cells)
        saved = frame.reset_index(names="code").assign(date=dates[i])
        for name, score in scores.items():
            saved[name] = score
        observations.append(saved)
        for b, bin_frame in frame.groupby("bin"):
            for group in (1, 2, 3):
                loser = bin_frame[(bin_frame.sign == -1) & (bin_frame.E_group == group)]
                winner = bin_frame[(bin_frame.sign == 1) & (bin_frame.E_group == group)]
                record = {"date": dates[i], "bin": b, "state": group,
                          "realized_reversal_spread": loser.y.mean()-winner.y.mean()}
                for name in relative.MODEL_COLUMNS:
                    p = pd.Series(scores[name], index=frame.index)
                    record[name] = p.loc[loser.index].mean()-p.loc[winner.index].mean()
                groups.append(record)
        if i % 150 == 0:
            print(f"[relative E] evaluating {i+1}/{len(dates)} dates", flush=True)
    if not daily:
        raise ValueError("没有足够滚动训练和同样本评价日期")
    daily = pd.DataFrame(diagnostic + daily)
    summary, contrasts = summaries(daily, dates, config)
    args.output.mkdir(parents=True, exist_ok=True)
    pd.concat(observations, ignore_index=True).to_parquet(args.output / "observations.parquet", index=False)
    for name, table in (("daily", daily), ("conditional_daily", pd.DataFrame(conditional)),
                        ("summary", summary), ("contrasts", contrasts), ("fits", fits), ("groups", pd.DataFrame(groups))):
        table.to_csv(args.output / f"{name}.csv", index=False)
    rolling = daily[daily["sample"] == "rolling_shared"].copy()
    rolling["year"] = rolling.date.dt.year
    rolling.groupby(["year", "method"])[list(METRICS)].mean().to_csv(args.output / "annual.csv")
    make_plots(summary, contrasts, pd.DataFrame(groups), args.output)
    lines = ["# 箱内相对E的增量预测实验", "",
             "q=(箱内E平均秩−0.5)/箱内股票数−0.5。方向×幅度箱、E分组和股票与原控制实验逐项核对。",
             f"重现{len(frames)}个完整条件实验日期；滚动共同评价{rolling.date.nunique()}天，"
             f"{rolling.date.min().date()}—{rolling.date.max().date()}。",
             "相对E只使用形成日特征，未来标签不参与分箱、排名或预测；箱内标签去均值只用于条件IC评价。", "",
             "![同样本IC](01_same_sample_ic.png)", "",
             "| 样本 | 方法 | 指标 | 均值 | 95%下限 | 95%上限 | 天数 |",
             "|---|---|---|---:|---:|---:|---:|"]
    for row in summary.to_dict("records"):
        lines.append(f"| {row['sample']} | {LABELS[row['method']]} | {row['metric']} | {row['mean']:.5f} | {row['ci_low']:.5f} | {row['ci_high']:.5f} | {row['n_days']} |")
    lines += ["", "![增量区间](02_increment_intervals.png)", "", "## 配对增量", ""]
    for row in contrasts.to_dict("records"):
        lines.append(f"- {LABELS[row['candidate']]}减{LABELS[row['baseline']]} / {row['metric']}："
                     f"{row['mean']:.5f}，95%区间[{row['ci_low']:.5f},{row['ci_high']:.5f}]。")
    lines += ["", "![同分组预测](03_same_groups.png)", "", "## 模型与口径", "",
              "- M模型：M/0.1、|M|/0.1、M|M|/0.01以及方向×幅度箱指示；这些预测变量均只依赖M。",
              "- 增量模型分别加入q、再加入(M/0.1)×q，保留q主效应，未按结果挑符号或系数。",
              "- 用过去252个形成日中的至少180个合格日，按月估计；最后训练标签结束于预测形成日前一交易日。",
              "- 训练日内去均值吸收日期截距，各训练日等权；固定ridge=0.001，不调超参数。新月份历史不足时保留此前模型并记录carry。",
              "- 全体IC与箱内IC都基于同一标签掩码；箱内IC再对共同可用的箱等权平均，不将局部指标当作整体指标。",
              "- 观察值与模型值的分组图使用同一评价日期、同一原始E三分组，不用预测值重分组。",
              "- 已看过历史上的时间顺序回放，不是全新最终样本外验证。区块区间对已拟合路径作条件推断，不重新拟合bootstrap路径。",
              "- 未校正多重比较，未控制行业、市值、波动率或流动性。E在固定M时与总绝对变动存在代数联系。",
              "- 标签存在缺失选择风险，条件样本不覆盖缺少共同支持的日期；未扣费，未验证完整交易约束。", ""]
    (args.output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    manifest = {"source_manifest_sha256": sha(source / "manifest.json"),
                "controlled_manifest_sha256": sha(args.controlled_run / "manifest.json"),
                "protocol": {"bins": 10, "min_cell": 30, "min_bins": 5, "ridge": .001,
                             "train_days": 252, "min_train_days": 180, "purge_days": config["horizon"]+1},
                "model_columns": relative.MODEL_COLUMNS,
                "code_sha256": {str(p): sha(p) for p in (Path(__file__), Path(relative.__file__))},
                "outputs": {p.name: sha(p) for p in args.output.iterdir() if p.is_file()}}
    (args.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary[(summary["sample"] == "rolling_shared") & summary.metric.isin(["rank_ic", "conditional_rank_ic"])].to_string(index=False))
    print(f"[relative E] 完成：{args.output / 'report.md'}")


if __name__ == "__main__":
    main()
