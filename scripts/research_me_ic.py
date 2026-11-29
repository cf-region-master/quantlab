"""共同样本下检验M×E或衰减反转-M(1-E)的IC，不自动选择方向或参数。"""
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
from quantlab.factors.diagnostics import ic_table
from quantlab.research.conditional_returns import mean_interval, open_forward_return, path_features


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experiment", choices=("me", "attenuation"), default="me")
    args = parser.parse_args()
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("输出目录须为空")
    metadata = json.loads((args.source_run / "manifest.json").read_text(encoding="utf-8"))
    for path, expected in metadata["input_sha256"].items():
        if sha(path) != expected:
            parser.error(f"原实验输入已变化：{path}")
    for name, expected in metadata["outputs"].items():
        if sha(args.source_run / name) != expected:
            parser.error(f"原实验输出已变化：{name}")
    config = metadata["config"]
    market = MarketData(metadata["clean_dir"])
    features = path_features(market.price("close", "hfq"), market.volume,
                             market.suspended, config["lookback"])
    target = open_forward_return(market.price("open", "hfq"), market.volume,
                                 market.suspended, config["horizon"])
    pool, _ = resolve_pool(market, metadata["pool"])
    if pool is None:
        pool = pd.DataFrame(True, index=market.dates, columns=market.codes)
    pool = pool.reindex(index=market.dates, columns=market.codes).fillna(False)
    common = pool & np.isfinite(features["momentum"]) & np.isfinite(features["efficiency"]) & np.isfinite(features["concentration"])
    dates = pd.DatetimeIndex(pd.read_csv(args.source_run / "coverage.csv", parse_dates=["date"]).date)
    m = features["momentum"].where(common).reindex(dates)
    e = features["efficiency"].where(common).reindex(dates)
    y = target.reindex(dates)
    if args.experiment == "attenuation":
        factors = {"-M": -m, "-M(1-E)": -m*(1-e), "-M*E": -(m*e)}
        title = "衰减反转 -M(1-E)"
        assert np.allclose(factors["-M(1-E)"], -m+m*e, equal_nan=True)
        if ((factors["-M(1-E)"] * m) > 1e-14).any().any():
            raise ValueError("E范围异常导致反转方向翻转")
        contrast_factor = "-M(1-E)"
    else:
        factors = {"M": m, "M*E": m*e, "-M": -m, "-M*E": -(m*e)}
        title = "M×E单因子"
        contrast_factor = "-M*E"
    kwargs = {"samples": config["bootstrap_samples"], "block_days": config["block_days"], "seed": config["seed"]}
    tables, summaries = {}, []
    n_formed = common.reindex(dates).sum(axis=1)
    for name, factor in factors.items():
        table = ic_table(factor, y, config["min_samples"], "pearson")
        table["n_formed"] = n_formed
        table["label_coverage"] = table.n_valid / n_formed.replace(0, np.nan)
        table.loc[table.label_coverage < config["min_coverage"], ["ic", "rank_ic"]] = np.nan
        tables[name] = table
        for metric in ("ic", "rank_ic"):
            series = table[metric]
            std = series.std(ddof=1)
            summaries.append({"factor": name, "metric": metric,
                              "std": std, "icir_unannualized": series.mean()/std if std > 0 else np.nan,
                              "positive_fraction": (series.dropna() > 0).mean(),
                              **mean_interval(series, **kwargs)})
    # 无需另选方向：负因子的IC必须精确翻转，作为实际运行的独立一致性检查。
    for original, inverse in (("M", "-M"), ("M*E", "-M*E")):
        if original not in tables or inverse not in tables:
            continue
        for metric in ("ic", "rank_ic"):
            assert np.allclose(tables[original][metric], -tables[inverse][metric], equal_nan=True)
    summary = pd.DataFrame(summaries)
    if summary.n_days.eq(0).any():
        raise ValueError("存在零有效日因子，不能报告结果")
    daily = pd.concat([table.assign(factor=name) for name, table in tables.items()]).reset_index()
    daily["year"] = daily.date.dt.year
    annual = daily.groupby(["year", "factor"])[["ic", "rank_ic"]].mean().reset_index()
    contrasts = []
    for metric in ("ic", "rank_ic"):
        # 相同形成日配对比较；正值表示候选相对普通反转改善。
        contrasts.append({"contrast": f"({contrast_factor})-(-M)", "metric": metric,
                          **mean_interval(tables[contrast_factor][metric] - tables["-M"][metric], **kwargs)})
    correlation_base = -m
    correlation_candidate = factors[contrast_factor]
    correlation = pd.DataFrame({
        "pearson_baseline_candidate": correlation_base.corrwith(correlation_candidate, axis=1),
        "spearman_baseline_candidate": correlation_base.rank(axis=1).corrwith(correlation_candidate.rank(axis=1), axis=1),
    })
    args.output.mkdir(parents=True, exist_ok=True)
    for name, frame in (("summary", summary), ("daily", daily), ("annual", annual),
                        ("contrasts", pd.DataFrame(contrasts)), ("factor_correlation", correlation)):
        frame.to_csv(args.output / f"{name}.csv", index=name == "factor_correlation")
    from plot_return_states import setup_font, save
    import matplotlib.pyplot as plt
    setup_font()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    names = list(factors)
    for ax, metric, axis_title in zip(axes, ("ic", "rank_ic"), ("Pearson IC", "Spearman RankIC")):
        part = summary[summary.metric == metric].set_index("factor").loc[names]
        mean, lo, hi = (part[col].to_numpy() for col in ("mean", "ci_low", "ci_high"))
        ax.bar(names, mean, color=["#8493a2", "#20898b", "#bcb1a1", "#cd5961"][:len(names)], width=.6)
        ax.errorbar(range(len(names)), mean, yerr=[mean-lo, hi-mean], fmt="none", color="#303b48", capsize=4)
        ax.axhline(0, color="#67727c", linewidth=.8)
        ax.set_title(axis_title, loc="left")
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
    fig.suptitle(f"{title}检验：过去{config['lookback']}日收益，预测未来{config['horizon']}日", fontsize=15)
    fig.text(.5, -.03, "共同股票样本，原始值无中性化；误差线为95%区块bootstrap区间。\n"
             "固定公式、相同股票与日期；未检验独立留出期。", ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .04, 1, .94))
    save(fig, args.output, "ic_comparison")
    lines = [f"# {title}IC", "",
             f"M为过去{config['lookback']}日简单收益，E为趋势效率；标签为t+1至t+h+1开盘收益，h={config['horizon']}。",
             "股票池、形成日、完整历史窗口及标签门槛与原路径实验保持一致；未经去极值、标准化或中性化。", "",
             "| 因子 | 指标 | 均值 | 95%下限 | 95%上限 | 有效天数 |",
             "|---|---|---:|---:|---:|---:|"]
    for row in summaries:
        lines.append(f"| {row['factor']} | {row['metric']} | {row['mean']:.5f} | {row['ci_low']:.5f} | {row['ci_high']:.5f} | {row['n_days']} |")
    lines += ["", "![IC对比](ic_comparison.png)", "", f"## 配对比较：{contrast_factor}减普通反转-M", ""]
    for row in contrasts:
        lines.append(f"- {row['metric']}：{row['mean']:.5f}，95%区间[{row['ci_low']:.5f}, {row['ci_high']:.5f}]。")
    lines += ["", f"普通反转与候选因子的日均截面秩相关：{correlation.spearman_baseline_candidate.mean():.5f}。", "",
              "交互回归中控制M、E后的交互项，与单独使用M×E的IC是不同问题。E非负，乘积保留M方向并改变幅度/排序。",
              "历史区间已经看过，正负号对照不是独立验证；区间未作多重比较校正。",
              "IC不是组合收益；标签重叠，未检验独立留出期、费用、退市退出或卖空可行性。", ""]
    if args.experiment == "attenuation":
        lines += ["本候选为-M(1-E)=-M+ME：高E时降低反转权重，不切换成动量；未搜索或调整E的系数。", ""]
    (args.output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    manifest = {"source_manifest_sha256": sha(args.source_run / "manifest.json"), "config": config,
                "experiment": args.experiment, "contrast_factor": contrast_factor,
                "code_sha256": {str(Path(__file__)): sha(__file__)},
                "outputs": {p.name: sha(p) for p in args.output.iterdir() if p.is_file()}}
    (args.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary[["factor", "metric", "mean", "ci_low", "ci_high", "n_days"]].to_string(index=False))
    print(f"[ME] 完成：{args.output / 'report.md'}")


if __name__ == "__main__":
    main()
