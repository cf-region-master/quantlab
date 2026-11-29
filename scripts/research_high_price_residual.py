"""逐日回归高价态反转~普通反转：残差性质、预测关系、分组及波动率诊断。"""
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
from quantlab.factors.high_price_reversal import factor as high_price
from quantlab.research.conditional_returns import mean_interval, open_forward_return
from quantlab.research import cross_section_residual as regression
from quantlab.research.reversal_correlations import correlation_tables
from quantlab.research.step_efficiency import batch_ic

NAMES = {"ordinary": "普通反转", "high_price": "高价态反转", "residual_R": "对普通反转的残差",
         "residual_R_vol": "同时控制反转与波动率"}
COLORS = ["#8a97a5", "#c66b75", "#20898b", "#9278ab"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plot_outputs(summary, group_summary, annual, output):
    from plot_return_states import setup_font, save
    import matplotlib.pyplot as plt
    setup_font()
    names = list(NAMES)
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.8), sharey=True)
    for ax, horizon in zip(axes, (5, 20)):
        table = summary[(summary.horizon == horizon) & summary.metric.eq("rank_ic")].set_index("factor").loc[names]
        mean, low, high = (table[k].to_numpy() for k in ("mean", "ci_low", "ci_high"))
        ax.bar([NAMES[n] for n in names], mean, color=COLORS)
        ax.errorbar(range(4), mean, yerr=[mean-low, high-mean], fmt="none", color="#303b48", capsize=4)
        ax.axhline(0, color="#67727c", linewidth=.8)
        ax.tick_params(axis="x", labelrotation=20, labelsize=9)
        ax.set_title(f"未来{horizon}日 · 平均RankIC", loc="left")
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
    fig.suptitle("高价态反转剔除普通反转后的预测关系：同日同股票", fontsize=15)
    fig.text(.5, -.015, "残差仅用当日已知因子拟合；未来收益仅用于事后评价。误差线：41日区块bootstrap 95%区间。", ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .02, 1, .93))
    save(fig, output, "01_residual_predictiveness")
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6))
    for ax, horizon in zip(axes, (5, 20)):
        for name, color in zip(names, COLORS):
            table = group_summary[(group_summary.horizon == horizon) & group_summary.factor.eq(name)].sort_values("group")
            ax.plot(table.group, table.excess_return*10000, marker="o", color=color, label=NAMES[name])
        ax.axhline(0, color="#67727c", linewidth=.8)
        ax.set_xticks(range(1, 6))
        ax.set_xlabel("按形成日评分升序分组：1低 → 5高")
        ax.set_ylabel("相对当日共同股票等权均值（bp）")
        ax.set_title(f"未来{horizon}日 · 分组平均收益差", loc="left")
        ax.grid(alpha=.15)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("分组先于未来标签；收益重叠、未扣费，不是可执行组合净值", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, .91))
    save(fig, output, "02_residual_groups")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9))
    for ax, horizon in zip(axes, (5, 20)):
        table = annual[annual.horizon.eq(horizon)].pivot(index="factor", columns="year", values="rank_ic").reindex(names)
        bound = max(.01, np.nanmax(np.abs(table)))
        ax.imshow(table, cmap="RdBu_r", vmin=-bound, vmax=bound, aspect="auto")
        ax.set_yticks(range(4), [NAMES[n] for n in names], fontsize=9)
        ax.set_xticks(range(len(table.columns)), table.columns)
        ax.set_title(f"未来{horizon}日 · 分年RankIC", loc="left")
        for i in range(4):
            for j in range(len(table.columns)):
                value = table.iloc[i, j]
                ax.text(j, i, f"{value:.3f}", ha="center", va="center", color="white" if abs(value) > .65*bound else "#303b48")
    fig.tight_layout()
    save(fig, output, "03_residual_annual")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--reference-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("输出目录须为空")
    source = json.loads((args.source_run/"manifest.json").read_text())
    for path, expected in source["input_sha256"].items():
        if sha(path) != expected:
            parser.error(f"冻结输入已变化：{path}")
    ref_manifest = json.loads((args.reference_run/"manifest.json").read_text())
    for name, expected in ref_manifest["outputs"].items():
        if sha(args.reference_run/name) != expected:
            parser.error(f"原研究产物已变化：{name}")
    market = MarketData(source["clean_dir"])
    fields = {**market.fields_for("hfq"), "suspended": market.suspended}
    close = fields["close"]
    ordinary = -(close/close.shift(20)-1)
    dependent = high_price(fields)
    volatility = (close/close.shift(1)-1).rolling(20, min_periods=20).std(ddof=1)
    pool, note = resolve_pool(market, source["pool"])
    if pool is None:
        pool = pd.DataFrame(True, index=market.dates, columns=market.codes)
    formed = pool.reindex(index=market.dates, columns=market.codes).fillna(False)
    formed &= np.isfinite(ordinary) & np.isfinite(dependent) & np.isfinite(volatility)
    print("[residual] Fit daily formation-only regressions", flush=True)
    residual, fit1 = regression.regress_daily(dependent, {"ordinary": ordinary}, formed)
    control, fit2 = regression.regress_daily(dependent, {"ordinary": ordinary, "vol20": volatility}, formed)
    fit1["model"], fit2["model"] = "R_only", "R_and_vol"
    fits = pd.concat([fit1, fit2], ignore_index=True)
    signals = {"ordinary": ordinary, "high_price": dependent, "residual_R": residual, "residual_R_vol": control}
    for values in signals.values():
        formed &= np.isfinite(values)
    if abs(fit1.corr_residual_ordinary).max() > 1e-12:
        raise ValueError("OLS残差未与解释变量正交")
    correlations, formation_coverage = correlation_tables({**signals, "vol20": volatility}, formed)
    # 独立全设计矩阵核对，含截距；不调用被测回归函数。
    audit = []
    for model, output, predictors, fit in (("R_only", residual, [ordinary], fit1),
                                            ("R_and_vol", control, [ordinary, volatility], fit2)):
        for date in pd.DatetimeIndex(fit.date)[::20]:
            mask = formed.loc[date]
            y = dependent.loc[date, mask].to_numpy()
            x = np.column_stack([np.ones(mask.sum()), *[v.loc[date, mask].to_numpy() for v in predictors]])
            coef = np.linalg.lstsq(x, y, rcond=None)[0]
            error = float(np.max(np.abs(y-x@coef-output.loc[date, mask].to_numpy())))
            if error > 1e-12:
                raise ValueError("独立lstsq核验失败")
            audit.append({"date": date, "model": model, "n_formed": int(mask.sum()), "max_error": error})
    print(f"[residual] {len(fit1)} fitted dates; now evaluate mature future returns separately", flush=True)
    horizons = (5, 20)
    targets = {h: open_forward_return(market.price("open", "hfq"), market.volume, market.suspended, h) for h in horizons}
    labels = np.isfinite(targets[5]) & np.isfinite(targets[20])
    dates = market.dates[20:-21]
    daily_rows, group_rows, coverage_rows = [], [], []
    names = list(NAMES)
    for date in dates:
        members = formed.loc[date].to_numpy()
        n_formed = int(members.sum())
        score = np.array([signals[name].loc[date].to_numpy()[members] for name in names])
        prepared = []
        for horizon in horizons:
            y = targets[horizon].loc[date].where(labels.loc[date]).to_numpy()[members]
            ic, ric = batch_ic(score, y, min_samples=200, min_coverage=.8)
            prepared.append((horizon, y, ic, ric))
        usable = all(np.isfinite(a).all() and np.isfinite(b).all() for _, _, a, b in prepared)
        n_valid = int((members & labels.loc[date].to_numpy()).sum())
        coverage_rows.append({"date": date, "n_formed": n_formed, "n_valid": n_valid,
                              "label_coverage": n_valid/n_formed if n_formed else 0., "evaluated": usable})
        if not usable:
            continue
        for horizon, y, ic, ric in prepared:
            universe = float(np.nanmean(y))
            for j, name in enumerate(names):
                daily_rows.append({"date": date, "horizon": horizon, "factor": name, "ic": ic[j], "rank_ic": ric[j],
                                   "n_formed": n_formed, "n_valid": n_valid})
                # 排序和分组只使用形成日分数，不依据未来收益是否缺失重新切组。
                order = np.argsort(score[j], kind="stable")
                for g, selection in enumerate(np.array_split(order, 5), start=1):
                    ys = y[selection]
                    nv = int(np.isfinite(ys).sum())
                    mean = float(np.nanmean(ys)) if nv/len(selection) >= .8 else np.nan
                    group_rows.append({"date": date, "horizon": horizon, "factor": name, "group": g,
                                       "n_formed": len(selection), "n_valid": nv, "mean_return": mean,
                                       "universe_return": universe, "excess_return": mean-universe})
    daily, groups = pd.DataFrame(daily_rows), pd.DataFrame(group_rows)
    reference = pd.read_csv(args.reference_run/"daily.csv", parse_dates=["date"])
    reference = reference[reference.cohort.eq("strict20")]
    for current, previous in (("ordinary", "M20"), ("high_price", "high_mean")):
        a = daily[daily.factor.eq(current)].set_index(["date", "horizon"]).sort_index()
        b = reference[reference.factor.eq(previous)].set_index(["date", "horizon"]).sort_index()
        if (not a.index.equals(b.index) or not np.allclose(a[["ic", "rank_ic"]], -b[["ic", "rank_ic"]], atol=1e-12)
                or not np.array_equal(a.n_valid, b.n_valid) or not np.array_equal(a.n_formed, b.n_formed)):
            raise ValueError("与上一轮共同样本或基线不一致")
    kwargs = {"samples": 1000, "block_days": 41, "seed": 7}
    summary, contrasts = [], []
    for (horizon, name), part in daily.groupby(["horizon", "factor"]):
        for metric in ("ic", "rank_ic"):
            summary.append({"horizon": horizon, "factor": name, "metric": metric,
                            **mean_interval(part.set_index("date")[metric].reindex(dates), **kwargs)})
        part = groups[groups.horizon.eq(horizon) & groups.factor.eq(name)].pivot(index="date", columns="group", values="mean_return")
        summary.append({"horizon": horizon, "factor": name, "metric": "top_minus_bottom",
                        **mean_interval((part[5]-part[1]).reindex(dates), **kwargs)})
    for horizon in horizons:
        for metric in ("ic", "rank_ic"):
            table = daily[daily.horizon.eq(horizon)].pivot(index="date", columns="factor", values=metric).reindex(dates)
            for candidate, baseline in (("residual_R", "ordinary"), ("residual_R", "high_price"),
                                        ("residual_R_vol", "residual_R")):
                contrasts.append({"horizon": horizon, "metric": metric, "candidate": candidate, "baseline": baseline,
                                  **mean_interval(table[candidate]-table[baseline], **kwargs)})
    summary, contrasts = pd.DataFrame(summary), pd.DataFrame(contrasts)
    annual = daily.assign(year=daily.date.dt.year).groupby(["horizon", "year", "factor"])[["ic", "rank_ic"]].mean().reset_index()
    group_summary = groups.groupby(["horizon", "factor", "group"])[["mean_return", "excess_return"]].mean().reset_index()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, table in (("fits", fits), ("formation_coverage", formation_coverage), ("factor_correlations", correlations),
                        ("independent_audit", pd.DataFrame(audit)), ("coverage", pd.DataFrame(coverage_rows)),
                        ("daily", daily), ("groups", groups), ("group_summary", group_summary),
                        ("summary", summary), ("contrasts", contrasts), ("annual", annual)):
        table.to_csv(args.output/f"{name}.csv", index=False)
    residual.where(formed).to_parquet(args.output/"residual_R.parquet")
    control.where(formed).to_parquet(args.output/"residual_R_vol.parquet")
    plot_outputs(summary, group_summary, annual, args.output)
    corr_mean = correlations.groupby(["factor_a", "factor_b"])[["pearson", "spearman"]].mean()
    lines = ["# 高价态反转对普通反转回归的残差分析", "",
             "每日截面等权OLS：A=alpha+beta R+epsilon；A为高价态反转−H，R为普通20日反转。",
             "拟合仅使用当天全部形成样本，不读未来标签。含截距、不标准化、不缩尾、不按结果翻转残差符号。",
             "补充诊断：A对[1,R,20日日收益波动率]回归，控制波动率后再评价；不是替代主残差或训练择优。",
             f"形成回归{len(fit1)}日；共同预测评价{daily.date.nunique()}日：{daily.date.min().date()}—{daily.date.max().date()}。",
             "预测标签为次日开盘起5/20日收益；四个评分、两个期限共用相同评价股票和日期。",
             "与上一轮普通反转和高价态反转逐日IC/RankIC及形成/标签样本数量完全核对。", "",
             "## 回归描述", ""]
    for model, part in fits.groupby("model"):
        lines.append(f"- {model}：平均R²={part.r_squared.mean():.5f}；残差标准差/原评分标准差均值={part.std_retention.mean():.5f}；"
                     f"平均截距={part.intercept.mean():.7f}；平均普通反转系数={part.beta_ordinary.mean():.5f}。")
    lines += ["", "## 因子之间的相关性（形成样本）", "", corr_mean.to_string(), "",
              "残差与普通反转的Pearson为0是OLS机械性质，不代表经济独立或未来预测优势；Spearman不保证为0。",
              "未来标签有效子样本的正交性也不保证完全为0；不会据未来缺价重新拟合残差。", "",
              "![残差预测](01_residual_predictiveness.png)", "",
              "| 期限 | 评分 | 指标 | 均值 | 95%区间 | 日期数 |", "|---|---|---|---:|---|---:|"]
    for row in summary.itertuples(index=False):
        lines.append(f"| {row.horizon} | {NAMES[row.factor]} | {row.metric} | {row.mean:.6f} | [{row.ci_low:.6f},{row.ci_high:.6f}] | {row.n_days} |")
    lines += ["", "![分组](02_residual_groups.png)", "", "![分年](03_residual_annual.png)", "",
              "## 限制", "",
              "- 截面OLS只消除普通反转的线性暴露，没有消除所有非线性、行业、市值或流动性信息。",
              "- 41日循环移动区块、1000次bootstrap、seed=7；区间未作多重比较校正。历史已被研究过，尚非未见数据验证。",
              "- 分组先于标签有效性筛选；组内标签覆盖率不足80%记NaN，不用未来收益重新分组。",
              "- 分组收益相对当日共同股票等权均值，标签重叠、未扣费，Top−Bottom不是可执行策略年化收益。",
              "- 数据仍缺完整ST/上市年限、退市退出与不可交易持仓门禁；本次没有自动登记残差或创建策略。", ""]
    (args.output/"report.md").write_text("\n".join(lines), encoding="utf-8")
    manifest = {"source_manifest_sha256": sha(args.source_run/"manifest.json"), "reference_manifest_sha256": sha(args.reference_run/"manifest.json"),
                "input_sha256": source["input_sha256"], "pool": source["pool"], "pool_note": note,
                "protocol": {"regression": "daily cross-sectional OLS with intercept", "fit_uses_future_labels": False,
                             "sign_search": False, "min_samples": 200, "min_label_coverage": .8, "horizons": horizons,
                             "bootstrap": kwargs, "supplementary_control": "std20(simple daily returns, ddof=1)"},
                "code_sha256": {str(p): sha(p) for p in (Path(__file__), Path(regression.__file__))},
                "outputs": {p.name: sha(p) for p in args.output.iterdir() if p.is_file()}}
    (args.output/"manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(fits.groupby("model")[["r_squared", "std_retention", "intercept", "beta_ordinary"]].mean().to_string(), flush=True)
    print(corr_mean.to_string(), flush=True)
    print(summary.to_string(index=False), flush=True)
    print(f"[residual] 完成：{args.output/'report.md'}", flush=True)


if __name__ == "__main__":
    main()
