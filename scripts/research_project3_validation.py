"""P3历史分割比例敏感性与2026固定定义确认；两者分开运行，不回头改主参数。"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import yaml

from quantlab.config import ROOT
from quantlab.data.clean import MarketData
from quantlab.data.universe import resolve_pool, UNIVERSE_FILE, TRADE_DAYS_FILE
from quantlab.factors.high_price_reversal import factor as frozen_factor
from quantlab.research.conditional_returns import mean_interval, open_forward_return
from quantlab.research.cross_section_residual import regress_daily
from quantlab.research.high_price_sensitivity import fraction_scores, zscore_on_formation
from quantlab.research.step_efficiency import batch_ic

FREEZE = ROOT/"projects/project3_high_price_reversal/confirmation_2026_freeze.yaml"
RATIOS = (.1, .2, .25, .3, .4, .5, .75, 1.)
NAMES = {"A": "普通反转A", "B25": "高价态反转B（25%）", "C_equal": "A/B标准化等权C",
         "residual_R": "B控制普通反转后的残差", "residual_R_vol": "B控制反转及波动率后的残差"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def figures(mode, summary, annual, sensitivity, group_summary, output):
    from plot_return_states import setup_font, save
    import matplotlib.pyplot as plt
    setup_font()
    if mode == "historical":
        fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.7))
        for ax, horizon in zip(axes, (5, 20)):
            part = sensitivity[sensitivity.horizon.eq(horizon)].sort_values("fraction")
            x = part.fraction.to_numpy()*100
            ax.plot(x, part.rank_ic, marker="o", color="#20898b", label="高价态反转")
            ax.fill_between(x, part.rank_ci_low, part.rank_ci_high, color="#20898b", alpha=.13)
            base = summary[(summary.factor == "A") & (summary.horizon == horizon) & (summary.metric == "rank_ic")].iloc[0]
            ax.axhline(base["mean"], color="#8b97a5", ls="--", label="普通20日反转")
            ax.axvline(25, color="#b05a67", ls=":", label="已冻结主比例25%")
            ax.set_xticks(x)
            ax.set_xlabel("取收盘价最高的交易日比例（%）")
            ax.set_title(f"未来{horizon}日 · 2022—2025年RankIC", loc="left")
            ax.grid(alpha=.15)
        axes[0].legend(frameon=False, fontsize=9)
        fig.suptitle("历史分割比例敏感性：共同样本，固定反转方向，不据此更改2026主版本", fontsize=14)
        fig.tight_layout(rect=(0, 0, 1, .91))
        save(fig, output, "01_fraction_sensitivity")
        fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4))
        for ax, horizon in zip(axes, (5, 20)):
            for year, part in annual[(annual.factor != "A") & annual.horizon.eq(horizon)].groupby("year"):
                part = part.sort_values("fraction")
                ax.plot(part.fraction*100, part.rank_ic, marker="o", label=str(year))
            ax.set_xlabel("高价日切割比例（%）")
            ax.set_title(f"未来{horizon}日 · 分年RankIC", loc="left")
            ax.grid(alpha=.15)
        axes[0].legend(frameon=False)
        fig.tight_layout()
        save(fig, output, "02_fraction_annual")
    else:
        names = list(NAMES)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.9), sharey=True)
        for ax, horizon in zip(axes, (5, 20)):
            table = summary[summary.horizon.eq(horizon) & summary.metric.eq("rank_ic")].set_index("factor").loc[names]
            mean, low, high = (table[k].to_numpy() for k in ("mean", "ci_low", "ci_high"))
            ax.bar([NAMES[n] for n in names], mean, color=["#8b97a5", "#c66b75", "#20898b", "#af9cc2", "#788daa"])
            ax.errorbar(range(len(names)), mean, yerr=[mean-low, high-mean], fmt="none", color="#303b48", capsize=4)
            ax.axhline(0, color="#67727c", linewidth=.8)
            ax.set_title(f"未来{horizon}日 · 2026固定定义RankIC", loc="left")
            ax.tick_params(axis="x", labelrotation=25, labelsize=9)
            ax.grid(axis="y", alpha=.15)
            ax.set_axisbelow(True)
        fig.suptitle("2026年确认区间：形成日截至9月30日；25%不调参", fontsize=15)
        fig.tight_layout(rect=(0, .02, 1, .92))
        save(fig, output, "01_oos_comparison")
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
        for ax, horizon in zip(axes, (5, 20)):
            for name, color in zip(("A", "B25", "C_equal"), ("#8b97a5", "#c66b75", "#20898b")):
                part = group_summary[group_summary.factor.eq(name) & group_summary.horizon.eq(horizon)].sort_values("group")
                ax.plot(part.group, part.excess_return*10000, marker="o", color=color, label=NAMES[name])
            ax.axhline(0, color="#67727c", lw=.8)
            ax.set_xticks(range(1, 6))
            ax.set_xlabel("按形成日评分升序：1低 → 5高")
            ax.set_ylabel("相对每日共同股票等权均值（bp）")
            ax.set_title(f"未来{horizon}日分组平均收益差", loc="left")
            ax.grid(alpha=.15)
        axes[0].legend(frameon=False, fontsize=9)
        fig.suptitle("2026 A/B/C预测分组：标签重叠、未扣费，不是净组合收益", fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, .91))
        save(fig, output, "02_oos_groups")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["historical", "oos"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("输出目录须为空")
    config = yaml.safe_load(FREEZE.read_text())
    if config["original_factor_definition"]["fraction"] != .25:
        parser.error("主比例已改变，停止确认")
    historical = args.mode == "historical"
    clean = ROOT/("data/clean" if historical else "data/research_2026/clean")
    if historical:
        source = json.loads((ROOT/"reports/runs/return_states_tushare_2022_2025/manifest.json").read_text())
        for path, digest in source["input_sha256"].items():
            if sha(path) != digest:
                parser.error(f"历史输入已变化：{path}")
    else:
        raw_manifest = ROOT/"data/research_2026/raw/manifest.json"
        if not raw_manifest.exists():
            parser.error("需先运行fetch_project3_2026.py")
    market = MarketData(clean)
    fields = {**market.fields_for("hfq"), "suspended": market.suspended}
    ratios = RATIOS if historical else (.25,)
    variants = fraction_scores(fields, fractions=ratios)
    frozen = frozen_factor(fields)
    if not np.allclose(variants[.25], frozen, atol=1e-12, rtol=0, equal_nan=True):
        raise ValueError("25%版本与冻结正式因子不一致")
    close = fields["close"]
    ordinary = -(close/close.shift(20)-1)
    signals = {"A": ordinary, **{("B25" if f == .25 else f"B{int(f*100)}"): frame for f, frame in variants.items()}}
    fractions = {"A": np.nan, **{("B25" if f == .25 else f"B{int(f*100)}"): f for f in ratios}}
    pool, pool_note = resolve_pool(market, {"kind": "index", "indices": ["csi300", "csi500", "csi1000"]})
    formed = pool.reindex(index=market.dates, columns=market.codes).fillna(False)
    for frame in signals.values():
        formed &= np.isfinite(frame)
    start, end = ("2022-01-01", "2025-12-31") if historical else (config["confirmation"]["formation_start"], config["confirmation"]["formation_end"])
    allowed = (market.dates >= pd.Timestamp(start)) & (market.dates <= pd.Timestamp(end))
    formed.loc[~allowed] = False
    fit_tables = []
    if not historical:
        signals["C_equal"] = .5*zscore_on_formation(ordinary, formed)+.5*zscore_on_formation(frozen, formed)
        vol20 = (close/close.shift(1)-1).rolling(20, min_periods=20).std(ddof=1)
        signals["residual_R"], fit = regress_daily(frozen, {"ordinary": ordinary}, formed)
        fit_tables.append(fit.assign(model="R_only"))
        signals["residual_R_vol"], fit = regress_daily(frozen, {"ordinary": ordinary, "vol20": vol20}, formed)
        fit_tables.append(fit.assign(model="R_and_vol"))
        for frame in signals.values():
            formed &= np.isfinite(frame)
    # 两个期限、所有评分都使用同一标签掩码；形成及组合标准化不读取标签。
    targets = {h: open_forward_return(market.price("open", "hfq"), market.volume, market.suspended, h) for h in (5, 20)}
    labels = np.isfinite(targets[5]) & np.isfinite(targets[20])
    positions = np.arange(len(market.dates))
    dates = market.dates[allowed & (positions >= 20) & (positions+21 < len(market.dates))]
    names = list(signals)
    daily_rows, group_rows, coverage, audit = [], [], [], []
    for i, date in enumerate(dates):
        members = formed.loc[date].to_numpy()
        n = int(members.sum())
        scores = np.array([signals[name].loc[date].to_numpy()[members] for name in names])
        prepared = []
        for horizon in (5, 20):
            y = targets[horizon].loc[date].where(labels.loc[date]).to_numpy()[members]
            ic, ric = batch_ic(scores, y, min_samples=200, min_coverage=.8)
            prepared.append((horizon, y, ic, ric))
        usable = all(np.isfinite(a).all() and np.isfinite(b).all() for _, _, a, b in prepared)
        n_valid = int((members & labels.loc[date].to_numpy()).sum())
        coverage.append({"date": date, "n_formed": n, "n_valid": n_valid, "evaluated": usable})
        if not usable:
            continue
        for horizon, y, ic, ric in prepared:
            universe_mean = float(np.nanmean(y))
            for j, name in enumerate(names):
                daily_rows.append({"date": date, "horizon": horizon, "factor": name, "fraction": fractions.get(name, np.nan),
                                   "ic": ic[j], "rank_ic": ric[j], "n_formed": n, "n_valid": n_valid})
                order = np.argsort(scores[j], kind="stable")
                for group, selection in enumerate(np.array_split(order, 5), 1):
                    valid_y = y[selection]
                    nv = int(np.isfinite(valid_y).sum())
                    mean = float(np.nanmean(valid_y)) if nv/len(selection) >= .8 else np.nan
                    group_rows.append({"date": date, "horizon": horizon, "factor": name, "group": group,
                                       "n_formed": len(selection), "n_valid": nv, "mean_return": mean,
                                       "excess_return": mean-universe_mean})
        if i % 20 == 0:
            # 独立逐股标量排序核验若干形成样本。
            codes = formed.columns[members][::max(1, n//4)][:4]
            t = market.dates.get_loc(date)
            for code in codes:
                c = close[code].iloc[t-20:t+1]
                r = c/c.shift(1)-1
                ordered = c.iloc[1:].sort_values(kind="stable").index
                for fraction, frame in variants.items():
                    k = max(1, int(20*fraction))
                    expected = -r.loc[ordered[-k:]].mean()
                    error = abs(frame.at[date, code]-expected)
                    if error > 1e-12:
                        raise ValueError("独立分割比例核验失败")
                    audit.append({"date": date, "code": code, "fraction": fraction, "max_error": error})
    daily, groups = pd.DataFrame(daily_rows), pd.DataFrame(group_rows)
    if daily.empty:
        raise ValueError("没有足够的共同样本")
    if historical:
        ref = pd.read_csv(ROOT/"reports/runs/price_split_momentum_2022_2025/daily.csv", parse_dates=["date"])
        for current, previous in (("A", "M20"), ("B25", "high_mean")):
            a = daily[daily.factor.eq(current)].set_index(["date", "horizon"]).sort_index()
            b = ref[ref.cohort.eq("strict20") & ref.method.eq(previous)].set_index(["date", "horizon"]).sort_index() if "method" in ref else ref[ref.cohort.eq("strict20") & ref.factor.eq(previous)].set_index(["date", "horizon"]).sort_index()
            if not a.index.equals(b.index) or not np.allclose(a[["ic", "rank_ic"]], -b[["ic", "rank_ic"]], atol=1e-12):
                raise ValueError("历史25%或普通反转与既有研究不一致")
            if not np.array_equal(a.n_formed, b.n_formed) or not np.array_equal(a.n_valid, b.n_valid):
                raise ValueError("历史共同样本发生变化")
    kwargs = {"samples": 1000, "block_days": 41, "seed": 7}
    summary, contrasts = [], []
    for (horizon, name), part in daily.groupby(["horizon", "factor"]):
        for metric in ("ic", "rank_ic"):
            summary.append({"horizon": horizon, "factor": name, "fraction": fractions.get(name, np.nan), "metric": metric,
                            **mean_interval(part.set_index("date")[metric].reindex(dates), **kwargs)})
        g = groups[groups.horizon.eq(horizon) & groups.factor.eq(name)].pivot(index="date", columns="group", values="mean_return")
        summary.append({"horizon": horizon, "factor": name, "fraction": fractions.get(name, np.nan), "metric": "top_minus_bottom",
                        **mean_interval((g[5]-g[1]).reindex(dates), **kwargs)})
    summary = pd.DataFrame(summary)
    for horizon in (5, 20):
        for metric in ("ic", "rank_ic"):
            table = daily[daily.horizon.eq(horizon)].pivot(index="date", columns="factor", values=metric).reindex(dates)
            pairs = [(name, "A") for name in names if name != "A"]
            if not historical:
                pairs.append(("residual_R_vol", "residual_R"))
            for candidate, baseline in pairs:
                contrasts.append({"horizon": horizon, "candidate": candidate, "baseline": baseline, "metric": metric,
                                  **mean_interval(table[candidate]-table[baseline], **kwargs)})
    contrasts = pd.DataFrame(contrasts)
    annual = daily.assign(year=daily.date.dt.year).groupby(["year", "horizon", "factor"], dropna=False)[["ic", "rank_ic"]].mean().reset_index()
    annual["fraction"] = annual.factor.map(fractions)
    group_summary = groups.groupby(["horizon", "factor", "group"])[["mean_return", "excess_return"]].mean().reset_index()
    sensitivity = []
    if historical:
        for horizon in (5, 20):
            for fraction in RATIOS:
                name = "B25" if fraction == .25 else f"B{int(fraction*100)}"
                part = summary[summary.horizon.eq(horizon) & summary.factor.eq(name)].set_index("metric")
                delta = contrasts[contrasts.horizon.eq(horizon) & contrasts.candidate.eq(name) & contrasts.metric.eq("rank_ic")].iloc[0]
                sensitivity.append({"horizon": horizon, "fraction": fraction, "selected_days": int(20*fraction),
                                    "ic": part.at["ic", "mean"], "rank_ic": part.at["rank_ic", "mean"],
                                    "rank_ci_low": part.at["rank_ic", "ci_low"], "rank_ci_high": part.at["rank_ic", "ci_high"],
                                    "rank_delta_vs_A": delta["mean"], "delta_ci_low": delta.ci_low, "delta_ci_high": delta.ci_high})
    sensitivity = pd.DataFrame(sensitivity)
    quarters = daily.assign(quarter=daily.date.dt.to_period("Q").astype(str)).groupby(["quarter", "horizon", "factor"])[["ic", "rank_ic"]].mean().reset_index()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, table in (("daily", daily), ("coverage", pd.DataFrame(coverage)), ("summary", summary), ("contrasts", contrasts),
                        ("annual", annual), ("quarters", quarters), ("groups", groups), ("group_summary", group_summary),
                        ("sensitivity", sensitivity), ("independent_audit", pd.DataFrame(audit))):
        table.to_csv(args.output/f"{name}.csv", index=False)
    if fit_tables:
        pd.concat(fit_tables, ignore_index=True).to_csv(args.output/"fits.csv", index=False)
    figures(args.mode, summary, annual, sensitivity, group_summary, args.output)
    costs = []
    for fee in (.0005, .0010, .0015, .0030):
        a, b = 2*fee*.425, 2*fee*.597
        costs.append({"one_way_fee": fee, "ordinary_cost_per_5d_rebalance": a, "improved_cost_per_5d_rebalance": b,
                      "extra_cost_per_5d_rebalance": b-a, "simple_annual_extra_243_sessions": (b-a)*243/5})
    pd.DataFrame(costs).to_csv(args.output/"user_turnover_cost_estimates.csv", index=False)
    input_files = [*clean.glob("*.parquet"), clean/"benchmark.csv", UNIVERSE_FILE, TRADE_DAYS_FILE]
    manifest = {"mode": args.mode, "freeze_sha256": sha(FREEZE), "freeze": config,
                "data_directory": str(clean), "input_sha256": {str(p): sha(p) for p in input_files},
                "pool_note": pool_note, "formation_start": str(daily.date.min().date()), "formation_end": str(daily.date.max().date()),
                "n_evaluation_dates": int(daily.date.nunique()), "fractions": ratios, "selection_on_oos": False,
                "uses_user_turnover_as_measured_net_returns": False,
                "code_sha256": {str(p): sha(p) for p in (Path(__file__), ROOT/"quantlab/research/high_price_sensitivity.py",
                                                        ROOT/"quantlab/factors/high_price_reversal.py")},
                "outputs": {p.name: sha(p) for p in args.output.iterdir() if p.is_file()}}
    (args.output/"manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{args.mode}] {daily.date.nunique()} dates {daily.date.min().date()}—{daily.date.max().date()}; {pool_note}", flush=True)
    print(sensitivity.to_string(index=False) if historical else summary.to_string(index=False), flush=True)
    print(f"[{args.mode}] 完成：{args.output}", flush=True)


if __name__ == "__main__":
    main()
