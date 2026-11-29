"""价格切割20日动量：固定25%两端、同样本5/20日IC及有效日规则敏感性。"""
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
from quantlab.research.conditional_returns import mean_interval, open_forward_return
from quantlab.research import price_split_momentum as split
from quantlab.research.step_efficiency import batch_ic

NAMES = {"M20": "20日累计收益", "mean_return": "全窗口平均日收益", "high_mean": "高价日平均收益",
         "low_mean": "低价日平均收益", "middle_mean": "中价日平均收益", "high_minus_low": "高价减低价",
         "difference_resid_M": "价差控制M后的残差"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plot_results(summary, annual, output):
    from plot_return_states import setup_font, save
    import matplotlib.pyplot as plt
    setup_font()
    names = list(NAMES)
    colors = ["#8996a4", "#b4bec5", "#c66b75", "#20898b", "#c2a87a", "#846ca9", "#658ab4"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.1), sharey=True)
    for ax, horizon in zip(axes, (5, 20)):
        part = summary[(summary.cohort == "strict20") & (summary.horizon == horizon)
                       & (summary.metric == "rank_ic")].set_index("factor").loc[names]
        mean, low, high = (part[key].to_numpy() for key in ("mean", "ci_low", "ci_high"))
        ax.bar([NAMES[name] for name in names], mean, color=colors)
        ax.errorbar(range(len(names)), mean, yerr=[mean-low, high-mean], fmt="none", color="#303b48", capsize=4)
        ax.axhline(0, linewidth=.8, color="#66727c")
        ax.set_title(f"未来{horizon}日 · 原始方向RankIC", loc="left")
        ax.tick_params(axis="x", labelrotation=35, labelsize=9)
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("平均RankIC（负值对应反转关系）")
    fig.suptitle("按过去20日价格高低切割动量：完整有效窗口，同股票同日期", fontsize=16)
    fig.text(.5, -.01, "高/低各5天；正负号未按结果翻转。误差线：41日移动区块bootstrap 95%区间。", ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .02, 1, .93))
    save(fig, output, "01_rank_ic")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, horizon in zip(axes, (5, 20)):
        part = annual[(annual.cohort == "strict20") & (annual.horizon == horizon)]
        table = part.pivot(index="factor", columns="year", values="rank_ic").reindex(names)
        bound = max(.01, np.nanmax(np.abs(table.to_numpy())))
        ax.imshow(table, cmap="RdBu_r", vmin=-bound, vmax=bound, aspect="auto")
        ax.set_xticks(range(len(table.columns)), table.columns)
        ax.set_yticks(range(len(names)), [NAMES[n] for n in names], fontsize=9)
        ax.set_title(f"未来{horizon}日 · 分年RankIC", loc="left")
        for i in range(len(names)):
            for j in range(len(table.columns)):
                value = table.iloc[i, j]
                ax.text(j, i, f"{value:.3f}", ha="center", va="center", color="white" if abs(value) > .65*bound else "#303b48")
    fig.tight_layout()
    save(fig, output, "02_annual")


def audit_scores(fields, features, formed, cohort):
    """直接从原价格逐列重算选定形成样本，不调用切割函数作对照。"""
    c, h, l, v, s = (fields[key] for key in ("close", "high", "low", "volume", "suspended"))
    rows = []
    positions = np.flatnonzero(formed.sum(axis=1).to_numpy() >= 200)[::20]
    for t in positions:
        date = c.index[t]
        codes = formed.columns[formed.iloc[t]][::max(1, int(formed.iloc[t].sum())//5)][:5]
        for code in codes:
            p = c[code].iloc[t-20:t+1]
            vol = v[code].iloc[t-20:t+1]
            sus = s[code].iloc[t-20:t+1]
            quoted = np.isfinite(p) & p.gt(0) & np.isfinite(vol) & vol.gt(0) & ~sus.fillna(True)
            ret = p/p.shift(1)-1
            prices = p.iloc[1:]
            hi, lo = h[code].iloc[t-19:t+1], l[code].iloc[t-19:t+1]
            good = (quoted & quoted.shift(1, fill_value=False)).iloc[1:]
            good &= np.isfinite(hi) & np.isfinite(lo) & lo.gt(0) & hi.gt(lo) & prices.ge(lo) & prices.le(hi)
            order = prices[good].sort_values(kind="stable").index
            k = max(1, int(len(order)*.25))
            reference = {"M20": p.iloc[-1]/p.iloc[0]-1, "mean_return": ret.loc[order].mean(),
                         "high_mean": ret.loc[order[-k:]].mean(), "low_mean": ret.loc[order[:k]].mean(),
                         "middle_mean": ret.loc[order[k:-k]].mean()}
            reference["high_minus_low"] = reference["high_mean"]-reference["low_mean"]
            error = max(abs(features[name].at[date, code]-expected) for name, expected in reference.items())
            if error > 1e-12:
                raise ValueError(f"独立标量复算失败：{date} {code} {error}")
            rows.append({"cohort": cohort, "date": date, "code": code, "n_effective": len(order), "max_error": error})
    return rows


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
    pool, pool_note = resolve_pool(market, source["pool"])
    if pool is None:
        pool = pd.DataFrame(True, index=market.dates, columns=market.codes)
    pool = pool.reindex(index=market.dates, columns=market.codes).fillna(False)
    horizons = (5, 20)
    dates = market.dates[20:-max(horizons)-1]
    targets = {h: open_forward_return(market.price("open", "hfq"), market.volume, market.suspended, h).reindex(dates) for h in horizons}
    labels_valid = np.isfinite(targets[5]) & np.isfinite(targets[20])
    kwargs = {"samples": 1000, "block_days": 41, "seed": 7}
    daily_rows, coverage_rows, audit_rows, correlations = [], [], [], []
    for cohort, min_valid in (("strict20", 20), ("paper10", 10)):
        print(f"[split] {cohort}: compute formation features", flush=True)
        features = split.split_momentum(fields, min_valid=min_valid)
        formed = pool.copy()
        for name in split.SIGNALS:
            formed &= np.isfinite(features[name])
        features["difference_resid_M"] = split.residualize_formed(features["high_minus_low"], features["M20"], formed)
        formed &= np.isfinite(features["difference_resid_M"])
        names = list(NAMES)
        for date in dates:
            members = formed.loc[date].to_numpy()
            n_formed = int(members.sum())
            n_valid = int((labels_valid.loc[date].to_numpy() & members).sum())
            coverage = n_valid/n_formed if n_formed else 0.
            scores = np.array([features[name].loc[date].to_numpy()[members] for name in names])
            prepared = []
            for horizon in horizons:
                y = targets[horizon].loc[date].where(labels_valid.loc[date]).to_numpy()[members]
                ic, ric = batch_ic(scores, y, min_samples=200, min_coverage=.8)
                prepared.append((horizon, ic, ric))
            usable = all(np.isfinite(a).all() and np.isfinite(b).all() for _, a, b in prepared)
            coverage_rows.append(dict(cohort=cohort, date=date, n_formed=n_formed, n_valid=n_valid,
                                      label_coverage=coverage, evaluated=usable))
            if not usable:
                continue
            for horizon, ic, ric in prepared:
                daily_rows.extend(dict(cohort=cohort, date=date, horizon=horizon, factor=name, ic=ic[j], rank_ic=ric[j],
                                       n_formed=n_formed, n_valid=n_valid, label_coverage=coverage) for j, name in enumerate(names))
        # 因子间相关性在形成样本计算，未来缺价不改变残差及分组。
        for name in names:
            base, candidate = features["M20"].where(formed).reindex(dates), features[name].where(formed).reindex(dates)
            correlations.append(pd.DataFrame({"date": dates, "cohort": cohort, "factor": name,
                                               "pearson_with_M": base.corrwith(candidate, axis=1).to_numpy(),
                                               "rank_with_M": base.rank(axis=1).corrwith(candidate.rank(axis=1), axis=1).to_numpy()}))
        audit_rows.extend(audit_scores(fields, features, formed, cohort))
        print(f"[split] {cohort}: {sum(r['cohort']==cohort for r in daily_rows)//(len(names)*len(horizons))} evaluated dates", flush=True)
    daily = pd.DataFrame(daily_rows)
    if daily.empty:
        raise ValueError("没有可评价共同样本")
    summary, contrasts = [], []
    for (cohort, horizon, name), part in daily.groupby(["cohort", "horizon", "factor"]):
        for metric in ("ic", "rank_ic"):
            summary.append(dict(cohort=cohort, horizon=horizon, factor=name, metric=metric,
                                **mean_interval(part.set_index("date")[metric].reindex(dates), **kwargs)))
    for (cohort, horizon), part in daily.groupby(["cohort", "horizon"]):
        for metric in ("ic", "rank_ic"):
            table = part.pivot(index="date", columns="factor", values=metric).reindex(dates)
            for candidate, baseline in ((name, "M20") for name in NAMES if name != "M20"):
                for sign in (1, -1):
                    contrasts.append(dict(cohort=cohort, horizon=horizon, metric=metric, candidate=candidate,
                                          baseline=baseline, fixed_sign=sign,
                                          **mean_interval(sign*(table[candidate]-table[baseline]), **kwargs)))
            contrasts.append(dict(cohort=cohort, horizon=horizon, metric=metric, candidate="high_mean", baseline="low_mean",
                                  fixed_sign=1, **mean_interval(table.high_mean-table.low_mean, **kwargs)))
    summary, contrasts = pd.DataFrame(summary), pd.DataFrame(contrasts)
    annual = daily.assign(year=daily.date.dt.year).groupby(["cohort", "horizon", "year", "factor"])[["ic", "rank_ic"]].mean().reset_index()
    correlation = pd.concat(correlations, ignore_index=True)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, table in (("daily", daily), ("summary", summary), ("annual", annual), ("contrasts", contrasts),
                        ("coverage", pd.DataFrame(coverage_rows)), ("factor_correlation", correlation),
                        ("independent_audit", pd.DataFrame(audit_rows))):
        table.to_csv(args.output/f"{name}.csv", index=False)
    plot_results(summary, annual, args.output)
    lines = ["# 价格切割20日动量", "", "固定N=20、两端各25%，按形成日收盘价排序，非未来价格；不搜索方向或参数。",
             "日收益r=C/C.shift(1)-1；高价/低价动量为相应日r均值，差值D=高价均值−低价均值。",
             "原始基线M20=C/C.shift(20)-1；另列全窗口日收益均值，区分切割与累乘/平均的定义差异。",
             "strict20要求20个有效日，每端5日；paper10至少10有效日，端点人数向下取整。",
             "有效日要求当前及上一日收盘正价正量且无停牌、当前最高价>最低价且收盘在区间内。",
             "形成日PIT三指数并集；共同未来标签为次日开盘起5/20日收益，两个期限使用同一评价股票和日期。",
             "候选控制M残差在形成日全体成员上以截面OLS拟合D~1+M20，完全不使用未来收益，不等于因果或全面中性化。",
             "正IC表示原始评分正向预测，负IC表示反转关系；没有依据全样本挑符号。", "",
             "![整体比较](01_rank_ic.png)", "", "| 样本 | 期限 | 因子 | IC | RankIC | RankIC 95%区间 | 日期数 |",
             "|---|---:|---|---:|---:|---|---:|"]
    for (cohort, horizon, name), part in summary.groupby(["cohort", "horizon", "factor"]):
        p = part.set_index("metric")
        row = p.loc["rank_ic"]
        lines.append(f"| {cohort} | {horizon} | {NAMES[name]} | {p.at['ic','mean']:.5f} | {row['mean']:.5f} | [{row.ci_low:.5f},{row.ci_high:.5f}] | {int(row.n_days)} |")
    lines += ["", "![分年比较](02_annual.png)", "", "## 限制", "",
              "- 原始方向固定；报告的负向候选配对比较也固定同时翻转基线和候选，不将历史最优方向当样本外结果。",
              "- 同日收盘价选择日收益会机械地改变收益分布；D可能包含波动率、路径、行业和市值信息。",
              "- 41日循环移动区块、1000次bootstrap、seed=7，保留完整交易日历缺口；未做多重比较校正。",
              "- paper10与strict20股票样本不同，只能比较各自内部的候选，不能直接归因于有效日门槛。",
              "- 这是已看过历史上的描述性研究，没有训练选方向或独立未见样本确认；分年结果也不等于新的独立检验。",
              "- 没有完整ST/上市60日门禁、交易成本及退市退出处理；标签仅控制进出端点报价，不能据此声称组合可交易。", ""]
    (args.output/"report.md").write_text("\n".join(lines), encoding="utf-8")
    manifest = {"source_run": str(args.source_run.resolve()), "source_manifest_sha256": sha(args.source_run/"manifest.json"),
                "input_sha256": source["input_sha256"], "pool": source["pool"], "pool_note": pool_note,
                "protocol": {"window": 20, "fraction": .25, "min_valid_cohorts": {"strict20": 20, "paper10": 10},
                             "horizons": horizons, "min_samples": 200, "min_label_coverage": .8,
                             "bootstrap": kwargs, "shared_labels_between_horizons": True, "sign_search": False},
                "code_sha256": {str(p): sha(p) for p in (Path(__file__), Path(split.__file__))},
                "outputs": {p.name: sha(p) for p in args.output.iterdir() if p.is_file()}}
    (args.output/"manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary[summary.metric.eq("rank_ic")].to_string(index=False), flush=True)
    print(f"[split] 完成 {args.output/'report.md'}", flush=True)


if __name__ == "__main__":
    main()
