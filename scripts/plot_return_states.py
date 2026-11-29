"""为收益路径实验生成中文图、年度表与补充审计；不修改原始实验产物。"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "quantlab-mpl"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "quantlab-cache"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

from quantlab.data.clean import MarketData
from quantlab.data.universe import resolve_pool
from quantlab.research.conditional_returns import equal_count_groups, mean_interval, path_features

EXPERIMENTS = [("efficiency", "趋势效率 E"), ("concentration", "收益集中度 H")]
STATES = ["low", "mid", "high"]
LABELS = ["低", "中", "高"]
COLORS = ["#20898b", "#e2a13d", "#cd5961"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def setup_font():
    path = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if path.exists():
        font_manager.fontManager.addfont(str(path))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=path).get_name()
    plt.rcParams.update({"font.size": 11, "axes.unicode_minus": False,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.facecolor": "white", "svg.fonttype": "none"})


def save(fig, output, name):
    for suffix in ("png", "svg"):
        fig.savefig(output / f"{name}.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def overview(summary, daily, config, output):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    for row, (experiment, title) in enumerate(EXPERIMENTS):
        table = summary[summary.experiment == experiment].set_index("state")
        for col, (metric, scale, ylabel) in enumerate([
                ("rank_ic", 1, "过去收益 M 的平均 RankIC"),
                ("reversal_spread", 10000, f"反转价差：输家 − 赢家（bp / {config['horizon']}日）")]):
            ax = axes[row, col]
            part = table.loc[STATES]
            mean = part[f"{metric}_mean"].to_numpy() * scale
            lower = part[f"{metric}_ci_low"].to_numpy() * scale
            upper = part[f"{metric}_ci_high"].to_numpy() * scale
            ax.bar(LABELS, mean, color=COLORS, width=.55, alpha=.9)
            ax.errorbar(np.arange(3), mean, yerr=[mean-lower, upper-mean],
                        color="#303b48", fmt="none", capsize=5, linewidth=1.4)
            ax.axhline(0, color="#687582", linewidth=.8)
            ax.axhline(table.loc["all", f"{metric}_mean"] * scale,
                       color="#596574", linestyle="--", linewidth=1.2, label="全样本基线")
            ax.set_title(f"{title} · {'排序关系' if col == 0 else '组合收益差'}", loc="left")
            ax.set_ylabel(ylabel)
            ax.set_xlabel("状态分组")
            ax.grid(axis="y", alpha=.18)
            ax.set_axisbelow(True)
            all_intervals = summary[[f"{metric}_ci_low", f"{metric}_ci_high", f"{metric}_mean"]].to_numpy() * scale
            low, high = min(0., float(np.nanmin(all_intervals))), max(0., float(np.nanmax(all_intervals)))
            pad = max((high-low)*.15, .001 if col == 0 else 1.)
            ax.set_ylim(low-pad, high+pad)
            for i, value in enumerate(mean):
                ax.annotate(f"{value:.4f}" if col == 0 else f"{value:.1f}", (i, value),
                            xytext=(18, 0), textcoords="offset points", va="center", fontsize=10)
            if row == col == 0:
                ax.legend(frameon=False, loc="upper left")
    fig.suptitle("两项状态实验：同时比较排序关系和收益差", fontsize=17, y=1.01)
    period = f"{daily.date.min().date()}—{daily.date.max().date()}，{daily.date.nunique()}个形成日"
    fig.text(.5, -.015, period + "；误差线为95%区块bootstrap区间。\n"
             "左图负值偏反转；右图正值偏反转。收益差未扣费，不能视作可实现净收益。",
             ha="center", fontsize=10, color="#4c5665")
    fig.tight_layout(h_pad=2.5, w_pad=3)
    save(fig, output, "01_state_comparison")


def heatmaps(legs, config, output):
    tables = [legs[(legs.experiment == experiment) & legs.state.isin(STATES)]
              .groupby(["state", "return_group"]).mean_forward_return.mean()
              .unstack("return_group").reindex(STATES) * 10000
              for experiment, _ in EXPERIMENTS]
    limit = max(1., max(float(np.nanmax(np.abs(t.to_numpy()))) for t in tables))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, (_, title), table in zip(axes, EXPERIMENTS, tables):
        im = ax.imshow(table.to_numpy(), cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit),
                       aspect="auto")
        ax.set_xticks(range(5), ["1\n过去跌最多", "2", "3", "4", "5\n过去涨最多"])
        ax.set_yticks(range(3), LABELS)
        ax.set_ylabel("状态分组")
        ax.set_title(title, loc="left", pad=12)
        for r in range(3):
            for c in range(5):
                value = table.iloc[r, c]
                ax.text(c, r, f"{value:+.1f}", ha="center", va="center",
                        color="white" if abs(value) > limit*.65 else "#202a35", fontsize=12)
        ax.spines[["left", "bottom"]].set_visible(False)
    fig.subplots_adjust(wspace=.25, bottom=.22, top=.78, right=.89)
    cax = fig.add_axes([.92, .24, .016, .5])
    fig.colorbar(im, cax=cax, label=f"未来{config['horizon']}日平均收益（bp）")
    fig.suptitle("分层收益：分别观察过去输家与赢家的后续表现", fontsize=16, y=.97)
    fig.text(.5, .02, f"每个状态组内按过去{config['lookback']}日收益独立分5层；等权、标签重叠、未扣费。\n"
             "单格收益含市场共同涨跌，不能单独当作超额收益。", ha="center", fontsize=10)
    save(fig, output, "02_return_layers")


def annual_plot(daily, config, output):
    d = daily.copy()
    d["year"] = d.date.dt.year
    annual = d.groupby(["experiment", "year", "state"])[["rank_ic", "beta", "reversal_spread"]].mean()
    annual.to_csv(output / "annual.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.9), sharey=True)
    for ax, (experiment, title) in zip(axes, EXPERIMENTS):
        table = annual.loc[experiment, "reversal_spread"].unstack("state") * 10000
        x = np.arange(len(table))
        for i, state in enumerate(STATES):
            values = table[state].to_numpy()
            ax.bar(x + (i-1)*.24, values, width=.23, color=COLORS[i], label=LABELS[i])
            for j, value in enumerate(values):
                ax.text(x[j]+(i-1)*.24, value+(1.2 if value >= 0 else -1.4), f"{value:.1f}",
                        ha="center", va="bottom" if value >= 0 else "top", fontsize=8)
        ax.plot(x, table["all"], "o--", color="#4a5662", linewidth=1.3, markersize=4, label="全样本")
        ax.axhline(0, color="#6c7681", linewidth=.8)
        ax.set_xticks(x, table.index.astype(str))
        ax.set_title(title, loc="left")
        ax.grid(axis="y", alpha=.18)
        ax.set_axisbelow(True)
    axes[0].set_ylabel(f"反转价差：输家 − 赢家（bp / {config['horizon']}日）")
    axes[1].legend(title="状态组", ncols=4, loc="upper right", frameon=False, fontsize=9)
    fig.suptitle("年度稳定性：比较各状态组的反转收益差", fontsize=16)
    fig.text(.5, -.01, "年度样本内均值，无置信区间；首尾年份可能只覆盖部分形成日。\n"
             "分年展示不等于独立样本外检验。", ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .03, 1, .92))
    save(fig, output, "03_annual_reversal")


def rolling_plot(daily, output):
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, sharey=True)
    for ax, (experiment, title) in zip(axes, EXPERIMENTS):
        table = daily[daily.experiment == experiment].pivot(index="date", columns="state", values="rank_ic")
        rolling = table.rolling(120, min_periods=120).mean()
        for i, state in enumerate(STATES):
            ax.plot(rolling.index, rolling[state], color=COLORS[i], label=LABELS[i], linewidth=1.5)
        ax.axhline(0, color="#586574", linewidth=.8)
        ax.set_title(title, loc="left")
        ax.set_ylabel("过去收益 M 的 RankIC")
        ax.grid(axis="y", alpha=.18)
    axes[0].legend(ncols=3, frameon=False, loc="lower left")
    axes[-1].xaxis.set_major_locator(mdates.YearLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.suptitle("120个形成日滚动均值：反转强度随市场阶段变化", fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, .95))
    save(fig, output, "04_rolling_rankic")


def feature_audit(metadata, daily, output):
    # 重新核对原始输入，避免将后来更新的行情混入旧实验解释。
    for path, expected in metadata["input_sha256"].items():
        if sha(path) != expected:
            raise ValueError(f"输入已变化，不能与原实验混合分析：{path}")
    market = MarketData(metadata["clean_dir"])
    config = metadata["config"]
    features = path_features(market.price("close", "hfq"), market.volume,
                             market.suspended, config["lookback"])
    mask, _ = resolve_pool(market, metadata["pool"])
    if mask is None:
        mask = pd.DataFrame(True, index=market.dates, columns=market.codes)
    mask = mask.reindex(index=market.dates, columns=market.codes).fillna(False)
    common = mask & np.isfinite(features["momentum"]) & np.isfinite(features["efficiency"]) & np.isfinite(features["concentration"])
    rows = []
    for date in sorted(daily.date.unique()):
        stocks = common.columns[common.loc[date]]
        m = features["momentum"].loc[date, stocks]
        for experiment, _ in EXPERIMENTS:
            z = features[experiment].loc[date, stocks]
            state_labels = equal_count_groups(z, 3)
            for i, state in enumerate(STATES, 1):
                members = state_labels.index[state_labels == i]
                if not len(members):
                    continue
                x = m.loc[members]
                buckets = equal_count_groups(x, config["return_groups"])
                rows.append({"date": date, "experiment": experiment, "state": state,
                             "momentum_std": x.std(ddof=0), "momentum_abs_median": x.abs().median(),
                             "state_mean": z.loc[members].mean(),
                             "winner_loser_past_return_gap":
                             x.reindex(buckets.index[buckets == config["return_groups"]]).mean()
                             - x.reindex(buckets.index[buckets == 1]).mean()})
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "feature_audit_daily.csv", index=False)
    summary = frame.groupby(["experiment", "state"])[[
        "momentum_std", "momentum_abs_median", "state_mean", "winner_loser_past_return_gap"]].mean()
    summary.to_csv(output / "feature_audit_summary.csv")
    return summary.reset_index().to_dict("records")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--feature-audit", action="store_true", help="使用原始行情补充状态组M分布审计")
    args = parser.parse_args()
    output = args.output or args.run_dir / "analysis"
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("输出目录须为空，请另设--output")
    metadata = json.loads((args.run_dir / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in metadata["outputs"].items():
        if sha(args.run_dir / name) != expected:
            parser.error(f"原实验产物校验失败：{name}")
    summary = pd.read_csv(args.run_dir / "summary.csv")
    daily = pd.read_csv(args.run_dir / "daily.csv", parse_dates=["date"])
    legs = pd.read_csv(args.run_dir / "legs.csv")
    setup_font()
    output.mkdir(parents=True, exist_ok=True)
    overview(summary, daily, metadata['config'], output)
    heatmaps(legs, metadata['config'], output)
    annual_plot(daily, metadata['config'], output)
    rolling_plot(daily, output)
    paired = []
    cfg = metadata["config"]
    for experiment, _ in EXPERIMENTS:
        table = daily[daily.experiment == experiment].pivot(index="date", columns="state", values="beta")
        dates = pd.read_csv(args.run_dir / "coverage.csv", parse_dates=["date"]).date
        difference = (table.high - table.low).reindex(dates)
        paired.append({"experiment": experiment, "metric": "beta_high_minus_low", **mean_interval(
            difference, samples=cfg["bootstrap_samples"], block_days=cfg["block_days"], seed=cfg["seed"])})
    pd.DataFrame(paired).to_csv(output / "paired_beta.csv", index=False)
    audit = feature_audit(metadata, daily, output) if args.feature_audit else None
    (output / "analysis_manifest.json").write_text(json.dumps({
        "source_manifest_sha256": sha(args.run_dir / "manifest.json"),
        "script_sha256": sha(__file__), "paired_beta": paired, "feature_audit": audit,
        "outputs": {p.name: sha(p) for p in sorted(output.iterdir()) if p.is_file()},
    }, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[analysis] 图表及补充统计已生成：{output}")


if __name__ == "__main__":
    main()
