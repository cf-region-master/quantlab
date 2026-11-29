"""整理2026确认结果、历史分割比例及用户换手成本说明，不重选参数。"""
from __future__ import annotations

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
from quantlab.data.universe import index_member_mask, load_trade_days
from quantlab.research.conditional_returns import mean_interval

PROJECT = ROOT/"projects/project3_high_price_reversal"
HISTORY = ROOT/"reports/runs/project3_fraction_sensitivity_2022_2025"
OOS = ROOT/"reports/runs/project3_confirmation_2026"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    for folder in (HISTORY, OOS):
        meta = json.loads((folder/"manifest.json").read_text())
        for name, digest in meta["outputs"].items():
            if sha(folder/name) != digest:
                raise ValueError(f"产物已变化：{folder/name}")
        for path, digest in meta["code_sha256"].items():
            if sha(path) != digest:
                raise ValueError(f"代码已变化：{path}")
    freeze = yaml.safe_load((PROJECT/"confirmation_2026_freeze.yaml").read_text())
    market = MarketData(ROOT/"data/research_2026/clean")
    dates = market.dates[(market.dates >= "2026-01-01") & (market.dates <= "2026-09-30")]
    expected_calendar = load_trade_days()
    expected_calendar = expected_calendar[(expected_calendar >= "2026-01-01") & (expected_calendar <= "2026-09-30")]
    if not dates.equals(expected_calendar):
        raise ValueError("独立基准行情与已验收2026日历不符")
    mask = index_member_mask(["csi300", "csi500", "csi1000"], dates=dates)
    expected = mask.sum(axis=1)
    missing = mask.loc[:, ~mask.columns.isin(market.codes)].sum(axis=1)
    if not expected.eq(1800).all() or not missing.eq(0).all():
        raise ValueError("2026形成日PIT池存在缺失")
    coverage = pd.DataFrame({"date": dates, "expected_PIT_assets": expected.to_numpy(),
                             "missing_quote_symbols": missing.to_numpy(), "all_requested_symbols_loaded": True})
    coverage.to_csv(OOS/"pool_coverage_audit.csv", index=False)
    # 原resolve_pool的899只缺行情说明指全历史出现过的成分代码，不是2026各形成日实际缺失。
    audit = {"calendar_matches_reference": True, "n_formation_dates": len(dates), "expected_daily_pool": 1800,
             "max_missing_symbols_during_formation": int(missing.max()),
             "pool_note_clarification": "主manifest中缺899只为全历史代码范围差异；2026形成日实际需要成分无缺失",
             "latest_formation": str(dates[-1].date()),
             "last_label_date": {str(h): str(market.dates[market.dates.get_loc(dates[-1])+h+1].date()) for h in (5, 20)}}
    summary, contrasts = pd.read_csv(OOS/"summary.csv"), pd.read_csv(OOS/"contrasts.csv")
    sensitivity = pd.read_csv(HISTORY/"sensitivity.csv")
    h_daily = pd.read_csv(HISTORY/"daily.csv", parse_dates=["date"])
    ratio_comparisons = []
    for horizon in (5, 20):
        table = h_daily[h_daily.horizon.eq(horizon)].pivot(index="date", columns="factor", values="rank_ic")
        for fraction in (.1, .2, .3, .4, .5, .75, 1.):
            name = f"B{int(fraction*100)}"
            ratio_comparisons.append({"horizon": horizon, "fraction": fraction, "baseline_fraction": .25,
                                      **mean_interval(table[name]-table.B25, samples=1000, block_days=41, seed=7)})
    pd.DataFrame(ratio_comparisons).to_csv(HISTORY/"fraction_vs_25.csv", index=False)
    turnover = freeze["turnover_user_supplied"]
    pd.DataFrame([{"factor": name, "one_way_turnover": turnover[key], "rebalance_sessions": 5,
                   "period": "2022-2025", "pool": "用户提供的全市场", "portfolio": "因子分层得分最高组",
                   "quantile_count": "未提供", "source": "用户本轮输入及澄清", "independently_recomputed": False}
                  for name, key in (("A普通反转", "ordinary"), ("B高价态反转", "improved"))]).to_csv(OOS/"user_turnover_source.csv", index=False)
    costs = pd.read_csv(OOS/"user_turnover_cost_estimates.csv")
    lines = ["# 2026固定定义验证、历史分割比例与换手成本", "",
             "## 1. 时间、冻结和样本口径", "",
             "本轮在查看2026因子结果之前保存confirmation_2026_freeze.yaml，沿用原窗口20日、最高25%（5天）、完整有效窗口。",
             "历史分割比例敏感性独立进行，不将历史最优比例回填2026主结果。A/B等权C也沿用此前项目方案，不搜索权重。",
             "2026行情独立拉取和清洗，不覆盖2022—2025原始或清洗快照。请求的1913只2026 PIT并集成分均取得行情，包含预热期共498267条日线。",
             "**确认形成日为2026-01-05至2026-09-30，共181日，不是截至11月底的完整今年回测。**",
             "原因是已验收PIT成分与参考日历只覆盖至9月30日，11月成分快照接口探测未取得数据，不能把空退出日期默认为之后永远不变。",
             "行情拉至11月27日仅用于预热/标签补齐；最后5/20日标签分别到10月15日/11月5日。",
             "逐日需要1800只PIT成分，实际缺失代码数为0；因子窗口质量过滤后平均约1775只，未来共同有效标签平均约1773只。",
             "主manifest沿用resolve_pool文字中的899只缺行情是全历史代码范围差异，不能解读为2026形成日池缺899只。",
             "用户提供的换手率来自2022—2025全市场分层最高组，与本次三指数PIT样本不同；两种口径分开报告。", "",
             "## 2. 2026固定25%版本结果", "",
             "| 方案 | 5日IC | 5日RankIC | 20日IC | 20日RankIC |", "|---|---:|---:|---:|---:|"]
    names = {"A": "普通反转A", "B25": "高价态反转B（固定25%）", "C_equal": "标准化等权C",
             "residual_R": "B对A的残差", "residual_R_vol": "B同时控制A和波动率后的残差"}
    for name, label in names.items():
        values = summary[summary.factor.eq(name)].set_index(["horizon", "metric"])["mean"]
        lines.append(f"| {label} | {values[5,'ic']:.5f} | {values[5,'rank_ic']:.5f} | {values[20,'ic']:.5f} | {values[20,'rank_ic']:.5f} |")
    lines += ["", "![2026比较](../../reports/runs/project3_confirmation_2026/01_oos_comparison.png)", "",
              "B和C的RankIC点估计高于A，但确认强度需看配对区间，不能只比较均值：", ""]
    for candidate in ("B25", "C_equal"):
        for horizon in (5, 20):
            row = contrasts[contrasts.candidate.eq(candidate) & contrasts.baseline.eq("A") & contrasts.horizon.eq(horizon) & contrasts.metric.eq("rank_ic")].iloc[0]
            lines.append(f"- {names[candidate]}减A，{horizon}日RankIC增量{row['mean']:.5f}，95%区间[{row.ci_low:.5f},{row.ci_high:.5f}]。")
    lines += ["", "预定主期限为5日：B−A、C−A的区间均包含0，不能宣布主检验确认稳定改善。",
              "补充20日期限C−A区间为正，但它是次要比较，不能事后把它改成主指标；区间未做多重比较校正。",
              "181个形成日、20日重叠标签及41日重采样区块使有效独立信息有限，置信区间较宽。",
              "B对A残差RankIC为0.04008/0.08137，控制波动率后降为−0.00208/0.00847，后两者区间均含0；低波动竞争解释在新数据上仍然存在。",
              "季度上，2026Q2的A/B 5日RankIC分别约−0.03444/−0.03312，Q3升至0.16634/0.18049，不能忽略市场状态变化。",
              "分组只是重叠标签的未扣费收益统计，不是实际净组合曲线；A/B/C净收益、换手及退市/停牌执行验证尚未补齐。", "",
              "## 3. 2022—2025年分割比例敏感性", "",
              "同一928日（2022-02-08至2025-12-02）、同样股票及标签；年末部分形成日因旧快照不足以补齐两个期限的标签而不纳入。所有比例保持反转方向，仅改变取最高收盘价多少天。", "",
              "| 比例 | 选取天数 | 5日RankIC | 20日RankIC |", "|---|---:|---:|---:|"]
    for fraction in sorted(sensitivity.fraction.unique()):
        part = sensitivity[sensitivity.fraction.eq(fraction)].set_index("horizon")
        lines.append(f"| {fraction:.0%} | {int(part.iloc[0].selected_days)} | {part.at[5,'rank_ic']:.5f} | {part.at[20,'rank_ic']:.5f} |")
    lines += ["", "普通反转基准对应0.03556/0.05061。100%切割是全窗口日收益负均值，不与累计收益取负完全相同。",
              "![分割比例](../../reports/runs/project3_fraction_sensitivity_2022_2025/01_fraction_sensitivity.png)", "",
              "20%—50%构成相对较宽的平台，25%不是唯一有效点。40%/50%历史点估计略高，不能据此宣称已经取得新的样本外最优参数。",
              "配对差异检验中，40%相对25%的5日RankIC增量为0.00136，95%区间[−0.00261,0.00530]；20日增量0.00272，区间[−0.00209,0.00782]。50%相对25%的两个期限区间也均包含0。",
              "10%只使用2日，指标较弱；75%/100%纳入更多价格状态，结果逐渐接近普通反转。这与信息稀释/估计噪声的解释相容，但未单独识别机制。",
              "本轮保留原25%主版本，历史网格属于已查看样本上的敏感性分析，所有8个比例都应记入搜索日志。", "",
              "## 4. 用户换手数据及条件成本估算", "",
              "来源：用户提供2022—2025年全市场因子分层最高组，5日调仓；A单边换手42.5%，B为59.7%，高17.2个百分点（约40.5%）。",
              "分层数、精确分母和逐期成交记录未提供；不声称本项目独立复算了这些数值。",
              "若换手率分母是账户净资产且买卖规模大致平衡，买/卖各单边费率c，则每次成本近似2c×单边换手率。",
              "| 买/卖各单边费率 | A每次成本 | B每次成本 | B额外成本 |", "|---|---:|---:|---:|"]
    for row in costs.itertuples(index=False):
        lines.append(f"| {row.one_way_fee*10000:.0f}bp | {row.ordinary_cost_per_5d_rebalance*10000:.2f}bp | {row.improved_cost_per_5d_rebalance*10000:.2f}bp | {row.extra_cost_per_5d_rebalance*10000:.2f}bp |")
    lines += ["", "按教学单边0.15%费率，B每5日调仓需额外覆盖约5.16bp成本；按243/5次线性累加约2.51个百分点/年。",
              "这是忽略复利、现金、买卖不平衡及换手变化的费用敏感性，不是实际年化净收益扣减；也没有额外计入滑点。",
              "全市场历史换手不能直接与三指数2026分组收益相减生成所谓实测净收益；需要相同组合、相同区间的实际成交与费用。", "",
              "## 5. 验证记录与P3状态", "",
              "历史比例1504条、2026固定比例40条独立标量复算最大误差均为0。2026交易日历与参考181日完全一致，各日成分要求1800只且无下载代码缺失。",
              "旧2022—2025输入哈希已核对，2026采用独立目录。附带freeze、input和code哈希，可复查主参数未根据今年结果改动。",
              "新增完成：固定定义新数据预测评价、A/B/C预测层对照、分割比例敏感性、历史用户换手数据记录和条件成本估算。",
              "仍缺：A/B/C实际净组合比较、实际成本压力测试与完整不可交易持仓/退市退出处理。P5仍需另设未查看区间，不能复用本次2026形成及标签期。", ""]
    report = PROJECT/"validation_2026_and_fraction.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    (OOS/"pool_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    for folder, files in ((HISTORY, ["fraction_vs_25.csv"]), (OOS, ["pool_coverage_audit.csv", "pool_audit.json", "user_turnover_source.csv"])):
        followup = {"main_manifest_sha256": sha(folder/"manifest.json"), "code_sha256": sha(Path(__file__)),
                    "extra_outputs": {name: sha(folder/name) for name in files}, "project_report_sha256": sha(report)}
        (folder/"followup_manifest.json").write_text(json.dumps(followup, ensure_ascii=False, indent=2), encoding="utf-8")
    print('Project report:', report)
    print('Pool/calendar audit:', audit)
    print(pd.DataFrame(ratio_comparisons).to_string(index=False))


if __name__ == "__main__":
    main()
