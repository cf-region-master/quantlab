"""20日收益×趋势效率/收益集中度，运行方法见 docs/RETURN_STATE_EXPERIMENTS.md。"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantlab.config import ROOT  # noqa: E402
from quantlab.data.clean import MarketData  # noqa: E402
from quantlab.data.universe import resolve_pool, UNIVERSE_FILE, TRADE_DAYS_FILE  # noqa: E402
from quantlab.research import conditional_returns as research  # noqa: E402


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _number(value, scale=1.0):
    import pandas as pd
    return "—" if pd.isna(value) else f"{value * scale:.4f}"


def write_results(result: dict, output: Path, metadata: dict):
    output.mkdir(parents=True, exist_ok=True)
    for name in ("daily", "legs", "coverage", "summary", "contrasts"):
        result[name].to_csv(output / f"{name}.csv", index=False, float_format="%.10g")
    summary = result["summary"]
    state_names = {"all": "全样本基线", "low": "低", "mid": "中", "high": "高"}
    lines = [f"# {result['config']['lookback']}日收益的状态条件实验", "",
             f"持有期：{result['config']['horizon']}个交易日；参数和输入校验值见manifest.json。", "",
             "实验：趋势效率 efficiency、收益集中度 concentration；各状态按过去收益再分组。",
             "正RankIC/正赢家−输家收益差表示动量；负值表示反转。M为过去收益，未预先取负。", "",
             "| 状态变量 | 状态组 | 平均RankIC | 平均β | 赢家−输家（bp/持有期） | 有效收益差天数 | 标签覆盖率 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for row in summary.to_dict("records"):
        lines.append(f"| {row['experiment']} | {state_names[row['state']]} | "
                     f"{_number(row['rank_ic_mean'])} | {_number(row['beta_mean'])} | "
                     f"{_number(row['momentum_spread_mean'], 10000)} | "
                     f"{row['momentum_spread_n_days']} | {_number(row['label_coverage'], 100)}% |")
    lines += ["", "## 高状态减低状态：配对日期比较", "",
              "收益差对比单位为bp/持有期；RankIC对比为原始数值。", "",
              "| 状态变量 | 对比指标 | 平均差 | 95%区间下限 | 95%区间上限 | 配对天数 |",
              "|---|---|---:|---:|---:|---:|"]
    for row in result["contrasts"].to_dict("records"):
        scale = 10000 if row["metric"] == "momentum_spread" else 1
        lines.append(f"| {row['experiment']} | {row['metric']} | {_number(row['mean'], scale)} | "
                     f"{_number(row['ci_low'], scale)} | {_number(row['ci_high'], scale)} | {row['n_days']} |")
    lines += ["", "## 研究口径", "",
              "- 这是探索性条件统计，未训练状态切换策略，未检验独立留出期，也未控制市值和行业。",
              "- 每日分组在形成日确定；状态低/中/高和收益层均使用当日信息。相同值按股票代码稳定排序。",
              "- 特征使用完整历史窗口且要求正成交量、非停牌；全零收益路径记缺失。",
              "- 未来标签为t+1开盘至t+h+1开盘收益；未来不可用标签保持缺失，分组不重排。",
              "- 未来入口/出口的成交量和停牌状态仅用于标签可观测性审计，未用于形成日选股。",
              "- 缺失标签可能造成样本偏差；请同时检查coverage.csv与legs.csv，不能用覆盖率过滤证明无偏。",
              "- β为各日组内带截距OLS的斜率均值；β变化并不自动证明动量/反转方向切换。",
              "- 标签相互重叠，不连乘为净值、不年化；赢家−输家为研究价差，未计费用或融券可行性。",
              "- 95%区间采用循环移动区块bootstrap；有效天数少于max(10,2×区块长度)时不报告区间。",
              "- 多项比较属于探索性分析，区块长度是敏感性参数，不能据此宣称发现了可交易收益。",
              "- PIT池仅在形成日施加；后续离开股票池不会删除其价格或收益。",
              "- start/end限定形成日，预热与未来标签使用完整输入数据；尾部h+1日不进入成熟样本。", ""]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    manifest = {**metadata, "config": result["config"],
                "summary": json.loads(summary.to_json(orient="records")),
                "contrasts": json.loads(result["contrasts"].to_json(orient="records")),
                "outputs": {p.name: _sha(p) for p in sorted(output.iterdir()) if p.is_file()}}
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="20日收益×趋势效率/收益集中度，描述性研究")
    parser.add_argument("--clean-dir", type=Path, default=ROOT / "data" / "clean")
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "runs" / "return_states")
    parser.add_argument("--pool", choices=("index", "all"), default="index")
    parser.add_argument("--indices", nargs="+", choices=("csi300", "csi500", "csi1000"),
                        default=["csi300", "csi500", "csi1000"])
    parser.add_argument("--start", help="形成日起点；仍保留输入中的更早行情用于预热")
    parser.add_argument("--end", help="形成日终点；标签可使用此后行情")
    parser.add_argument("--lookback", type=int, default=20)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--min-samples", type=int, default=25, help="每个状态组最低截面样本数")
    parser.add_argument("--min-coverage", type=float, default=0.8)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--block-days", type=int, default=None, help="默认lookback+horizon+1")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)
    try:
        import numpy as np
        import pandas as pd
        cfg = research.ExperimentConfig(
            lookback=args.lookback, horizon=args.horizon, min_samples=args.min_samples,
            min_coverage=args.min_coverage, bootstrap_samples=args.bootstrap_samples,
            block_days=args.block_days if args.block_days is not None else args.lookback + args.horizon + 1,
            seed=args.seed)
        if args.start and args.end and pd.Timestamp(args.start) > pd.Timestamp(args.end):
            raise ValueError("start不得晚于end")
        if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
            raise ValueError(f"输出目录已存在且非空，请指定新的--output：{args.output}")
        market = MarketData(args.clean_dir)
        close, open_price = market.price("close", "hfq"), market.price("open", "hfq")
        spec = {"kind": args.pool, "indices": args.indices}
        mask, pool_note = resolve_pool(market, spec)
        if mask is None:
            mask = pd.DataFrame(True, index=close.index, columns=close.columns)
        else:
            mask = mask.reindex(index=close.index, columns=close.columns).fillna(False)
        result = research.run_experiments(
            close, open_price, market.volume, market.suspended, mask, cfg,
            start=args.start, end=args.end)
        for experiment in ("efficiency", "concentration"):
            grouped = result["daily"].query("experiment == @experiment and state != 'all'")
            if not grouped.momentum_spread.notna().any():
                raise ValueError(f"{experiment}没有有效的状态组收益差；检查样本数、覆盖率和区间")
        inputs = [args.clean_dir / name for name in (
            "open_raw.parquet", "high_raw.parquet", "low_raw.parquet", "close_raw.parquet",
            "adj_factor.parquet", "volume.parquet", "amount.parquet", "suspended.parquet",
            "benchmark.csv", "quality_report.json")]
        if args.pool == "index":
            inputs += [UNIVERSE_FILE, TRADE_DAYS_FILE]
        metadata = {"created_at": datetime.now(timezone.utc).isoformat(),
                    "runtime": {"python": sys.version, "pandas": pd.__version__, "numpy": np.__version__},
                    "pool": spec, "pool_note": pool_note, "start": args.start, "end": args.end,
                    "clean_dir": str(args.clean_dir.resolve()),
                    "input_sha256": {str(p.resolve()): _sha(p) for p in inputs},
                    "code_sha256": {str(p.relative_to(ROOT)): _sha(p) for p in (
                        Path(__file__), Path(research.__file__),
                        ROOT / "quantlab/data/clean.py", ROOT / "quantlab/data/universe.py")}}
        write_results(result, args.output, metadata)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[research] 无法执行：{exc}", file=sys.stderr)
        return 2
    print(f"[research] 完成：{args.output / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
