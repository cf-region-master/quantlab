"""整理Project3高价态反转材料；核验既有探索，不产生未运行的实证结果。"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import yaml

from quantlab.config import ROOT, code_version
from quantlab.data.clean import MarketData
from quantlab.factors.high_price_reversal import factor

PROJECT = ROOT/"projects/project3_high_price_reversal"
RUNS = ROOT/"reports/runs"
SOURCES = {
    "price": RUNS/"price_split_momentum_2022_2025",
    "residual": RUNS/"high_price_reversal_residual_2022_2025",
    "correlation": RUNS/"reversal_factor_correlations_2022_2025",
    "confirmation": RUNS/"project3_confirmation_2026",
    "fractions": RUNS/"project3_fraction_sensitivity_2022_2025",
    "mechanism_history": RUNS/"high_price_mechanisms_2022_2025",
    "mechanism_2026": RUNS/"high_price_mechanisms_2026",
}
COPIES = {
    "price": {"summary.csv": "price_split_summary.csv", "contrasts.csv": "price_split_contrasts.csv",
              "annual.csv": "price_split_annual.csv", "01_rank_ic.png": "price_split_rank_ic.png",
              "02_annual.png": "price_split_annual.png"},
    "residual": {"summary.csv": "residual_summary.csv", "fits.csv": "residual_fits.csv",
                 "annual.csv": "residual_annual.csv", "group_summary.csv": "residual_groups.csv",
                 "01_residual_predictiveness.png": "residual_predictiveness.png",
                 "02_residual_groups.png": "residual_groups.png", "03_residual_annual.png": "residual_annual.png"},
    "correlation": {"summary.csv": "factor_correlations_summary.csv", "annual.csv": "factor_correlations_annual.csv",
                    "01_correlations.png": "factor_correlations.png"},
    "confirmation": {"summary.csv": "confirmation_summary.csv", "contrasts.csv": "confirmation_contrasts.csv",
                     "quarters.csv": "confirmation_quarters.csv", "fits.csv": "confirmation_fits.csv",
                     "group_summary.csv": "confirmation_groups.csv", "independent_audit.csv": "confirmation_scalar_audit.csv",
                     "pool_coverage_audit.csv": "confirmation_pool_coverage.csv", "pool_audit.json": "confirmation_pool_audit.json",
                     "user_turnover_source.csv": "user_turnover_source.csv",
                     "user_turnover_cost_estimates.csv": "user_turnover_cost_estimates.csv",
                     "followup_manifest.json": "confirmation_followup_manifest.json",
                     "01_oos_comparison.png": "confirmation_rank_ic.png", "02_oos_groups.png": "confirmation_groups.png"},
    "fractions": {"sensitivity.csv": "fraction_sensitivity.csv", "fraction_vs_25.csv": "fraction_vs_25.csv",
                  "annual.csv": "fraction_annual.csv", "independent_audit.csv": "fraction_scalar_audit.csv",
                  "followup_manifest.json": "fraction_followup_manifest.json",
                  "01_fraction_sensitivity.png": "fraction_sensitivity.png", "02_fraction_annual.png": "fraction_annual.png"},
    "mechanism_history": {"summary.csv": "mechanism_history_summary.csv", "contrasts.csv": "mechanism_history_contrasts.csv",
                          "age_daily.csv": "mechanism_history_age.csv", "fit_summary.csv": "mechanism_history_fits.csv",
                          "group_summary.csv": "mechanism_history_groups.csv", "independent_audit.csv": "mechanism_history_audit.csv"},
    "mechanism_2026": {"summary.csv": "mechanism_2026_summary.csv", "contrasts.csv": "mechanism_2026_contrasts.csv",
                       "age_daily.csv": "mechanism_2026_age.csv", "fit_summary.csv": "mechanism_2026_fits.csv",
                       "group_summary.csv": "mechanism_2026_groups.csv", "independent_audit.csv": "mechanism_2026_audit.csv"},
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sample_exports(evidence):
    market = MarketData(ROOT/"data/clean")
    dates = market.dates[:60]
    prices = {k: market.price(k, "hfq").reindex(dates) for k in ("open", "high", "low", "close")}
    volume, suspended = market.volume.reindex(dates), market.suspended.reindex(dates)
    valid = (np.isfinite(prices["close"]) & prices["close"].gt(0) & np.isfinite(volume)
             & volume.gt(0) & ~suspended & prices["high"].gt(prices["low"]))
    for panel in prices.values():
        valid &= np.isfinite(panel) & panel.gt(0)
    codes = sorted(valid.columns[valid.all(axis=0)].tolist())[:3]
    if len(codes) < 3:
        raise ValueError("核验小样本不足3只完整资产")
    fields = {**{k: v.reindex(columns=codes).copy() for k, v in prices.items()},
              "volume": volume.reindex(columns=codes).copy(), "suspended": suspended.reindex(columns=codes).copy()}
    quote = pd.concat([pd.DataFrame({"date": dates, "asset": code,
                                   **{k: v[code].to_numpy() for k, v in fields.items()}}) for code in codes], ignore_index=True)
    quote.to_csv(evidence/"quote_sample.csv", index=False)
    values = {"A_ordinary": -(fields["close"]/fields["close"].shift(20)-1), "B_high_price": factor(fields)}
    long = pd.concat([pd.DataFrame({"date": dates, "asset": code, "factor": name, "value": v[code].to_numpy()})
                      for name, v in values.items() for code in codes], ignore_index=True)
    long.to_csv(evidence/"factor_sample.csv", index=False)
    # 文件往返复算，同时用最小样本手算最高5日，防止只有可读表没有实际核验。
    restored = pd.read_csv(evidence/"quote_sample.csv", dtype={"asset": str}, parse_dates=["date"])
    rebuilt = {k: restored.pivot(index="date", columns="asset", values=k).reindex(index=dates, columns=codes) for k in fields}
    actual = factor(rebuilt)
    error = float(np.nanmax(np.abs(actual.to_numpy()-values["B_high_price"].to_numpy())))
    for code in codes:
        c = rebuilt["close"][code]
        r = c/c.shift(1)-1
        for t in range(20, len(dates)):
            order = c.iloc[t-19:t+1].sort_values(kind="stable").index[-5:]
            expected = -r.loc[order].mean()
            if abs(actual.iloc[t][code]-expected) > 1e-12:
                raise ValueError("小样本手算与正式因子不一致")
    if error > 1e-12:
        raise ValueError("CSV小样本复算不一致")
    check = {"codes": codes, "n_dates": len(dates), "n_quote_rows": len(quote), "n_factor_rows": len(long),
             "n_valid_factor_values": int(long.value.notna().sum()), "roundtrip_max_error": error,
             "scalar_high_day_checks": len(codes)*(len(dates)-20), "unit": "prices hfq, volume as loaded",
             "use": "本地真实行情核验小样本，不是独立评价样本"}
    (evidence/"sample_check.json").write_text(json.dumps(check, ensure_ascii=False, indent=2), encoding="utf-8")
    return check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="执行本主题相关的实现测试")
    args = parser.parse_args()
    evidence = PROJECT/"evidence"
    evidence.mkdir(parents=True, exist_ok=True)
    provenance = []
    for key, folder in SOURCES.items():
        metadata = json.loads((folder/"manifest.json").read_text())
        for path, digest in metadata["input_sha256"].items():
            if sha(path) != digest:
                raise ValueError(f"输入已变化：{path}")
        for name, digest in metadata["outputs"].items():
            if sha(folder/name) != digest:
                raise ValueError(f"来源结果已变化：{folder/name}")
        if key in ("confirmation", "fractions"):
            assert metadata["freeze_sha256"] == sha(PROJECT/"confirmation_2026_freeze.yaml")
            for path, digest in metadata["code_sha256"].items():
                if sha(path) != digest:
                    raise ValueError(f"本轮实现已变化：{path}")
            followup = json.loads((folder/"followup_manifest.json").read_text())
            assert followup["main_manifest_sha256"] == sha(folder/"manifest.json")
            assert followup["code_sha256"] == sha(ROOT/"scripts/summarize_project3_validation.py")
            assert followup["project_report_sha256"] == sha(PROJECT/"validation_2026_and_fraction.md")
            for name, digest in followup["extra_outputs"].items():
                if sha(folder/name) != digest:
                    raise ValueError(f"补充结果已变化：{folder/name}")
        selected = {**COPIES[key], "manifest.json": f"{key}_source_manifest.json"}
        for name, target in selected.items():
            shutil.copy2(folder/name, evidence/target)
            provenance.append({"artifact": target, "source": str((folder/name).relative_to(ROOT)), "sha256": sha(folder/name)})
    pd.DataFrame(provenance).to_csv(evidence/"provenance.csv", index=False)
    # 上游运行目录仅列举可核实的现存实验，不臆造完整人工试验次数。
    registry = []
    for folder in sorted(RUNS.iterdir()):
        if not (folder/"manifest.json").exists():
            continue
        meta = json.loads((folder/"manifest.json").read_text())
        count, note = None, "候选数不能仅由该manifest判定"
        if (folder/"candidates.csv").exists():
            count, note = len(pd.read_csv(folder/"candidates.csv")), "参数表行数；不等于独立假设或独立试验数"
        elif "ks" in meta:
            count, note = len(meta["ks"]), "系数网格；与其他基线可能重复"
        registry.append({"run": folder.name, "manifest_sha256": sha(folder/"manifest.json"),
                         "documented_grid_rows": count, "scope": "本主题" if folder in SOURCES.values() else "上游或关联探索",
                         "note": note})
    pd.DataFrame(registry).to_csv(evidence/"upstream_run_registry.csv", index=False)
    summary = pd.read_csv(evidence/"residual_summary.csv")
    contrasts = pd.read_csv(evidence/"price_split_contrasts.csv")
    fits = pd.read_csv(evidence/"residual_fits.csv")
    metrics = {"status": "fixed_definition_2026_prediction_complete_net_pending", "ABC_combination_net_results": None,
               "independent_confirmation": {
                   "formation_period": ["2026-01-05", "2026-09-30"], "n_dates": 181, "fixed_fraction": .25,
                   "primary_increment_interval_contains_zero": True,
                   "summary": pd.read_csv(evidence/"confirmation_summary.csv").to_dict("records"),
                   "contrasts": pd.read_csv(evidence/"confirmation_contrasts.csv").to_dict("records")},
               "historical_fraction_sensitivity": pd.read_csv(evidence/"fraction_sensitivity.csv").to_dict("records"),
               "mechanism_followup": {"status": "three_fixed_diagnostic_experiments_complete", "unseen_confirmation": False,
                                      "actual_net_portfolio_completed": False,
                                      "historical": pd.read_csv(evidence/"mechanism_history_summary.csv").to_dict("records"),
                                      "recheck_2026": pd.read_csv(evidence/"mechanism_2026_summary.csv").to_dict("records")},
               "R_squared": fits.groupby("model").r_squared.mean().to_dict(),
               "forecast": summary.to_dict("records"),
               "B_minus_A_rankic": contrasts[(contrasts.cohort == "strict20") & (contrasts.candidate == "high_mean")
                                             & (contrasts.baseline == "M20") & (contrasts.fixed_sign == -1)
                                             & (contrasts.metric == "rank_ic")].to_dict("records")}
    (evidence/"metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    check = sample_exports(evidence)
    if args.check:
        command = [sys.executable, "-m", "pytest", "tests/test_high_price_reversal.py", "tests/test_price_split_momentum.py",
                   "tests/test_cross_section_residual.py", "tests/test_reversal_correlations.py",
                   "tests/test_high_price_sensitivity.py", "tests/test_high_price_mechanisms.py", "-q"]
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        (evidence/"implementation_tests.txt").write_text("Command: "+" ".join(command)+"\n"+result.stdout+result.stderr, encoding="utf-8")
        if result.returncode:
            raise RuntimeError("实现测试失败，见evidence/implementation_tests.txt")
    protocol = yaml.safe_load((PROJECT/"protocol.yaml").read_text())
    assert protocol["historical_results_are_preregistered"] is False
    assert protocol["confirmation"]["ready_to_run"] is False
    spec = Path("/workspace/attachments/20ab021b-b262-4feb-aa34-6aceed30e288/CF2026_Project3.pdf")
    manifest = {"built_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(), "purpose": "P3选题和已有探索材料；非完整最终实证提交",
                "runtime": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__},
                "spec_pdf_sha256": sha(spec) if spec.exists() else None,
                "protocol_sha256": sha(PROJECT/"protocol.yaml"), "sample_validation": check,
                "code_sha256": code_version(),
                "files": {str(p.relative_to(PROJECT)): sha(p) for p in PROJECT.rglob("*") if p.is_file() and p.name != "build_manifest.json"}}
    (PROJECT/"build_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"project": str(PROJECT), "evidence_files": len(provenance), "sample": check,
                      "checks_run": args.check, "ABC_net_complete": False, "fixed_definition_prediction_evaluation_complete": True,
                      "primary_increment_statistically_confirmed": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
