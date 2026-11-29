"""验证并合并本地财报版本表；不覆盖旧公告版本，不下载或推断财报。"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from quantlab.data.financial_reports import REPORTS, VALUE_FIELDS, normalize_reports, read_reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--unit", choices=["yuan", "wan_yuan", "qian_yuan"], required=True,
                        help="输入金额单位：元、万元、千元；输出统一为元")
    args = parser.parse_args()
    incoming = read_reports(args.input)
    incoming[list(VALUE_FIELDS)] *= {"yuan": 1., "wan_yuan": 1e4, "qian_yuan": 1e3}[args.unit]
    if REPORTS.exists():
        incoming = pd.concat([read_reports(REPORTS), incoming], ignore_index=True)
    combined = normalize_reports(incoming)
    if combined.empty:
        parser.error("输入财报为空，不写入")
    REPORTS.parent.mkdir(parents=True, exist_ok=True)
    temporary = REPORTS.with_suffix(".tmp.parquet")
    combined.to_parquet(temporary, index=False)
    temporary.replace(REPORTS)
    print(f"已合并 {len(combined)} 条公告版本 / {combined.code.nunique()} 只股票 -> {REPORTS}")


if __name__ == "__main__":
    main()
