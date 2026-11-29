"""价格切割动量的形成日波动率暴露检查；保持主实验产物不变。"""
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
from quantlab.research.price_split_momentum import split_momentum, residualize_formed


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    p = args.run
    metadata = json.loads((p/"manifest.json").read_text())
    for path, digest in metadata["input_sha256"].items():
        if sha(path) != digest:
            raise ValueError(f"输入已变化：{path}")
    for name, digest in metadata["outputs"].items():
        if sha(p/name) != digest:
            raise ValueError(f"主产物已变化：{name}")
    source = json.loads((Path(metadata["source_run"])/"manifest.json").read_text())
    market = MarketData(source["clean_dir"])
    fields = {**market.fields_for("hfq"), "suspended": market.suspended}
    f = split_momentum(fields)
    pool, _ = resolve_pool(market, metadata["pool"])
    mask = pd.DataFrame(True, index=market.dates, columns=market.codes) if pool is None else pool.reindex(index=market.dates, columns=market.codes).fillna(False)
    mask &= np.isfinite(f["M20"])
    f["difference_resid_M"] = residualize_formed(f["high_minus_low"], f["M20"], mask)
    c = fields["close"]
    vol = (c/c.shift(1)-1).rolling(20, min_periods=20).std(ddof=1).where(mask)
    coverage = pd.read_csv(p/"coverage.csv", parse_dates=["date"])
    dates = pd.DatetimeIndex(coverage[(coverage.cohort == "strict20") & coverage.evaluated].date)
    rows = []
    for name in ("M20", "high_mean", "low_mean", "high_minus_low", "difference_resid_M"):
        a, b = f[name].where(mask).reindex(dates), vol.reindex(dates)
        rows.append(pd.DataFrame({"date": dates, "factor": name,
                                  "pearson_with_vol20": a.corrwith(b, axis=1).to_numpy(),
                                  "rank_with_vol20": a.rank(axis=1).corrwith(b.rank(axis=1), axis=1).to_numpy()}))
    exposure = pd.concat(rows, ignore_index=True)
    exposure.to_csv(p/"volatility_exposure.csv", index=False)
    extra = {"main_manifest_sha256": sha(p/"manifest.json"), "code_sha256": sha(Path(__file__)),
             "definition": "std20 of simple daily returns, ddof=1; correlations on formation cohort, not future labels",
             "extra_outputs": {"volatility_exposure.csv": sha(p/"volatility_exposure.csv")}}
    if (p/"interpretation.md").exists():
        extra["extra_outputs"]["interpretation.md"] = sha(p/"interpretation.md")
    (p/"followup_manifest.json").write_text(json.dumps(extra, ensure_ascii=False, indent=2), encoding="utf-8")
    print(exposure.groupby("factor")[["pearson_with_vol20", "rank_with_vol20"]].mean().to_string())


if __name__ == "__main__":
    main()
