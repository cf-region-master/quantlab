"""独立抓取2026确认样本，保留2022—2025原始/清洗快照；凭证仅留运行内存。"""
from __future__ import annotations

import concurrent.futures as cf
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from scripts import fetch_data_tushare as source
from quantlab.config import ROOT
from quantlab.data.clean import build_clean
from quantlab.data.universe import UNIVERSE_FILE, TRADE_DAYS_FILE

START, END = "20251101", "20261127"
PIT_START, PIT_END = "20260101", "20260930"
BASE = ROOT/"data/research_2026"
CACHE, RAW, CLEAN = BASE/"cache", BASE/"raw", BASE/"clean"
LOCK, STOP = threading.Lock(), threading.Event()
NEXT_CALL = 0.
TOKEN = ""


def request(name, params, fields):
    global NEXT_CALL
    for attempt in range(5):
        if STOP.is_set():
            raise RuntimeError("下载已因其他请求失败停止")
        with LOCK:
            wait = max(0., NEXT_CALL-time.monotonic())
            if wait:
                time.sleep(wait)
            NEXT_CALL = time.monotonic()+.38
        try:
            result = source._post(name, TOKEN, params, fields, timeout=30)
        except Exception as error:
            if attempt == 4:
                raise RuntimeError(f"{name} network failure: {type(error).__name__}") from None
            time.sleep(min(30, 2**attempt*2))
            continue
        message = str(result.get("msg") or "").replace(TOKEN, "[REDACTED]")
        if result.get("code") != 0:
            if any(word in message for word in ("每分钟", "频率", "频次", "busy", "timeout")) and attempt < 4:
                time.sleep(30)
                continue
            raise RuntimeError(f"{name}: {message}")
        data = result.get("data") or {}
        return pd.DataFrame(data.get("items") or [], columns=data.get("fields") or [])
    raise RuntimeError("Unexpected exhausted attempts")


def cached(name, key, params, fields, codes=None):
    path = CACHE/f"{name}_{key}.parquet"
    receipt = path.with_suffix(".json")
    if path.exists() and receipt.exists():
        meta = json.loads(receipt.read_text())
        if meta["params"] != params or meta["sha256"] != source.sha256_file(path):
            raise RuntimeError(f"缓存参数/哈希不符：{path.name}")
        return path
    result = request(name, params, fields)
    if len(result) >= 6000:
        raise RuntimeError(f"{name}/{key}可能达到接口行数上限，需拆分请求，不能静默使用")
    if result.empty:
        raise RuntimeError(f"{name}/{key}返回空数据")
    if result.duplicated(["ts_code", "trade_date"]).any():
        raise RuntimeError(f"{name}/{key}重复键")
    if codes is not None:
        result = result[result.ts_code.isin(codes)].copy()
    if result.empty:
        raise RuntimeError(f"{name}/{key}没有请求范围内的股票")
    result.to_parquet(path, index=False)
    receipt.write_text(json.dumps({"api": name, "params": params, "fields": fields, "rows": len(result),
                                    "sha256": source.sha256_file(path), "fetched_at": datetime.now(timezone.utc).isoformat()},
                                   ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def main():
    global TOKEN
    source.API = "https://api.tushare.pro"
    TOKEN = source.load_token()
    CACHE.mkdir(parents=True, exist_ok=True)
    if (RAW/"manifest.json").exists() and (CLEAN/"quality_report.json").exists():
        print("[2026] 独立数据快照已存在，保留原快照。", flush=True)
        return
    codes, note = source.pit_union_codes(PIT_START, PIT_END)
    ts_codes = {source.to_ts_code(code) for code in codes}
    benchmark = cached("index_daily", "benchmark", {"ts_code": "000300.SH", "start_date": START, "end_date": END},
                       "ts_code,trade_date,open,high,low,close,vol")
    index = pd.read_parquet(benchmark)
    dates = sorted(index.trade_date.astype(str).unique())
    if dates[-1] < END or not any(d >= "20260101" for d in dates):
        raise RuntimeError("行情未覆盖请求末日或2026年")
    jobs = [("daily", date, {"trade_date": date}, "ts_code,trade_date,open,high,low,close,vol,amount", ts_codes) for date in dates]
    batch_size = min(20, max(1, 5500//len(dates)))
    for offset in range(0, len(codes), batch_size):
        batch = {source.to_ts_code(code) for code in codes[offset:offset+batch_size]}
        jobs.append(("adj_factor", f"batch{offset:04d}",
                     {"ts_code": ",".join(sorted(batch)), "start_date": START, "end_date": END},
                     "ts_code,trade_date,adj_factor", batch))
    print(f"[2026] {len(codes)} PIT symbols; {len(dates)} sessions; {len(jobs)} requests (cached resumable)", flush=True)
    paths = {"daily": [], "adj_factor": []}
    started = time.monotonic()
    with cf.ThreadPoolExecutor(max_workers=6) as executor:
        pending = {executor.submit(cached, *job): job[0] for job in jobs}
        try:
            for i, future in enumerate(cf.as_completed(pending), 1):
                paths[pending[future]].append(future.result())
                if i % 25 == 0 or i == len(jobs):
                    print(f"[2026] downloaded {i}/{len(jobs)}; elapsed={time.monotonic()-started:.0f}s", flush=True)
        except Exception:
            STOP.set()
            for future in pending:
                future.cancel()
            raise
    daily = pd.concat([pd.read_parquet(path) for path in paths["daily"]], ignore_index=True)
    adj = pd.concat([pd.read_parquet(path) for path in paths["adj_factor"]], ignore_index=True)
    if daily.duplicated(["ts_code", "trade_date"]).any() or adj.duplicated(["ts_code", "trade_date"]).any():
        raise RuntimeError("缓存合并后出现重复键")
    missing = set(zip(daily.ts_code, daily.trade_date))-set(zip(adj.ts_code, adj.trade_date))
    if missing:
        raise RuntimeError(f"{len(missing)}条行情缺少当日复权因子")
    for folder in ("stocks", "adj_factor", "index"):
        (RAW/folder).mkdir(parents=True, exist_ok=True)
    files = {}

    def record(path, rows):
        files[str(path.relative_to(RAW))] = {"sha256": source.sha256_file(path), "rows": rows}

    index["date"] = pd.to_datetime(index.trade_date, format="%Y%m%d").dt.strftime("%Y-%m-%d")
    index["volume"] = pd.to_numeric(index.vol)*100
    p = RAW/"index/000300.csv"
    index.sort_values("date")[["date", "open", "high", "low", "close", "volume"]].to_csv(p, index=False)
    record(p, len(index))
    p = RAW/"constituents.csv"
    pd.DataFrame({"code": codes}).to_csv(p, index=False)
    record(p, len(codes))
    grouped_adj = {code: frame for code, frame in adj.groupby("ts_code")}
    successful = []
    for ts_code, frame in daily.groupby("ts_code", sort=True):
        code = source.strip_code(ts_code)
        frame = frame.copy()
        frame["date"] = pd.to_datetime(frame.trade_date, format="%Y%m%d").dt.strftime("%Y-%m-%d")
        frame["volume"], frame["amount"] = pd.to_numeric(frame.vol)*100, pd.to_numeric(frame.amount)*1000
        frame["turnover"] = float("nan")
        p = RAW/"stocks"/f"{code}.csv"
        frame.sort_values("date")[["date", "open", "high", "low", "close", "volume", "amount", "turnover"]].to_csv(p, index=False)
        record(p, len(frame))
        factors = grouped_adj[ts_code].copy()
        factors["date"] = pd.to_datetime(factors.trade_date, format="%Y%m%d").dt.strftime("%Y-%m-%d")
        p = RAW/"adj_factor"/f"{code}.csv"
        factors.sort_values("date")[["date", "adj_factor"]].to_csv(p, index=False)
        record(p, len(factors))
        successful.append(code)
    manifest = {"created_at": datetime.now(timezone.utc).isoformat(), "source": "Tushare HTTPS daily/adj_factor/index_daily",
                "period": {"start": START, "end": END}, "formation_PIT_verified_range": [PIT_START, PIT_END],
                "universe_rule": note, "n_symbols_requested": len(codes), "n_symbols_downloaded": len(successful),
                "missing_symbols": sorted(set(codes)-set(successful)), "n_daily_rows": len(daily),
                "reference_sha256": {str(p): source.sha256_file(p) for p in (UNIVERSE_FILE, TRADE_DAYS_FILE)},
                "units": {"prices": "raw yuan", "volume": "shares", "amount": "yuan"}, "files": files}
    (RAW/"manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[2026] export complete: {len(successful)} symbols / {len(daily)} daily rows; cleaning isolated snapshot", flush=True)
    build_clean(RAW, CLEAN, {"start": START, "end": END})
    print(f"[2026] ready: {CLEAN}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        message = str(error).replace(TOKEN, "[REDACTED]") if TOKEN else str(error)
        print(f"[2026] failed: {type(error).__name__}: {message}", flush=True)
        raise SystemExit(1)
