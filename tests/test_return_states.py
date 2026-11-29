"""收益路径实验：公式/时间对齐/缺失审计/真实CLI路径的合成数据验证。"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from quantlab.research.conditional_returns import (
    ExperimentConfig, _state_row, equal_count_groups, mean_interval,
    open_forward_return, path_features, run_experiments,
)


def market_frames(days=110, stocks=90):
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2023-01-02", periods=days)
    codes = [f"{i:06d}" for i in range(stocks)]
    close = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, .02, (days, stocks)), axis=0)),
                         index=dates, columns=codes)
    volume = pd.DataFrame(1_000_000., index=dates, columns=codes)
    suspended = pd.DataFrame(False, index=dates, columns=codes)
    return close, volume, suspended


def test_efficiency_and_concentration_exact_and_zero_path():
    logs = np.column_stack([np.repeat(.01, 20), np.r_[np.zeros(19), .2], np.zeros(20)])
    close = pd.DataFrame(np.exp(np.vstack([np.zeros(3), np.cumsum(logs, axis=0)])),
                         columns=["smooth", "jump", "flat"])
    volume = close * 0 + 100
    suspended = close.astype(bool) & False
    f = path_features(close, volume, suspended)
    assert f["efficiency"].iloc[-1]["smooth"] == pytest.approx(1)
    assert f["efficiency"].iloc[-1]["jump"] == pytest.approx(1)
    assert f["concentration"].iloc[-1]["smooth"] == pytest.approx(.05)
    assert f["concentration"].iloc[-1]["jump"] == pytest.approx(1)
    assert np.isnan(f["efficiency"].iloc[-1]["flat"])
    assert np.isnan(f["concentration"].iloc[-1]["flat"])
    assert f["momentum"].iloc[-1]["jump"] == pytest.approx(np.exp(.2) - 1)


def test_full_history_and_no_future_feature_leakage():
    close, volume, suspended = market_frames()
    original = path_features(close, volume, suspended)
    modified = close.copy()
    modified.iloc[61:] *= 10
    for key, frame in path_features(modified, volume, suspended).items():
        pd.testing.assert_frame_equal(frame.iloc[:61], original[key].iloc[:61])
    volume.iloc[59, 0] = 0
    missing = path_features(close, volume, suspended)
    assert np.isnan(missing["efficiency"].iloc[60, 0])
    assert np.isnan(missing["concentration"].iloc[60, 0])


def test_forward_return_is_next_open_to_h_plus_one_open():
    p = pd.DataFrame({"A": np.arange(10., 20.)})
    volume = p * 0 + 100
    suspended = p.astype(bool) & False
    y = open_forward_return(p, volume, suspended, 5)
    assert y.iloc[0, 0] == pytest.approx(16 / 11 - 1)
    assert y.iloc[-6:].isna().all().all()
    suspended.iloc[6, 0] = True
    assert np.isnan(open_forward_return(p, volume, suspended, 5).iloc[0, 0])


def test_missing_future_labels_never_change_formation_groups():
    cfg = ExperimentConfig(min_samples=5, min_leg_samples=1, min_coverage=.5)
    m = pd.Series(np.arange(10.), index=list("ABCDEFGHIJ"))
    y = m / 100
    _, before = _state_row(m, y, cfg)
    y.loc[["A", "J"]] = np.nan
    _, after = _state_row(m, y, cfg)
    assert [x["n_formed"] for x in before] == [2] * 5
    assert [x["n_formed"] for x in after] == [2] * 5
    assert after[0]["mean_forward_return"] == pytest.approx(.01)  # B，而不是重排后的B+C
    assert after[0]["coverage"] == pytest.approx(.5)
    assert after[-1]["n_valid"] == 1
    y.loc["B"] = np.inf
    _, invalid = _state_row(m, y, cfg)
    assert invalid[0]["n_valid"] == 0
    assert np.isnan(invalid[0]["mean_forward_return"])


@pytest.mark.parametrize("slope", [.1, -.1])
def test_beta_ic_and_spread_sign(slope):
    m = pd.Series(np.linspace(-.2, .2, 30))
    row, _ = _state_row(m, .03 + slope * m, ExperimentConfig())
    assert row["beta"] == pytest.approx(slope)
    assert row["rank_ic"] == pytest.approx(np.sign(slope))
    assert np.sign(row["momentum_spread"]) == np.sign(slope)
    assert row["reversal_spread"] == -row["momentum_spread"]


def test_stable_ties_and_insufficient_state_variation():
    values = pd.Series([1., 1., 2., 2., 3., 3.], index=list("FEDCBA"))
    a = equal_count_groups(values, 3).sort_index()
    b = equal_count_groups(values.iloc[::-1], 3).sort_index()
    pd.testing.assert_series_equal(a, b)
    assert equal_count_groups(pd.Series([1.] * 100), 3).empty


def test_pit_pool_interval_union_with_pandas_copy_on_write(monkeypatch):
    from quantlab.data import universe

    dates = pd.bdate_range("2024-01-01", periods=5)
    intervals = pd.DataFrame({
        "index": ["csi300", "csi300", "csi500"],
        "symbol": ["000001", "000001", "000002"],
        "start": pd.to_datetime(["2024-01-01", "2024-01-04", "2024-01-03"]),
        "end": pd.to_datetime(["2024-01-03", "2024-01-06", "2024-01-04"]),
    })
    monkeypatch.setattr(universe, "load_universe_intervals", lambda: intervals)
    monkeypatch.setattr(universe, "load_trade_days", lambda: dates)
    mask = universe.index_member_mask(["csi300", "csi500"], dates=dates)
    assert mask["000001"].tolist() == [True, True, False, True, True]
    assert mask["000002"].tolist() == [False, False, True, False, False]


def test_runner_baseline_coverage_and_pool_at_formation():
    close, volume, suspended = market_frames()
    mask = suspended.copy() | True
    cfg = ExperimentConfig(min_samples=10, bootstrap_samples=20)
    first = run_experiments(close, close, volume, suspended, mask, cfg)
    assert set(first["summary"].experiment) == {"efficiency", "concentration"}
    assert set(first["summary"].state) == {"all", "low", "mid", "high"}
    assert first["coverage"].iloc[0].n_feature_valid == 0
    assert first["daily"].date.max() == close.index[-7]
    assert first["daily"].coverage.eq(1).all()
    # 未来离池不能删除形成日已确定股票的后续标签。
    mask.iloc[50:] = False
    second = run_experiments(close, close, volume, suspended, mask, cfg)
    pd.testing.assert_frame_equal(
        first["legs"].query("date < @close.index[50]").reset_index(drop=True),
        second["legs"].reset_index(drop=True))


def test_bootstrap_repeatable_and_short_sample_has_no_interval():
    values = pd.Series(np.linspace(-.01, .01, 90))
    args = dict(samples=50, block_days=26, seed=7)
    assert mean_interval(values, **args) == mean_interval(values, **args)
    out = mean_interval(values.iloc[:20], **args)
    assert out["ci_low"] is None and out["ci_high"] is None
    assert out["n_days"] == 20


def write_clean_fixture(path):
    close, volume, suspended = market_frames()
    path.mkdir()
    for field in ("open", "high", "low", "close"):
        close.to_parquet(path / f"{field}_raw.parquet")
    (close * 0 + 1).to_parquet(path / "adj_factor.parquet")
    volume.to_parquet(path / "volume.parquet")
    (volume * close).to_parquet(path / "amount.parquet")
    suspended.to_parquet(path / "suspended.parquet")
    pd.DataFrame({"date": close.index, "close": close.iloc[:, 0]}).to_csv(
        path / "benchmark.csv", index=False)
    (path / "quality_report.json").write_text('{"synthetic_test_fixture": true}', encoding="utf-8")


def test_cli_end_to_end_and_no_overwrite(tmp_path):
    root = Path(__file__).resolve().parents[1]
    clean, output = tmp_path / "synthetic_clean", tmp_path / "synthetic_results"
    write_clean_fixture(clean)
    cmd = [sys.executable, str(root / "scripts/research_return_states.py"),
           "--clean-dir", str(clean), "--pool", "all", "--output", str(output),
           "--min-samples", "10", "--bootstrap-samples", "20"]
    run = subprocess.run(cmd, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert (output / "report.md").exists()
    metadata = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert metadata["config"]["horizon"] == 5
    assert metadata["input_sha256"]
    assert len(metadata["summary"]) == 8
    summary_before = (output / "summary.csv").read_bytes()
    rerun = subprocess.run(cmd, capture_output=True, text=True)
    assert rerun.returncode == 2
    assert (output / "summary.csv").read_bytes() == summary_before
    missing_output = tmp_path / "no_results"
    missing = subprocess.run(
        [sys.executable, str(root / "scripts/research_return_states.py"),
         "--clean-dir", str(tmp_path / "missing"), "--output", str(missing_output)],
        capture_output=True, text=True)
    assert missing.returncode == 2
    assert not missing_output.exists()
