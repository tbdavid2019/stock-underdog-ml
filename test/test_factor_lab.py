"""Unit and integration tests for backtest.metrics.compute_mean_hac_tstat and backtest.factor_lab."""
from __future__ import annotations

from contextlib import redirect_stdout
from datetime import date, datetime, time as dtime, timedelta, timezone
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from backtest.factor_lab import (
    _compute_forward_return,
    estimate_rolling_market_beta,
    evaluate_factor_panel,
    neutralize_factor_cross_section,
    run_factor_lab,
)
from backtest.metrics import compute_mean_hac_tstat
from backtest.regime_allocator import RegimeAllocatorSpec
from core.market_calendar import MarketCalendar
from data.covariate_store import CovariateStore
from data.covariates import Observation
from data.duckdb_manager import DuckDBManager
from scripts.run_factor_lab import main as run_factor_lab_cli_main

UTC = timezone.utc


def _trading_days(start: date, count: int) -> list[date]:
    days: list[date] = []
    cur = start
    while len(days) < count:
        if cur.weekday() < 5:
            days.append(cur)
        cur += timedelta(days=1)
    return days


def _make_bar(
    bar_date: date,
    open_px: float,
    close_px: float,
    *,
    adj_open: float | None = None,
    adj_close: float | None = None,
    suspended: bool = False,
    delisted_date: date | None = None,
    delist_return: float | None = None,
    ingested_at: datetime | None = None,
) -> dict:
    return {
        "date": bar_date,
        "raw_open": float(open_px),
        "raw_close": float(close_px),
        "adj_open": float(adj_open) if adj_open is not None else float(open_px),
        "adj_close": float(adj_close) if adj_close is not None else float(close_px),
        "suspended": suspended,
        "delisted_date": delisted_date,
        "delist_return": delist_return,
        "ingested_at": ingested_at,
    }


def _build_panel_from_daily_returns(
    tickers: list[str],
    days: list[date],
    daily_rets_by_ticker: dict[str, list[float]],
    *,
    base_px: float = 100.0,
) -> dict[str, list[dict]]:
    bars: dict[str, list[dict]] = {}
    for tk in tickers:
        px = base_px
        tk_rows: list[dict] = []
        for idx, d in enumerate(days):
            r = daily_rets_by_ticker[tk][idx]
            open_px = px
            close_px = px * (1.0 + r)
            tk_rows.append(_make_bar(d, open_px=open_px, close_px=close_px))
            px = close_px
        bars[tk] = tk_rows
    return bars


class TestComputeMeanHacTstat(unittest.TestCase):
    def test_analytical_newey_west_and_guards(self):
        rng = np.random.default_rng(101)
        n = 80
        eps = rng.normal(0.0, 0.02, size=n)
        x = np.zeros(n, dtype=np.float64)
        x[0] = 0.015 + eps[0]
        for i in range(1, n):
            x[i] = 0.015 + 0.65 * (x[i - 1] - 0.015) + eps[i]

        max_lag = 5
        res = compute_mean_hac_tstat(x.tolist(), max_lag=max_lag)
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["n_obs"], n)
        self.assertEqual(res["max_lag"], max_lag)

        # Analytical Newey-West Bartlett HAC variance of sample mean
        mean_x = float(np.mean(x))
        u = x - mean_x
        omega = float(np.dot(u, u))
        for lag in range(1, max_lag + 1):
            w = 1.0 - lag / (max_lag + 1.0)
            omega += 2.0 * w * float(np.dot(u[lag:], u[:-lag]))
        se_hac_expected = math.sqrt(omega / (n * n))
        t_expected = mean_x / se_hac_expected
        p_expected = math.erfc(abs(t_expected) / math.sqrt(2.0))

        self.assertAlmostEqual(res["mean"], mean_x, places=12)
        self.assertAlmostEqual(res["se_hac"], se_hac_expected, places=12)
        self.assertAlmostEqual(res["t_stat"], t_expected, places=10)
        self.assertAlmostEqual(res["p_value"], p_expected, places=12)
        # Positive autocorrelation inflates SE relative to naive IID SE
        naive_se = float(np.std(x, ddof=1) / math.sqrt(n))
        self.assertGreater(res["se_hac"], naive_se)
        json.dumps(res, allow_nan=False)

        # Sample size guard: N < max(30, max_lag + 3)
        res_short = compute_mean_hac_tstat(x[:15].tolist(), max_lag=19)
        self.assertEqual(res_short["status"], "insufficient_samples")
        self.assertIsNone(res_short["t_stat"])
        self.assertIsNone(res_short["p_value"])
        self.assertFalse(res_short["is_statistically_significant"])
        json.dumps(res_short, allow_nan=False)

        # Boundary: N=30, max_lag=28 requires 31 -> insufficient_samples
        res_boundary = compute_mean_hac_tstat(x[:30].tolist(), max_lag=28)
        self.assertEqual(res_boundary["status"], "insufficient_samples")

        # Zero variance guard
        res_const = compute_mean_hac_tstat([0.05] * 40, max_lag=3)
        self.assertEqual(res_const["status"], "degenerate_zero_variance")
        self.assertIsNone(res_const["t_stat"])
        self.assertEqual(res_const["p_value"], 1.0)
        self.assertFalse(res_const["is_statistically_significant"])
        json.dumps(res_const, allow_nan=False)

        # Invalid arguments
        with self.assertRaises(ValueError):
            compute_mean_hac_tstat(x.tolist(), max_lag=-1)
        with self.assertRaises(ValueError):
            compute_mean_hac_tstat([0.1, float("nan")] * 20, max_lag=1)
        with self.assertRaises(ValueError):
            compute_mean_hac_tstat([0.1, None] * 20, max_lag=1)  # type: ignore[list-item]

    def test_session_indices_hac_uses_actual_trading_distances(self):
        rng = np.random.default_rng(303)
        n = 50
        x = 0.02 + rng.normal(0.0, 0.05, size=n)

        # Contiguous session_indices matches default behavior exactly
        res_default = compute_mean_hac_tstat(x.tolist(), max_lag=4)
        res_contig = compute_mean_hac_tstat(x.tolist(), max_lag=4, session_indices=list(range(n)))
        self.assertAlmostEqual(res_default["se_hac"], res_contig["se_hac"], places=12)
        self.assertAlmostEqual(res_default["t_stat"], res_contig["t_stat"], places=12)

        # Gapped trading sessions: pairs jump by 3 after i=20, so lag-1 only pairs true distance-1 sessions
        gapped_indices = [i if i < 20 else i + 5 for i in range(n)]
        res_gapped = compute_mean_hac_tstat(x.tolist(), max_lag=4, session_indices=gapped_indices)

        mean_x = float(np.mean(x))
        u = x - mean_x
        omega = float(np.dot(u, u))
        for lag in range(1, 5):
            w = 1.0 - lag / 5.0
            pair_sum = sum(
                float(u[i] * u[j])
                for i in range(n)
                for j in range(i + 1, n)
                if gapped_indices[j] - gapped_indices[i] == lag
            )
            omega += 2.0 * w * pair_sum
        se_expected = math.sqrt(omega / float(n * n))
        self.assertAlmostEqual(res_gapped["se_hac"], se_expected, places=12)
        self.assertNotAlmostEqual(res_gapped["se_hac"], res_default["se_hac"], places=10)

        # Invalid session_indices guards
        with self.assertRaises(ValueError):
            compute_mean_hac_tstat(x.tolist(), max_lag=2, session_indices=list(range(n - 1)))
        with self.assertRaises(ValueError):
            bad_dup = list(range(n))
            bad_dup[5] = bad_dup[4]
            compute_mean_hac_tstat(x.tolist(), max_lag=2, session_indices=bad_dup)
        with self.assertRaises(ValueError):
            bad_bool = list(range(n))
            bad_bool[0] = True  # type: ignore[assignment]
            compute_mean_hac_tstat(x.tolist(), max_lag=2, session_indices=bad_bool)


class TestFactorLabCore(unittest.TestCase):
    def test_monotonic_factor_with_ties_hac_and_family_fdr(self):
        rng = np.random.default_rng(2026)
        days = _trading_days(date(2024, 1, 2), 90)
        tickers = [f"T{i:02d}" for i in range(12)]

        # True signal drives forward returns; factor_alpha has ties and high correlation
        factor_panel: dict[str, dict[date, dict[str, float]]] = {"alpha_tied": {}, "noise": {}}
        daily_rets = {tk: [0.0] * len(days) for tk in tickers}

        # Persistent tied factor (updates slowly via AR(1) latent signal) driving t+1..t+5 returns
        latent = rng.normal(0.0, 1.0, size=len(tickers))
        for t_idx in range(len(days) - 6):
            d_t = days[t_idx]
            latent = 0.90 * latent + rng.normal(0.0, 0.3, size=len(tickers))
            order = np.argsort(latent)
            scores_alpha: dict[str, float] = {}
            scores_noise: dict[str, float] = {}
            for rank_pos, tk_idx in enumerate(order):
                tk = tickers[int(tk_idx)]
                tied_bucket = float(rank_pos // 2 + 1)
                scores_alpha[tk] = tied_bucket
                scores_noise[tk] = float(rng.normal(0.0, 1.0))
                edge = (tied_bucket - 3.5) * 0.003
                daily_rets[tk][t_idx + 1] = edge + float(rng.normal(0.0, 0.001))
            factor_panel["alpha_tied"][d_t] = scores_alpha
            factor_panel["noise"][d_t] = scores_noise

        bars = _build_panel_from_daily_returns(tickers, days, daily_rets)
        report = run_factor_lab(
            factor_panel=factor_panel,
            bars_by_ticker=bars,
            horizons=(5,),
            research_family_id="fam_01",
        )
        json.dumps(report, allow_nan=False)

        trial = report["summary"]["trials"]["alpha_tied|h=5"]
        self.assertGreater(trial["mean_rank_ic"], 0.5)
        self.assertGreater(trial["ic_ir"], 1.0)
        self.assertEqual(trial["hac"]["status"], "ok")
        self.assertIsNotNone(trial["hac"]["t_stat"])
        self.assertLess(trial["bh_fdr_p_value"], 0.05)
        self.assertEqual(report["trials_tested"], 2)
        self.assertEqual(report["family_trials_tested"], 2)
        self.assertFalse(report["no_oos_parameter_selection"])

        # Subsequent run in same family passes prior run's raw p-values without double-counting
        report2 = run_factor_lab(
            factor_panel={"alpha_tied": factor_panel["alpha_tied"]},
            bars_by_ticker=bars,
            horizons=(5,),
            research_family_id="fam_01",
            prior_family_pvalues=report["run_pvalues"],
            family_correction_version=2,
        )
        self.assertEqual(report2["trials_tested"], 1)
        self.assertEqual(report2["family_trials_tested"], 3)
        self.assertEqual(len(report2["run_pvalues"]), 1)
        json.dumps(report2, allow_nan=False)

    def test_insufficient_samples_h20_n15_and_constant_factor_guards(self):
        days = _trading_days(date(2024, 3, 1), 36)
        tickers = [f"S{i:02d}" for i in range(8)]
        daily_rets = {
            tk: [0.0005 * (tk_idx + 1) + 0.0002 * ((i % 3) - 1) for i in range(len(days))]
            for tk_idx, tk in enumerate(tickers)
        }
        bars = _build_panel_from_daily_returns(tickers, days, daily_rets)

        # Only 15 decision days for H=20 -> insufficient_samples in HAC
        factor_panel = {
            "short_alpha": {
                days[t]: {tk: float(idx) for idx, tk in enumerate(tickers)}
                for t in range(15)
            },
            "const_alpha": {
                days[t]: {tk: 1.0 for tk in tickers}
                for t in range(15)
            },
        }
        report = evaluate_factor_panel(
            factor_panel=factor_panel,
            bars_by_ticker=bars,
            horizons=(20,),
        )
        json.dumps(report, allow_nan=False)

        short_t = report["summary"]["trials"]["short_alpha|h=20"]
        self.assertEqual(short_t["n_ic_obs"], 15)
        self.assertEqual(short_t["hac"]["status"], "insufficient_samples")
        self.assertIsNone(short_t["hac"]["t_stat"])
        self.assertIsNone(short_t["hac"]["p_value"])
        self.assertFalse(short_t["is_statistically_significant_hac"])
        self.assertFalse(short_t["is_statistically_significant_fdr"])

        const_t = report["summary"]["trials"]["const_alpha|h=20"]
        self.assertEqual(const_t["n_ic_obs"], 0)
        self.assertEqual(const_t["hac"]["status"], "insufficient_samples")
        self.assertIsNone(const_t["mean_rank_ic"])

    def test_jegadeesh_titman_h20_no_overcompounding_and_small_universe_downgrade(self):
        days = _trading_days(date(2024, 1, 2), 65)
        # 6 tickers (< 2 * 5) -> auto-downgrade to 3 quantiles
        tickers = ["A1", "A2", "B1", "B2", "C1", "C2"]
        ret_map = {
            "A1": -0.002,
            "A2": -0.002,
            "B1": 0.001,
            "B2": 0.001,
            "C1": 0.004,
            "C2": 0.004,
        }
        daily_rets = {tk: [ret_map[tk]] * len(days) for tk in tickers}
        bars = _build_panel_from_daily_returns(tickers, days, daily_rets)
        factor_panel = {
            "rank_sig": {
                d: {tk: float(idx) for idx, tk in enumerate(tickers)}
                for d in days[:-1]
            }
        }
        report = evaluate_factor_panel(
            factor_panel=factor_panel,
            bars_by_ticker=bars,
            horizons=(20,),
            n_quantiles=5,
        )
        json.dumps(report, allow_nan=False)

        qs = report["quantile_stats"]["rank_sig|h=20"]
        self.assertEqual(qs["quantile_granularity"], 3)
        self.assertEqual(qs["n_quantiles"], 3)
        self.assertEqual(set(qs["quantiles"].keys()), {"Q1", "Q2", "Q3"})
        self.assertTrue(qs["is_strictly_monotonic"])

        # Top bucket Q3 steady-state daily return is +0.004, with 1/h fixed slots during startup (tau=1..19)
        q3 = qs["quantiles"]["Q3"]
        self.assertEqual(q3["n_days"], len(days) - 1)
        expected_series = [min(tau, 20) / 20.0 * 0.004 for tau in range(1, len(days))]
        expected_mean_d = sum(expected_series) / float(len(expected_series))
        expected_cum = math.prod(1.0 + r for r in expected_series) - 1.0
        expected_ann = ((1.0 + expected_cum) ** (252.0 / float(len(expected_series)))) - 1.0
        self.assertAlmostEqual(q3["mean_daily_return"], expected_mean_d, places=10)
        self.assertAlmostEqual(q3["annualized_return"], expected_ann, places=6)
        self.assertLessEqual(q3["mean_daily_return"], 0.004)

    def test_jegadeesh_titman_fixed_slots_startup_and_missing_signal_zero_cash(self):
        days = _trading_days(date(2024, 1, 2), 16)
        tickers = ["L1", "L2", "H1", "H2"]
        # Every stock earns +0.10/day so any 100% exposure vs 1/h exposure is immediately obvious
        daily_rets = {
            "L1": [-0.02] * len(days),
            "L2": [-0.02] * len(days),
            "H1": [0.10] * len(days),
            "H2": [0.10] * len(days),
        }
        bars = _build_panel_from_daily_returns(tickers, days, daily_rets)
        # Signal ONLY at t_idx=0 and t_idx=8; all other days have missing signals
        factor_panel = {
            "sparse_sig": {
                days[0]: {"L1": 1.0, "L2": 1.0, "H1": 2.0, "H2": 2.0},
                days[8]: {"L1": 1.0, "L2": 1.0, "H1": 2.0, "H2": 2.0},
            }
        }
        horizon = 4
        report = evaluate_factor_panel(
            factor_panel=factor_panel,
            bars_by_ticker=bars,
            horizons=(horizon,),
            trading_sessions=days,
            n_quantiles=2,
            min_valid_tickers=3,
        )
        json.dumps(report, allow_nan=False)

        q2 = report["quantile_stats"]["sparse_sig|h=4"]["quantiles"]["Q2"]
        # Every evaluation session tau=1..15 is included
        self.assertEqual(q2["n_days"], len(days) - 1)
        # Tranche at s_idx=0 is active on tau=1..4 (1/4 weight each day -> +0.025/day)
        # tau=5..8 have 0 active tranches -> 0.0/day
        # Tranche at s_idx=8 is active on tau=9..12 (1/4 weight each day -> +0.025/day)
        # tau=13..15 have 0 active tranches -> 0.0/day
        # Total active slot-days = 8 out of 15 sessions -> mean_daily = (8 * 0.025) / 15
        expected_mean = (8.0 * (0.10 / float(horizon))) / float(len(days) - 1)
        self.assertAlmostEqual(q2["mean_daily_return"], expected_mean, places=10)
        expected_cum = ((1.0 + 0.10 / float(horizon)) ** 8) - 1.0
        self.assertAlmostEqual(q2["cumulative_return"], expected_cum, places=10)

    def test_factor_lab_gapped_rank_ic_passes_session_indices_and_snapshot_hashes_values(self):
        rng = np.random.default_rng(4242)
        days = _trading_days(date(2024, 1, 2), 60)
        tickers = [f"G{i:02d}" for i in range(8)]
        daily_rets = {
            tk: [0.001 * i + float(rng.normal(0.0, 0.003)) for _ in range(len(days))]
            for i, tk in enumerate(tickers)
        }
        bars = _build_panel_from_daily_returns(tickers, days, daily_rets)
        # Omit days 10..15 so RankIC has a 6-day trading-session gap
        factor_panel = {
            "gapped": {
                d: {tk: float(i) + float(rng.normal(0.0, 0.2)) for i, tk in enumerate(tickers)}
                for idx, d in enumerate(days[:-2])
                if not (10 <= idx <= 15)
            }
        }
        sector_map = {tk: ("TECH" if i < 4 else "FIN") for i, tk in enumerate(tickers)}
        rep = run_factor_lab(
            factor_panel=factor_panel,
            bars_by_ticker=bars,
            horizons=(3,),
            trading_sessions=days,
            sector_map=sector_map,
        )
        trial = rep["summary"]["trials"]["gapped|h=3"]
        valid_pairs = [
            (idx, row["rank_ic"])
            for idx, row in enumerate(rep["ic_series"]["gapped|h=3"])
            if row["rank_ic"] is not None
        ]
        expected_hac = compute_mean_hac_tstat(
            [v for _, v in valid_pairs],
            max_lag=trial["hac"]["max_lag"],
            session_indices=[idx for idx, _ in valid_pairs],
        )
        self.assertAlmostEqual(trial["hac"]["se_hac"], expected_hac["se_hac"], places=12)
        self.assertAlmostEqual(trial["hac"]["t_stat"], expected_hac["t_stat"], places=12)

        # Changing a single factor score, bar price, or sector_map entry (keeping counts identical) changes data_snapshot_sha256
        panel_mut = {
            "gapped": {d: dict(scores) for d, scores in factor_panel["gapped"].items()}
        }
        first_d = min(panel_mut["gapped"].keys())
        panel_mut["gapped"][first_d]["G00"] += 0.25
        rep_score_mut = run_factor_lab(
            factor_panel=panel_mut,
            bars_by_ticker=bars,
            horizons=(3,),
            trading_sessions=days,
            sector_map=sector_map,
        )
        self.assertNotEqual(rep["data_snapshot_sha256"], rep_score_mut["data_snapshot_sha256"])

        bars_mut = {tk: [dict(b) for b in tk_bars] for tk, tk_bars in bars.items()}
        bars_mut["G00"][0]["adj_close"] = float(bars_mut["G00"][0]["adj_close"]) * 1.01
        rep_bar_mut = run_factor_lab(
            factor_panel=factor_panel,
            bars_by_ticker=bars_mut,
            horizons=(3,),
            trading_sessions=days,
            sector_map=sector_map,
        )
        self.assertNotEqual(rep["data_snapshot_sha256"], rep_bar_mut["data_snapshot_sha256"])

        sector_mut = dict(sector_map)
        sector_mut["G00"] = "FIN"
        rep_sec_mut = run_factor_lab(
            factor_panel=factor_panel,
            bars_by_ticker=bars,
            horizons=(3,),
            trading_sessions=days,
            sector_map=sector_mut,
        )
        self.assertNotEqual(rep["data_snapshot_sha256"], rep_sec_mut["data_snapshot_sha256"])

    def test_delisting_return_inclusion_and_forward_drop_rate(self):
        days = _trading_days(date(2024, 1, 2), 20)
        tickers = ["DLST", "S1", "S2", "S3", "S4", "DROP"]
        delist_day = days[8]
        bars: dict[str, list[dict]] = {}

        for idx_tk, tk in enumerate(tickers):
            tk_bars: list[dict] = []
            for i, d in enumerate(days):
                if tk == "DLST":
                    if d >= delist_day:
                        continue
                    tk_bars.append(
                        _make_bar(
                            d,
                            open_px=100.0,
                            close_px=100.0,
                            delisted_date=delist_day if i == 7 else None,
                            delist_return=-0.80 if i == 7 else None,
                        )
                    )
                elif tk == "DROP":
                    # Suspended on exit day 5 without delisting -> dropped
                    tk_bars.append(_make_bar(d, open_px=100.0, close_px=100.0, suspended=(i >= 5)))
                else:
                    px = 100.0 * ((1.0 + 0.005 * idx_tk) ** i)
                    tk_bars.append(_make_bar(d, open_px=px, close_px=px * (1.0 + 0.005 * idx_tk)))
            bars[tk] = tk_bars

        factor_panel = {
            "f_delist": {
                days[t]: {
                    "DLST": 10.0,  # Put delisted stock in top quantile to verify delist drag
                    "S1": 1.0,
                    "S2": 2.0,
                    "S3": 3.0,
                    "S4": 4.0,
                    "DROP": 5.0,
                }
                for t in range(10)
            }
        }
        report = evaluate_factor_panel(
            factor_panel=factor_panel,
            bars_by_ticker=bars,
            horizons=(5,),
            trading_sessions=days,
            n_quantiles=2,
        )
        json.dumps(report, allow_nan=False)

        trial = report["summary"]["trials"]["f_delist|h=5"]
        self.assertGreater(trial["delisted_settled_count"], 0)
        self.assertGreater(trial["forward_drop_rate"], 0.0)
        self.assertTrue(report["summary"]["has_delisting_data"])
        # Because DLST has highest score (10.0) and suffers -80% delisting, top quantile cumulative return < 0
        q_top = report["quantile_stats"]["f_delist|h=5"]["quantiles"]["Q2"]
        self.assertLess(q_top["cumulative_return"], 0.0)

    def test_decay_autocorrelation_halflife_turnover_and_collinearity(self):
        rng = np.random.default_rng(55)
        days = _trading_days(date(2024, 1, 2), 60)
        tickers = [f"K{i:02d}" for i in range(10)]
        bars = _build_panel_from_daily_returns(
            tickers,
            days,
            {tk: [0.0005] * len(days) for tk in tickers},
        )

        # AR(1) decaying factor (rho=0.88) -> positive monotone lag ACF -> valid half-life
        ar_scores = rng.normal(0.0, 1.0, size=len(tickers))
        factor_panel: dict[str, dict[date, dict[str, float]]] = {
            "f_ar": {},
            "f_ar_clone": {},
            "f_osc": {},
        }
        for t_idx, d in enumerate(days):
            ar_scores = 0.88 * ar_scores + rng.normal(0.0, 0.35, size=len(tickers))
            factor_panel["f_ar"][d] = {tk: float(ar_scores[i]) for i, tk in enumerate(tickers)}
            factor_panel["f_ar_clone"][d] = {
                tk: float(ar_scores[i] * 0.98 + rng.normal(0.0, 0.05))
                for i, tk in enumerate(tickers)
            }
            # Sign-flipping every day -> negative lag-1 ACF, positive lag-2/10 -> non-monotonic -> insufficient_data
            sign = 1.0 if t_idx % 2 == 0 else -1.0
            factor_panel["f_osc"][d] = {tk: sign * float(i + 1) for i, tk in enumerate(tickers)}

        report = evaluate_factor_panel(
            factor_panel=factor_panel,
            bars_by_ticker=bars,
            horizons=(1,),
        )
        json.dumps(report, allow_nan=False)

        ar_decay = report["decay_stats"]["rank_autocorrelation"]["f_ar"]
        self.assertEqual(ar_decay["half_life_status"], "ok")
        self.assertIsNotNone(ar_decay["half_life_sessions"])
        self.assertGreater(ar_decay["half_life_sessions"], 0.0)
        self.assertGreater(ar_decay["lags"]["1"], ar_decay["lags"]["5"])
        self.assertGreater(ar_decay["lags"]["5"], ar_decay["lags"]["20"])

        osc_decay = report["decay_stats"]["rank_autocorrelation"]["f_osc"]
        self.assertEqual(osc_decay["half_life_status"], "insufficient_data")
        self.assertIsNone(osc_decay["half_life_sessions"])

        # Oscillating factor flips top quantile completely each day -> turnover == 1.0
        osc_to = report["decay_stats"]["top_quintile_turnover"]["f_osc|h=1"]
        self.assertAlmostEqual(osc_to["mean_turnover"], 1.0, places=6)

        # Pairwise collinearity detects f_ar & f_ar_clone (|corr| >= 0.7)
        cmat = report["correlation_matrix"]
        pair_names = {(p["factor_a"], p["factor_b"]) for p in cmat["redundant_pairs"]}
        self.assertIn(("f_ar", "f_ar_clone"), pair_names)
        self.assertGreaterEqual(cmat["n_redundant_pairs"], 1)

    def test_regime_conditioned_ic_and_rolling_60d_decay_windows(self):
        rng = np.random.default_rng(77)
        # 60 warmup days + 30 bull days + 60 stress days = 150 sessions
        days = _trading_days(date(2024, 1, 2), 150)
        tickers = [f"R{i:02d}" for i in range(10)]

        # Without covariate_store -> unavailable (never fabricates insufficient_macro_data)
        daily_rets = {tk: [0.0] * len(days) for tk in tickers}
        factor_panel: dict[str, dict[date, dict[str, float]]] = {"mom": {}}

        for t_idx in range(len(days) - 2):
            d = days[t_idx]
            is_stress = t_idx >= 90
            scores: dict[str, float] = {}
            for i, tk in enumerate(tickers):
                sc = float(i - 4.5)
                scores[tk] = sc
                if is_stress:
                    # Negative IC in stress regime with realistic noise so std > 0
                    daily_rets[tk][t_idx + 1] = -0.004 * sc + float(rng.normal(0.0, 0.004))
                else:
                    # Positive IC in bull regime with realistic noise so std > 0
                    daily_rets[tk][t_idx + 1] = 0.004 * sc + float(rng.normal(0.0, 0.004))
            factor_panel["mom"][d] = scores

        bars = _build_panel_from_daily_returns(tickers, days, daily_rets)
        report_no_cov = evaluate_factor_panel(
            factor_panel=factor_panel,
            bars_by_ticker=bars,
            horizons=(1,),
        )
        self.assertEqual(report_no_cov["summary"]["regime_diagnostics_status"], "unavailable")
        self.assertEqual(report_no_cov["summary"]["ic_by_regime"], {})
        json.dumps(report_no_cov, allow_nan=False)

        # Build benchmark_bars & real CovariateStore with PIT observations
        bm_bars = []
        for idx, d in enumerate(days):
            avail = datetime.combine(d, dtime(16, 0), UTC)
            bm_px = 400.0 + idx * 0.5
            bm_bars.append(
                {
                    "date": d,
                    "raw_open": bm_px,
                    "raw_close": bm_px,
                    "adj_open": bm_px,
                    "adj_close": bm_px,
                    "available_at": avail,
                    "ingested_at": avail,
                }
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "cov.duckdb"
            cov_store = CovariateStore(db_path)
            obs_batch: list[Observation] = []
            for idx, d in enumerate(days):
                avail = datetime.combine(d, dtime(16, 0), UTC)
                # Keep VIX low (<20) for idx < 90 (bull_low_vol once 60d MA warms up), then VIX=32 (high_vol_stress)
                vix_val = 15.0 if idx < 90 else 32.0
                for sid, val in (
                    ("VIX", vix_val),
                    ("HYG_IEF_PRICE_RATIO", 1.05 + idx * 0.001),
                    ("UST_10Y_2Y", 0.5),
                ):
                    obs_batch.append(
                        Observation(
                            series_id=sid,
                            observation_date=d,
                            value=val,
                            source="test_pit",
                            unit="index",
                            available_at=avail,
                            published_at=avail,
                            ingested_at=avail,
                            revision="v1",
                        )
                    )
            cov_store.upsert_observations(obs_batch)

            report_cov = evaluate_factor_panel(
                factor_panel=factor_panel,
                bars_by_ticker=bars,
                bars_by_decision_date={
                    d: {tk: tk_bars[: idx + 1] for tk, tk_bars in bars.items()}
                    for idx, d in enumerate(days)
                },
                horizons=(1,),
                market="US",
                benchmark_bars=bm_bars,
                benchmark_bars_by_decision_date={
                    d: bm_bars[: idx + 1] for idx, d in enumerate(days)
                },
                covariate_store=cov_store,
                pit_mode="live_pit",
                factor_panel_pit_verified=True,
            )
            json.dumps(report_cov, allow_nan=False)

            self.assertEqual(report_cov["summary"]["regime_diagnostics_status"], "ok")
            self.assertTrue(report_cov["no_lookahead_verified"])
            ic_reg = report_cov["summary"]["ic_by_regime"]["mom|h=1"]
            self.assertIn("bull_low_vol", ic_reg)
            self.assertIn("high_vol_stress", ic_reg)
            self.assertGreater(ic_reg["bull_low_vol"]["mean_rank_ic"], 0.5)
            self.assertLess(ic_reg["high_vol_stress"]["mean_rank_ic"], -0.5)
            self.assertIsNotNone(ic_reg["bull_low_vol"]["ic_ir"])
            self.assertIsNotNone(ic_reg["high_vol_stress"]["ic_ir"])
            self.assertEqual(
                ic_reg["bull_low_vol"]["effective_independent_obs"],
                float(ic_reg["bull_low_vol"]["n_obs"]),
            )

            # Rolling 60d window turns <= 0 for >= 20 consecutive sessions in stress
            decay_wins = report_cov["decay_stats"]["rolling_60d_decay_windows"]["mom|h=1"]
            self.assertGreaterEqual(len(decay_wins), 1)
            self.assertEqual(decay_wins[-1]["dominant_regime"], "high_vol_stress")
            self.assertGreaterEqual(decay_wins[-1]["duration_sessions"], 20)

            # Backfilled macro observation (ingested_at > decision_at) in replay mode sets no_lookahead_verified=False
            future_ingest = datetime(2030, 1, 1, 0, 0, tzinfo=UTC)
            backfill_macro = {
                "VIX": [
                    {
                        "observation_date": d,
                        "value": 15.0,
                        "available_at": datetime.combine(d, dtime(16, 0), UTC),
                        "ingested_at": future_ingest,
                        "revision": "backfill",
                    }
                    for d in days
                ],
                "HYG_IEF_PRICE_RATIO": [
                    {
                        "observation_date": d,
                        "value": 1.05 + idx * 0.001,
                        "available_at": datetime.combine(d, dtime(16, 0), UTC),
                        "ingested_at": datetime.combine(d, dtime(16, 0), UTC),
                        "revision": "v1",
                    }
                    for idx, d in enumerate(days)
                ],
            }
            report_backfill = evaluate_factor_panel(
                factor_panel=factor_panel,
                bars_by_ticker=bars,
                horizons=(1,),
                market="US",
                benchmark_bars=bm_bars,
                macro_observations=backfill_macro,
                pit_mode="replay_vintage_id",
            )
            self.assertFalse(report_backfill["no_lookahead_verified"])
            self.assertNotEqual(report_cov["data_snapshot_sha256"], report_no_cov["data_snapshot_sha256"])

    def test_adj_open_derivation_across_split(self):
        days = _trading_days(date(2024, 1, 2), 6)
        tickers = [f"SP{i}" for i in range(6)]
        bars: dict[str, list[dict]] = {}
        for idx_tk, tk in enumerate(tickers):
            tk_bars = []
            for d_idx, d in enumerate(days):
                # Entry day bar omits adj_open -> derived as raw_open * (adj_close / raw_close) = 100 * (50/100) = 50
                if d_idx == 1:
                    tk_bars.append(
                        {
                            "date": d,
                            "raw_open": 100.0,
                            "raw_close": 100.0 * (1.0 + 0.01 * idx_tk),
                            "adj_open": None,
                            "adj_close": 50.0 * (1.0 + 0.01 * idx_tk),
                            "suspended": False,
                        }
                    )
                else:
                    px = 50.0 * (1.0 + 0.01 * idx_tk)
                    tk_bars.append(_make_bar(d, open_px=px, close_px=px))
            bars[tk] = tk_bars

        panel = {"f_split": {days[0]: {tk: float(i) for i, tk in enumerate(tickers)}}}
        rep = evaluate_factor_panel(factor_panel=panel, bars_by_ticker=bars, horizons=(1,))
        json.dumps(rep, allow_nan=False)
        self.assertAlmostEqual(rep["summary"]["trials"]["f_split|h=1"]["mean_rank_ic"], 1.0, places=6)
        self.assertEqual(rep["summary"]["trials"]["f_split|h=1"]["forward_drop_rate"], 0.0)

    def test_neutralization_and_rolling_beta_strict_pit(self):
        rng = np.random.default_rng(99)
        days = _trading_days(date(2024, 1, 2), 70)
        decision_d = days[65]

        # Benchmark with positive variance, plus extreme outlier ON decision_d (must be ignored by < decision_session)
        bm_rets = rng.normal(0.0005, 0.01, size=len(days))
        bm_rets[65] = 0.50
        bm_bars = _build_panel_from_daily_returns(["SPY"], days, {"SPY": bm_rets.tolist()})["SPY"]

        # Stock with true beta = 1.5 before decision_d, and -10.0 shock ON decision_d
        tk_rets = (1.5 * bm_rets + rng.normal(0.0, 0.002, size=len(days))).tolist()
        tk_rets[65] = -0.50
        tk_bars = _build_panel_from_daily_returns(["AAA"], days, {"AAA": tk_rets})["AAA"]

        beta_val = estimate_rolling_market_beta(tk_bars, bm_bars, decision_d, window=60, min_obs=30)
        self.assertIsNotNone(beta_val)
        self.assertAlmostEqual(beta_val, 1.5, delta=0.15)

        # Flat benchmark variance -> None
        flat_bm = _build_panel_from_daily_returns(["FLAT"], days, {"FLAT": [0.001] * len(days)})["FLAT"]
        self.assertIsNone(estimate_rolling_market_beta(tk_bars, flat_bm, decision_d, window=60, min_obs=30))

        # Insufficient observations -> None
        self.assertIsNone(estimate_rolling_market_beta(tk_bars[:20], bm_bars[:20], days[20], window=60, min_obs=30))

        # Sector + Beta neutralization with isolated single-stock sector, missing Beta, and excluded black-swan outlier
        tickers = [f"N{i:02d}" for i in range(14)]
        sector_map = {
            "N00": "TECH",
            "N01": "TECH",
            "N02": "TECH",
            "N03": "TECH",
            "N04": "FIN",
            "N05": "FIN",
            "N06": "FIN",
            "N07": "FIN",
            "N08": "HLTH",
            "N09": "HLTH",
            "N10": "HLTH",
            "N11": "SOLO_TINY",  # Isolated 1-stock sector -> merged into _OTHER_
            "N12": "TECH",       # Missing Beta -> uniformly excluded in sector_beta mode
            "N13": "FIN",        # Hard excluded black swan -> excluded before winsorize & OLS
        }
        beta_map: dict[str, float | None] = {
            tk: 0.6 + 0.1 * i for i, tk in enumerate(tickers)
        }
        beta_map["N12"] = None

        raw_scores: dict[str, float] = {}
        for tk in tickers:
            sec = sector_map[tk]
            sec_bias = {"TECH": 2.0, "FIN": -1.5, "HLTH": 0.5, "SOLO_TINY": 3.0}[sec]
            b = beta_map[tk] if beta_map[tk] is not None else 1.0
            raw_scores[tk] = sec_bias + 1.8 * b + float(rng.normal(0.0, 0.4))
        raw_scores["N13"] = 1000.0  # Extreme outlier that would distort winsorize/OLS if not excluded first

        res = neutralize_factor_cross_section(
            raw_scores,
            mode="sector_beta",
            sector_map=sector_map,
            beta_map=beta_map,
            excluded_tickers=["N13"],
            min_sector_samples=2,
        )
        json.dumps(res, allow_nan=False)
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["excluded_hard_count"], 1)
        self.assertEqual(res["excluded_missing_beta_count"], 1)
        self.assertNotIn("N12", res["scores"])
        self.assertNotIn("N13", res["scores"])
        self.assertIn("_OTHER_", res["merged_sectors"])
        self.assertLessEqual(res["max_sector_abs_corr"], 1e-6)
        self.assertIsNotNone(res["beta_abs_corr"])
        self.assertLessEqual(res["beta_abs_corr"], 1e-6)
        self.assertLessEqual(res["max_abs_corr"], 1e-6)

        # Static sector vintage propagation in evaluate_factor_panel
        bars = _build_panel_from_daily_returns(
            tickers,
            days[:25],
            {tk: rng.normal(0.0005, 0.01, size=25).tolist() for tk in tickers},
        )
        panel = {"f_sec": {d: raw_scores for d in days[:20]}}
        rep_static = evaluate_factor_panel(
            factor_panel=panel,
            bars_by_ticker=bars,
            horizons=(1,),
            neutralization_mode="sector",
            sector_map=sector_map,
            sector_classification_vintage="current_static_snapshot",
        )
        self.assertFalse(rep_static["no_lookahead_verified"])
        self.assertFalse(rep_static["no_survivorship_bias"])
        self.assertFalse(rep_static["no_oos_parameter_selection"])
        self.assertEqual(rep_static["sector_classification_vintage"], "current_static_snapshot")
        self.assertEqual(rep_static["report_tier"], "exploratory_survivorship_biased_replay")
        json.dumps(rep_static, allow_nan=False)

    def test_rolling_beta_pit_filtering_and_replay_lookahead_propagation(self):
        rng = np.random.default_rng(2027)
        days = _trading_days(date(2024, 1, 2), 45)
        decision_d = days[40]
        decision_dt = datetime.combine(decision_d, dtime(17, 0), UTC)

        bm_rets = rng.normal(0.0005, 0.012, size=len(days))
        tk_rets = (1.4 * bm_rets + rng.normal(0.0, 0.001, size=len(days))).tolist()

        clean_bm: list[dict] = []
        clean_tk: list[dict] = []
        bm_px = 100.0
        tk_px = 50.0
        for idx, d in enumerate(days):
            bm_px *= 1.0 + float(bm_rets[idx])
            tk_px *= 1.0 + float(tk_rets[idx])
            ts = datetime.combine(d, dtime(16, 0), UTC)
            clean_bm.append(
                {
                    "date": d,
                    "raw_open": bm_px,
                    "raw_close": bm_px,
                    "adj_open": bm_px,
                    "adj_close": bm_px,
                    "available_at": ts,
                    "ingested_at": ts,
                }
            )
            clean_tk.append(
                {
                    "date": d,
                    "raw_open": tk_px,
                    "raw_close": tk_px,
                    "adj_open": tk_px,
                    "adj_close": tk_px,
                    "available_at": ts,
                    "ingested_at": ts,
                }
            )

        # 1. available_at > decision_at is filtered out in both modes (leaving < 30 obs -> None)
        late_avail_tk = [dict(b) for b in clean_tk]
        for b in late_avail_tk[15:40]:
            b["available_at"] = decision_dt + timedelta(days=1)
        self.assertIsNone(
            estimate_rolling_market_beta(
                late_avail_tk,
                clean_bm,
                decision_d,
                window=40,
                min_obs=30,
                decision_at=decision_dt,
                pit_mode="replay_vintage_id",
            )
        )

        # 2. ingested_at > decision_at is filtered out by default (live_pit default AND replay_vintage_id
        # without allow_backfill_replay=True) for both stock and benchmark bars.
        backfill_tk = [dict(b) for b in clean_tk]
        for b in backfill_tk[20:40]:
            b["ingested_at"] = decision_dt + timedelta(days=2)
        backfill_bm = [dict(b) for b in clean_bm]
        for b in backfill_bm[20:40]:
            b["ingested_at"] = decision_dt + timedelta(days=2)

        # Default pit_mode="live_pit" excludes ingested_at > decision_at
        self.assertIsNone(
            estimate_rolling_market_beta(
                backfill_tk,
                clean_bm,
                decision_d,
                window=40,
                min_obs=30,
                decision_at=decision_dt,
            )
        )
        self.assertIsNone(
            estimate_rolling_market_beta(
                clean_tk,
                backfill_bm,
                decision_d,
                window=40,
                min_obs=30,
                decision_at=decision_dt,
            )
        )
        # replay_vintage_id without allow_backfill_replay=True ALSO excludes ingested_at > decision_at
        self.assertIsNone(
            estimate_rolling_market_beta(
                clean_tk,
                backfill_bm,
                decision_d,
                window=40,
                min_obs=30,
                decision_at=decision_dt,
                pit_mode="replay_vintage_id",
            )
        )
        # Explicit opt-in allow_backfill_replay=True retains ingested_at > decision_at and flags False
        flags: list[bool] = []
        beta_replay = estimate_rolling_market_beta(
            backfill_tk,
            clean_bm,
            decision_d,
            window=40,
            min_obs=30,
            decision_at=decision_dt,
            pit_mode="replay_vintage_id",
            lookahead_flag_out=flags,
            allow_backfill_replay=True,
        )
        self.assertIsNotNone(beta_replay)
        self.assertEqual(flags, [False])

        # available_at > decision_at is NEVER allowed even with allow_backfill_replay=True
        self.assertIsNone(
            estimate_rolling_market_beta(
                late_avail_tk,
                clean_bm,
                decision_d,
                window=40,
                min_obs=30,
                decision_at=decision_dt,
                pit_mode="replay_vintage_id",
                allow_backfill_replay=True,
            )
        )

        # 3. Propagates into run_factor_lab(..., neutralization_mode="beta") -> no_lookahead_verified == False
        tickers = [f"B{i:02d}" for i in range(6)]
        bars_by_tk: dict[str, list[dict]] = {}
        for tk_i, tk in enumerate(tickers):
            px = 100.0
            rows = []
            for d_i, d in enumerate(days):
                px *= 1.0 + float((0.8 + 0.1 * tk_i) * bm_rets[d_i] + rng.normal(0.0, 0.003))
                avail = datetime.combine(d, dtime(16, 0), UTC)
                ing = (decision_dt + timedelta(days=5)) if (tk == "B00" and d_i == 35) else avail
                rows.append(
                    {
                        "date": d,
                        "raw_open": px,
                        "raw_close": px,
                        "adj_open": px,
                        "adj_close": px,
                        "available_at": avail,
                        "ingested_at": ing,
                    }
                )
            bars_by_tk[tk] = rows

        panel = {
            "f_beta": {
                days[40]: {tk: float(i) for i, tk in enumerate(tickers)},
                days[41]: {tk: float(i) for i, tk in enumerate(tickers)},
            }
        }
        rep_beta = run_factor_lab(
            factor_panel=panel,
            bars_by_ticker=bars_by_tk,
            horizons=(1,),
            trading_sessions=days,
            start_date=days[40],
            end_date=days[42],
            neutralization_mode="beta",
            benchmark_bars=clean_bm,
            beta_window=40,
            beta_min_obs=25,
            pit_mode="replay_vintage_id",
            factor_panel_pit_verified=True,
            allow_backfill_replay=True,
        )
        self.assertFalse(rep_beta["no_lookahead_verified"])
        json.dumps(rep_beta, allow_nan=False)


class TestFactorLabCLI(unittest.TestCase):
    def test_cli_offline_e2e_persistence_and_family_fdr_no_double_counting(self):
        rng = np.random.default_rng(20261212)
        tw_days: list[date] = []
        cur = date(2024, 1, 2)
        while len(tw_days) < 110:
            if MarketCalendar.is_trading_day(cur, market_or_ticker="TW"):
                tw_days.append(cur)
            cur += timedelta(days=1)

        universe = ["2330.TW", "2317.TW", "2454.TW", "2308.TW", "2881.TW", "2882.TW"]
        benchmark = "0050.TW"
        all_tickers = [*universe, benchmark]
        vintage_id = "v_cli_e2e"

        bm_rets = rng.normal(0.0004, 0.009, size=len(tw_days))
        bar_rows: list[dict] = []
        for tk_idx, tk in enumerate(all_tickers):
            px = 100.0 + 10.0 * tk_idx
            beta_true = 1.0 if tk == benchmark else (0.7 + 0.15 * tk_idx)
            drift = 0.0005 * (tk_idx - 2)
            for d_idx, d in enumerate(tw_days):
                if tk == benchmark:
                    ret = float(bm_rets[d_idx])
                else:
                    ret = float(drift + beta_true * bm_rets[d_idx] + rng.normal(0.0, 0.008 * (1.0 + 0.1 * tk_idx)))
                raw_open = px
                raw_close = max(1.0, px * (1.0 + ret))
                raw_high = max(raw_open, raw_close) * 1.005
                raw_low = min(raw_open, raw_close) * 0.995
                avail_utc = datetime.combine(d, dtime(13, 30), UTC)
                bar_rows.append(
                    {
                        "market": "TW",
                        "ticker": tk,
                        "date": d,
                        "vintage_id": vintage_id,
                        "raw_open": raw_open,
                        "raw_high": raw_high,
                        "raw_low": raw_low,
                        "raw_close": raw_close,
                        "adj_close": raw_close,
                        "adj_factor": 1.0,
                        "volume_shares": 1_000_000,
                        "open_volume_shares": 100_000,
                        "split_ratio": 1.0,
                        "cash_dividend": 0.0,
                        "currency": "TWD",
                        "source": "synthetic_cli_e2e",
                        "available_at": avail_utc,
                        "ingested_at": avail_utc,
                    }
                )
                px = raw_close

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "factor_lab_e2e.duckdb"
            out1_path = Path(tmpdir) / "run1.json"
            sector_map_path = Path(tmpdir) / "sectors.json"
            sector_map_path.write_text(
                json.dumps(
                    {
                        "2330.TW": "TECH",
                        "2317.TW": "TECH",
                        "2454.TW": "TECH",
                        "2308.TW": "IND",
                        "2881.TW": "FIN",
                        "2882.TW": "FIN",
                    }
                ),
                encoding="utf-8",
            )

            db_mgr = DuckDBManager(db_path=str(db_path), init_schema=True)
            inserted = db_mgr.append_backtest_daily_bars(bar_rows)
            self.assertEqual(inserted, len(bar_rows))

            eval_start = tw_days[40].isoformat()
            eval_end = tw_days[-1].isoformat()

            # Run 1: persist 2 trials (momentum, ma_pullback at h=5) with beta neutralization
            buf1 = io.StringIO()
            with redirect_stdout(buf1):
                rc1 = run_factor_lab_cli_main(
                    [
                        "--market", "TW",
                        "--start", eval_start,
                        "--end", eval_end,
                        "--tickers", *universe,
                        "--benchmark", benchmark,
                        "--factors", "momentum,ma_pullback",
                        "--horizons", "5",
                        "--neutralization", "beta",
                        "--research-family-id", "fam_e2e_cli",
                        "--pit-mode", "replay_vintage_id",
                        "--vintage-id", vintage_id,
                        "--db-path", str(db_path),
                        "--output", str(out1_path),
                    ]
                )
            self.assertEqual(rc1, 0)
            rep1 = json.loads(buf1.getvalue())
            json.dumps(rep1, allow_nan=False)
            self.assertEqual(rep1["research_family_id"], "fam_e2e_cli")
            self.assertEqual(rep1["family_correction_version"], 1)
            self.assertEqual(rep1["trials_tested"], 2)
            self.assertEqual(rep1["family_trials_tested"], 2)
            self.assertEqual(rep1["neutralization_mode"], "beta")
            self.assertEqual(rep1["summary"]["status"], "ok")
            self.assertFalse(rep1["no_oos_parameter_selection"])
            self.assertTrue(out1_path.exists())
            rep1_file = json.loads(out1_path.read_text(encoding="utf-8"))
            self.assertEqual(rep1_file["run_id"], rep1["run_id"])

            persisted1 = db_mgr.get_factor_research_run(rep1["run_id"])
            self.assertIsNotNone(persisted1)
            self.assertEqual(persisted1["family_correction_version"], 1)
            self.assertEqual(persisted1["trials_tested"], 2)
            self.assertEqual(persisted1["family_trials_tested"], 2)
            self.assertEqual(len(persisted1["run_pvalues"]), 2)

            # Run 2: same family, low_vol at h=5,10 (2 new trials) with static sector_beta neutralization
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = run_factor_lab_cli_main(
                    [
                        "--market", "TW",
                        "--start", eval_start,
                        "--end", eval_end,
                        "--tickers", *universe,
                        "--benchmark", benchmark,
                        "--factors", "low_vol",
                        "--horizons", "5,10",
                        "--neutralization", "sector_beta",
                        "--sector-map-json", f"@{sector_map_path}",
                        "--research-family-id", "fam_e2e_cli",
                        "--pit-mode", "replay_vintage_id",
                        "--vintage-id", vintage_id,
                        "--db-path", str(db_path),
                    ]
                )
            self.assertEqual(rc2, 0)
            rep2 = json.loads(buf2.getvalue())
            json.dumps(rep2, allow_nan=False)
            self.assertEqual(rep2["family_correction_version"], 2)
            self.assertEqual(rep2["trials_tested"], 2)
            # 2 prior trials + 2 current trials = 4 (no double-counting)
            self.assertEqual(rep2["family_trials_tested"], 4)
            self.assertEqual(len(rep2["run_pvalues"]), 2)
            self.assertFalse(rep2["no_lookahead_verified"])
            self.assertFalse(rep2["no_survivorship_bias"])
            self.assertEqual(rep2["sector_classification_vintage"], "current_static_snapshot")

            family_pvals = db_mgr.get_family_run_pvalues("fam_e2e_cli")
            self.assertEqual(len(family_pvals), 2)
            self.assertEqual(sum(len(r["run_pvalues"]) for r in family_pvals), 4)

            runs_list = db_mgr.list_factor_research_runs(research_family_id="fam_e2e_cli")
            self.assertEqual(len(runs_list), 2)

            # Run 3: --no-persist computes version 3 & 5 total family trials without writing to DuckDB
            buf3 = io.StringIO()
            with redirect_stdout(buf3):
                rc3 = run_factor_lab_cli_main(
                    [
                        "--market", "TW",
                        "--start", eval_start,
                        "--end", eval_end,
                        "--tickers", *universe,
                        "--benchmark", benchmark,
                        "--factors", "momentum",
                        "--horizons", "1",
                        "--research-family-id", "fam_e2e_cli",
                        "--pit-mode", "replay_vintage_id",
                        "--vintage-id", vintage_id,
                        "--db-path", str(db_path),
                        "--no-persist",
                    ]
                )
            self.assertEqual(rc3, 0)
            rep3 = json.loads(buf3.getvalue())
            json.dumps(rep3, allow_nan=False)
            self.assertEqual(rep3["family_correction_version"], 3)
            self.assertEqual(rep3["trials_tested"], 1)
            self.assertEqual(rep3["family_trials_tested"], 5)
            self.assertIsNone(db_mgr.get_factor_research_run(rep3["run_id"]))
            self.assertEqual(len(db_mgr.list_factor_research_runs(research_family_id="fam_e2e_cli")), 2)

    def test_cli_sessions_use_market_calendar_not_loaded_bar_dates(self):
        tw_days: list[date] = []
        cur = date(2024, 3, 1)
        while len(tw_days) < 35:
            if MarketCalendar.is_trading_day(cur, market_or_ticker="TW"):
                tw_days.append(cur)
            cur += timedelta(days=1)

        universe = ["2330.TW", "2317.TW", "2454.TW", "2308.TW", "2881.TW", "2882.TW"]
        vintage_id = "v_cal_gap"
        omitted_day = tw_days[25]
        bar_rows: list[dict] = []
        for tk_idx, tk in enumerate(universe):
            px = 100.0 + 5.0 * tk_idx
            for d_idx, d in enumerate(tw_days):
                px *= 1.0 + 0.002 * (tk_idx - 2)
                if d == omitted_day:
                    continue
                avail_utc = datetime.combine(d, dtime(13, 30), UTC)
                bar_rows.append(
                    {
                        "market": "TW",
                        "ticker": tk,
                        "date": d,
                        "vintage_id": vintage_id,
                        "raw_open": px,
                        "raw_high": px * 1.005,
                        "raw_low": px * 0.995,
                        "raw_close": px,
                        "adj_close": px,
                        "adj_factor": 1.0,
                        "volume_shares": 1_000_000,
                        "open_volume_shares": 100_000,
                        "split_ratio": 1.0,
                        "cash_dividend": 0.0,
                        "currency": "TWD",
                        "source": "synthetic_cal_gap",
                        "available_at": avail_utc,
                        "ingested_at": avail_utc,
                    }
                )

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "cal_gap.duckdb"
            db_mgr = DuckDBManager(db_path=str(db_path), init_schema=True)
            db_mgr.append_backtest_daily_bars(bar_rows)

            eval_start = tw_days[22]
            eval_end = tw_days[-1]
            expected_cal_days = [
                d
                for d in tw_days
                if eval_start <= d <= eval_end
            ]

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = run_factor_lab_cli_main(
                    [
                        "--market", "TW",
                        "--start", eval_start.isoformat(),
                        "--end", eval_end.isoformat(),
                        "--tickers", *universe,
                        "--factors", "momentum",
                        "--horizons", "1",
                        "--pit-mode", "replay_vintage_id",
                        "--vintage-id", vintage_id,
                        "--db-path", str(db_path),
                        "--no-persist",
                    ]
                )
            self.assertEqual(rc, 0)
            rep = json.loads(buf.getvalue())
            series_dates = [row["date"] for row in rep["ic_series"]["momentum|h=1"]]
            self.assertEqual(series_dates, [d.isoformat() for d in expected_cal_days[:-1]])
            self.assertIn(omitted_day.isoformat(), series_dates)


class TestFactorLabJTAndSnapshotFixes(unittest.TestCase):
    def test_jt_no_s_plus_1_open_ranking_leak_cash_fallback_and_entry_open_anchor(self):
        days = _trading_days(date(2024, 1, 2), 6)
        # 4 stocks, 2 quantiles (Q1={L1,L2}, Q2={H1,H2})
        # On s=0, H1 has highest score (4.0) and H2 has 3.0 -> both assigned to Q2.
        # On entry day s+1=1:
        #   - H1 is suspended on s+1 open -> MUST stay in cash (0.0 return, half of Q2!)
        #   - H2 opens at adj_open=100, has MISSING close on s+1 (adj_close=None),
        #     and closes at 120 on s+2 (while pre-entry close on s=0 was 50!)
        #   - If pre-entry close were wrongly used, H2 s+2 return would be (120/50 - 1) = +140%.
        #   - Anchored at entry open 100, H2 s+2 return MUST be (120/100 - 1) = +20%,
        #     and since H1 stayed in cash (1/2 of Q2), Q2 tranche return on s+2 is 0.5 * 0.20 = +10%.
        bars = {
            "L1": [_make_bar(d, 100.0, 100.0) for d in days],
            "L2": [_make_bar(d, 100.0, 100.0) for d in days],
            "H1": [
                _make_bar(days[0], 100.0, 100.0),
                _make_bar(days[1], 100.0, 100.0, suspended=True),  # suspended on s+1 open
                _make_bar(days[2], 100.0, 300.0),  # huge move on s+2 must NOT be entered/earned
                _make_bar(days[3], 300.0, 300.0),
                _make_bar(days[4], 300.0, 300.0),
                _make_bar(days[5], 300.0, 300.0),
            ],
            "H2": [
                _make_bar(days[0], 50.0, 50.0),  # pre-entry close = 50
                {"date": days[1], "raw_open": 100.0, "raw_close": None, "adj_open": 100.0, "adj_close": None, "suspended": False},
                _make_bar(days[2], 110.0, 120.0),
                _make_bar(days[3], 120.0, 120.0),
                _make_bar(days[4], 120.0, 120.0),
                _make_bar(days[5], 120.0, 120.0),
            ],
        }
        factor_panel = {
            "f_anchor": {
                days[0]: {"L1": 1.0, "L2": 2.0, "H2": 3.0, "H1": 4.0},
            }
        }
        rep = evaluate_factor_panel(
            factor_panel=factor_panel,
            bars_by_ticker=bars,
            horizons=(2,),
            trading_sessions=days,
            n_quantiles=2,
            min_valid_tickers=3,
        )
        q2 = rep["quantile_stats"]["f_anchor|h=2"]["quantiles"]["Q2"]
        # Active on tau=1 (0.0) and tau=2 (+0.10 / h=2 = +0.05); tau=3,4,5 (0.0)
        # n_days = 5, cumulative = 1.05 - 1 = 0.05
        self.assertAlmostEqual(q2["cumulative_return"], 0.05, places=10)

    def test_jt_suspended_holding_at_expiry_stays_alive_until_resumption(self):
        days = _trading_days(date(2024, 1, 2), 8)
        # h=2 tranche formed on s=0, enters s+1=1, scheduled expiry tau=2.
        # H1 enters at open=100 on tau=1, closes at 100 on tau=1, is SUSPENDED on tau=2 and tau=3,
        # and resumes trading on tau=4 at close=80 (-20% gap!).
        # Tranche must keep H1 alive through tau=3 (0.0 return) and realize -20% on tau=4!
        bars = {
            "L1": [_make_bar(d, 100.0, 100.0) for d in days],
            "L2": [_make_bar(d, 100.0, 100.0) for d in days],
            "H2": [_make_bar(d, 100.0, 100.0) for d in days],
            "H1": [
                _make_bar(days[0], 100.0, 100.0),
                _make_bar(days[1], 100.0, 100.0),
                _make_bar(days[2], 100.0, 100.0, suspended=True),  # suspended at scheduled expiry s+H=2
                _make_bar(days[3], 100.0, 100.0, suspended=True),  # still suspended
                _make_bar(days[4], 80.0, 80.0),  # resumes -> -20% return realized & exits
                _make_bar(days[5], 200.0, 200.0),  # already exited, must NOT affect tranche
                _make_bar(days[6], 200.0, 200.0),
                _make_bar(days[7], 200.0, 200.0),
            ],
        }
        factor_panel = {
            "f_susp": {
                days[0]: {"L1": 1.0, "L2": 2.0, "H2": 3.0, "H1": 4.0},
            }
        }
        rep = evaluate_factor_panel(
            factor_panel=factor_panel,
            bars_by_ticker=bars,
            horizons=(2,),
            trading_sessions=days,
            n_quantiles=2,
            min_valid_tickers=3,
        )
        q2 = rep["quantile_stats"]["f_susp|h=2"]["quantiles"]["Q2"]
        # Q2 has H1 (0.5) and H2 (0.5). H2 exits on tau=2 with 0.0.
        # H1 realizes -20% on tau=4 -> tranche return = -0.10 -> portfolio day return = -0.10 / 2 = -0.05
        self.assertAlmostEqual(q2["cumulative_return"], -0.05, places=10)

    def test_snapshot_hash_includes_adj_open_raw_close_suspended_and_full_precision(self):
        days = _trading_days(date(2024, 1, 2), 6)
        tickers = ["S1", "S2", "S3", "S4"]
        bars = {tk: [_make_bar(d, 100.0, 101.0) for d in days] for tk in tickers}
        bm_bars = [_make_bar(d, 400.0, 404.0) for d in days]
        factor_panel = {
            "f1": {days[0]: {tk: float(i) + 1.0 for i, tk in enumerate(tickers)}}
        }

        base_rep = run_factor_lab(
            factor_panel=factor_panel,
            bars_by_ticker=bars,
            horizons=(1,),
            trading_sessions=days,
            benchmark_bars=bm_bars,
            min_valid_tickers=3,
        )
        h_base = base_rep["data_snapshot_sha256"]

        # 1. Sub-1e-10 factor score precision difference changes hash
        panel_tiny = {
            "f1": {days[0]: {tk: (float(i) + 1.0 + (1e-12 if i == 0 else 0.0)) for i, tk in enumerate(tickers)}}
        }
        rep_tiny = run_factor_lab(
            factor_panel=panel_tiny,
            bars_by_ticker=bars,
            horizons=(1,),
            trading_sessions=days,
            benchmark_bars=bm_bars,
            min_valid_tickers=3,
        )
        self.assertNotEqual(h_base, rep_tiny["data_snapshot_sha256"])

        # 2. Changing bar adj_open, raw_close, suspended changes hash
        for mut_fn in (
            lambda b: b.update({"adj_open": 99.5}),
            lambda b: b.update({"raw_close": 102.5}),
            lambda b: b.update({"suspended": True}),
        ):
            bars_mut = {tk: [dict(r) for r in rows] for tk, rows in bars.items()}
            mut_fn(bars_mut["S1"][0])
            rep_mut = run_factor_lab(
                factor_panel=factor_panel,
                bars_by_ticker=bars_mut,
                horizons=(1,),
                trading_sessions=days,
                benchmark_bars=bm_bars,
                min_valid_tickers=3,
            )
            self.assertNotEqual(h_base, rep_mut["data_snapshot_sha256"])

        # 3. Changing benchmark adj_open, raw_close, suspended changes hash
        for mut_fn in (
            lambda b: b.update({"adj_open": 399.0}),
            lambda b: b.update({"raw_close": 405.0}),
            lambda b: b.update({"suspended": True}),
        ):
            bm_mut = [dict(r) for r in bm_bars]
            mut_fn(bm_mut[0])
            rep_bm_mut = run_factor_lab(
                factor_panel=factor_panel,
                bars_by_ticker=bars,
                horizons=(1,),
                trading_sessions=days,
                benchmark_bars=bm_mut,
                min_valid_tickers=3,
            )
            self.assertNotEqual(h_base, rep_bm_mut["data_snapshot_sha256"])

    def test_jt_expired_suspended_tranche_caps_total_weight_at_one(self):
        days = _trading_days(date(2024, 1, 2), 6)
        # h=1:
        #   s=0 (tau=1): Q2 picks H1 (1.0 weight). On tau=1, H1 opens at 100 and has missing close
        #                (adj_close=None) -> stays alive past scheduled expiry tau=1!
        #   s=1 (tau=2): Q2 wants to open a new h=1 tranche picking H2 (+100% on tau=2) while H1 ALSO
        #                resumes at 200 (+100% on tau=2).
        #   Because H1 occupies 1.0 trapped weight, new tranche s=1 MUST be capped at 0.0 weight,
        #   yielding +100% (1.0) on tau=2 rather than +200% (2.0).
        bars_full_trapped = {
            "L1": [_make_bar(d, 100.0, 100.0) for d in days],
            "L2": [_make_bar(d, 100.0, 100.0) for d in days],
            "H1": [
                _make_bar(days[0], 100.0, 100.0),
                {"date": days[1], "raw_open": 100.0, "raw_close": None, "adj_open": 100.0, "adj_close": None, "suspended": False},
                _make_bar(days[2], 200.0, 200.0),
                _make_bar(days[3], 200.0, 200.0),
                _make_bar(days[4], 200.0, 200.0),
                _make_bar(days[5], 200.0, 200.0),
            ],
            "H2": [
                _make_bar(days[0], 100.0, 100.0),
                _make_bar(days[1], 100.0, 100.0),
                _make_bar(days[2], 100.0, 200.0),
                _make_bar(days[3], 200.0, 200.0),
                _make_bar(days[4], 200.0, 200.0),
                _make_bar(days[5], 200.0, 200.0),
            ],
        }
        panel_h1 = {
            "f_cap": {
                days[0]: {"L1": 1.0, "L2": 2.0, "H2": 3.0, "H1": 4.0},
                days[1]: {"L1": 1.0, "L2": 2.0, "H1": 3.0, "H2": 4.0},
            }
        }
        # Only 1 stock in top quantile (3 tickers, n_quantiles=2 -> Q1={L1,L2}, Q2={H1} on s=0, Q2={H2} on s=1)
        panel_3 = {
            "f_cap": {
                days[0]: {"L1": 1.0, "L2": 2.0, "H1": 4.0},
                days[1]: {"L1": 1.0, "L2": 2.0, "H2": 4.0},
            }
        }
        rep_full = evaluate_factor_panel(
            factor_panel=panel_3,
            bars_by_ticker={k: bars_full_trapped[k] for k in ("L1", "L2", "H1", "H2")},
            horizons=(1,),
            trading_sessions=days,
            n_quantiles=2,
            min_valid_tickers=3,
        )
        q2_full = rep_full["quantile_stats"]["f_cap|h=1"]["quantiles"]["Q2"]
        # 100% price move must NOT produce 200% cumulative return
        self.assertAlmostEqual(q2_full["cumulative_return"], 1.0, places=10)

        # Partial trapped weight: on s=0 (h=1), Q2 holds {H1: 0.5, L2: 0.5}; L2 exits to cash on tau=1 (0.0),
        # H1 stays trapped (0.5 weight). On tau=2, new tranche s=1 (Q2={L2, H2}) gets min(1.0, 1.0 - 0.5) = 0.5 weight!
        # Trapped H1 (+100%) and new tranche s=1 ({L2, H2}, +100%) on tau=2 -> total = 0.5*1.0 + 0.5*1.0 = 1.0 (100%).
        bars_half = {
            "L1": [_make_bar(d, 100.0, 100.0) for d in days],
            "L2": [
                _make_bar(days[0], 100.0, 100.0),
                _make_bar(days[1], 100.0, 100.0),
                _make_bar(days[2], 100.0, 200.0),
                _make_bar(days[3], 200.0, 200.0),
                _make_bar(days[4], 200.0, 200.0),
                _make_bar(days[5], 200.0, 200.0),
            ],
            "H1": bars_full_trapped["H1"],
            "H2": bars_full_trapped["H2"],
        }
        panel_half = {
            "f_cap": {
                days[0]: {"L1": 1.0, "H2": 2.0, "L2": 3.0, "H1": 4.0},
                days[1]: {"L1": 1.0, "H1": 2.0, "L2": 3.0, "H2": 4.0},
            }
        }
        rep_half = evaluate_factor_panel(
            factor_panel=panel_half,
            bars_by_ticker=bars_half,
            horizons=(1,),
            trading_sessions=days,
            n_quantiles=2,
            min_valid_tickers=3,
        )
        q2_half = rep_half["quantile_stats"]["f_cap|h=1"]["quantiles"]["Q2"]
        self.assertAlmostEqual(q2_half["cumulative_return"], 1.0, places=10)

    def test_factor_panel_pit_verified_default_false_and_sector_allowlist(self):
        days = _trading_days(date(2024, 1, 2), 10)
        tickers = ["S1", "S2", "S3", "S4", "S5", "S6"]
        bars = _build_panel_from_daily_returns(
            tickers,
            days,
            {tk: [0.002 * (i + 1)] * len(days) for i, tk in enumerate(tickers)},
        )
        panel = {
            "raw_f": {
                d: {tk: float(i) for i, tk in enumerate(tickers)}
                for d in days[:-1]
            }
        }
        sector_map = {tk: ("TECH" if i < 3 else "FIN") for i, tk in enumerate(tickers)}

        # Default factor_panel_pit_verified=False -> no_lookahead_verified=False
        rep_default = run_factor_lab(
            factor_panel=panel,
            bars_by_ticker=bars,
            horizons=(1,),
            trading_sessions=days,
        )
        self.assertFalse(rep_default["no_lookahead_verified"])

        bars_by_dec = {
            d: {tk: tk_bars[: idx + 1] for tk, tk_bars in bars.items()}
            for idx, d in enumerate(days)
        }

        # Multi-date live_pit without bars_by_decision_date -> False even with neutralization="none"
        rep_no_snap = run_factor_lab(
            factor_panel=panel,
            bars_by_ticker=bars,
            horizons=(1,),
            trading_sessions=days,
            factor_panel_pit_verified=True,
        )
        self.assertFalse(rep_no_snap["no_lookahead_verified"])

        # Explicitly passing factor_panel_pit_verified=True + bars_by_decision_date -> True
        rep_pit_ok = run_factor_lab(
            factor_panel=panel,
            bars_by_ticker=bars,
            bars_by_decision_date=bars_by_dec,
            horizons=(1,),
            trading_sessions=days,
            factor_panel_pit_verified=True,
        )
        self.assertTrue(rep_pit_ok["no_lookahead_verified"])

        # Flat sector_map across >1 dates MUST force no_lookahead_verified=False even with "pit_versioned"
        rep_sec_flat_multi = run_factor_lab(
            factor_panel=panel,
            bars_by_ticker=bars,
            bars_by_decision_date=bars_by_dec,
            horizons=(1,),
            trading_sessions=days,
            neutralization_mode="sector",
            sector_map=sector_map,
            sector_classification_vintage="pit_versioned",
            factor_panel_pit_verified=True,
        )
        self.assertFalse(rep_sec_flat_multi["no_lookahead_verified"])

        # Supplying sector_map_by_date covering ALL evaluated dates with "pit_versioned" -> True
        sector_by_date_full = {d: dict(sector_map) for d in days[:-1]}
        rep_sec_by_date_ok = run_factor_lab(
            factor_panel=panel,
            bars_by_ticker=bars,
            bars_by_decision_date=bars_by_dec,
            horizons=(1,),
            trading_sessions=days,
            neutralization_mode="sector",
            sector_map_by_date=sector_by_date_full,
            sector_classification_vintage="pit_versioned",
            factor_panel_pit_verified=True,
        )
        self.assertTrue(rep_sec_by_date_ok["no_lookahead_verified"])

        # Missing even one evaluated date in sector_map_by_date -> False
        sector_by_date_partial = {d: dict(sector_map) for d in days[:-2]}
        rep_sec_by_date_partial = run_factor_lab(
            factor_panel=panel,
            bars_by_ticker=bars,
            horizons=(1,),
            trading_sessions=days,
            neutralization_mode="sector",
            sector_map_by_date=sector_by_date_partial,
            sector_classification_vintage="pit_versioned",
            factor_panel_pit_verified=True,
        )
        self.assertFalse(rep_sec_by_date_partial["no_lookahead_verified"])

        # Single evaluated date with flat sector_map and "pit_versioned" -> True
        single_date_panel = {"raw_f": {days[0]: dict(panel["raw_f"][days[0]])}}
        rep_sec_single_date = run_factor_lab(
            factor_panel=single_date_panel,
            bars_by_ticker=bars,
            horizons=(1,),
            trading_sessions=days[:2],
            neutralization_mode="sector",
            sector_map=sector_map,
            sector_classification_vintage="pit_versioned",
            factor_panel_pit_verified=True,
        )
        self.assertTrue(rep_sec_single_date["no_lookahead_verified"])

        for bad_vintage in (None, "current_static_snapshot", "pit_sector_v1", "arbitrary_label"):
            rep_sec_bad = run_factor_lab(
                factor_panel=panel,
                bars_by_ticker=bars,
                bars_by_decision_date=bars_by_dec,
                horizons=(1,),
                trading_sessions=days,
                neutralization_mode="sector",
                sector_map_by_date=sector_by_date_full,
                sector_classification_vintage=bad_vintage,
                factor_panel_pit_verified=True,
            )
            self.assertFalse(
                rep_sec_bad["no_lookahead_verified"],
                msg=f"expected no_lookahead_verified=False for sector_classification_vintage={bad_vintage!r}",
            )

        # Mixed vintages inside bars_by_decision_date snapshot -> no_lookahead_verified=False
        mixed_bars_by_dec = {
            d: {
                tk: [
                    dict(b, vintage_id=("v1" if j == 0 else "v2"))
                    for j, b in enumerate(tk_bars[: idx + 1])
                ]
                for tk, tk_bars in bars.items()
            }
            for idx, d in enumerate(days)
        }
        rep_mixed_snap = run_factor_lab(
            factor_panel=panel,
            bars_by_ticker=bars,
            bars_by_decision_date=mixed_bars_by_dec,
            horizons=(1,),
            trading_sessions=days,
            factor_panel_pit_verified=True,
        )
        self.assertFalse(rep_mixed_snap["no_lookahead_verified"])

        # JT quintile cross-vintage guard: an intermediate bar with a different vintage_id
        # and a 10x price jump must NOT manufacture a spurious quintile return.
        jt_days = _trading_days(date(2024, 1, 2), 6)
        jt_tickers = ["J1", "J2", "J3", "J4", "J5", "J6"]
        jt_bars = _build_panel_from_daily_returns(
            jt_tickers,
            jt_days,
            {tk: [0.0] * len(jt_days) for tk in jt_tickers},
        )
        for tk in jt_tickers:
            for j, b in enumerate(jt_bars[tk]):
                b["vintage_id"] = "v1"
                if tk == "J6" and j == 2:
                    b["vintage_id"] = "v2_restated"
                    b["adj_close"] = float(b["adj_close"]) * 10.0
        jt_panel = {
            "f_jt": {
                jt_days[0]: {tk: float(i) for i, tk in enumerate(jt_tickers)}
            }
        }
        rep_jt_v = run_factor_lab(
            factor_panel=jt_panel,
            bars_by_ticker=jt_bars,
            horizons=(3,),
            trading_sessions=jt_days,
            n_quantiles=3,
            factor_panel_pit_verified=True,
        )
        self.assertFalse(rep_jt_v["no_lookahead_verified"])
        q_top_cum = rep_jt_v["quantile_stats"]["f_jt|h=3"]["quantiles"]["Q3"]["cumulative_return"]
        self.assertAlmostEqual(q_top_cum, 0.0, places=9)

    def test_cli_live_pit_resolves_vintage_per_decision_session(self):
        tw_days: list[date] = []
        cur = date(2024, 1, 2)
        while len(tw_days) < 55:
            if MarketCalendar.is_trading_day(cur, market_or_ticker="TW"):
                tw_days.append(cur)
            cur += timedelta(days=1)

        universe = ["2330.TW", "2317.TW", "2454.TW", "2308.TW", "2881.TW", "2882.TW"]
        benchmark = "0050.TW"
        all_tickers = [*universe, benchmark]

        # Split evaluation window across multiple vintages:
        #   - Vintage v_40 covers days[0..40] with ingested_at = avail_utc(days[40])
        #   - Vintages v_45..v_54 each cover days[0..v_end] with ingested_at = avail_utc(days[v_end])
        # Locking to end-date vintage v_54 would reject ALL bars for earlier decisions days[40..53]!
        split_idx = 45
        bar_rows: list[dict] = []
        ohlc_by_tk_day: dict[tuple[str, int], tuple[float, float]] = {}
        for tk_idx, tk in enumerate(all_tickers):
            px = 100.0 + 10.0 * tk_idx
            ret = 0.002 * (tk_idx - 2)
            for d_idx, _ in enumerate(tw_days):
                open_px = px
                close_px = px * (1.0 + ret)
                ohlc_by_tk_day[(tk, d_idx)] = (open_px, close_px)
                px = close_px

        tw_tz = ZoneInfo("Asia/Taipei")
        for v_end in [40, split_idx, *range(split_idx + 1, len(tw_days))]:
            v_id = f"v_{v_end:02d}"
            ing_utc = datetime.combine(tw_days[v_end], dtime(13, 30), tw_tz).astimezone(UTC)
            for tk in all_tickers:
                for d_idx in range(v_end + 1):
                    d = tw_days[d_idx]
                    open_px, close_px = ohlc_by_tk_day[(tk, d_idx)]
                    avail_utc = datetime.combine(d, dtime(13, 30), tw_tz).astimezone(UTC)
                    bar_rows.append(
                        {
                            "market": "TW",
                            "ticker": tk,
                            "date": d,
                            "vintage_id": v_id,
                            "raw_open": open_px,
                            "raw_high": max(open_px, close_px) * 1.005,
                            "raw_low": min(open_px, close_px) * 0.995,
                            "raw_close": close_px,
                            "adj_close": close_px,
                            "adj_factor": 1.0,
                            "volume_shares": 1_000_000,
                            "open_volume_shares": 100_000,
                            "split_ratio": 1.0,
                            "cash_dividend": 0.0,
                            "currency": "TWD",
                            "source": "synthetic_live_pit_split",
                            "available_at": avail_utc,
                            "ingested_at": ing_utc,
                        }
                    )

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "live_pit_vintages.duckdb"
            db_mgr = DuckDBManager(db_path=str(db_path), init_schema=True)
            db_mgr.append_backtest_daily_bars(bar_rows)

            eval_start = tw_days[40]
            eval_end = tw_days[-1]
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = run_factor_lab_cli_main(
                    [
                        "--market", "TW",
                        "--start", eval_start.isoformat(),
                        "--end", eval_end.isoformat(),
                        "--tickers", *universe,
                        "--benchmark", benchmark,
                        "--factors", "momentum",
                        "--horizons", "1",
                        "--pit-mode", "live_pit",
                        "--db-path", str(db_path),
                        "--no-persist",
                    ]
                )
            self.assertEqual(rc, 0)
            rep = json.loads(buf.getvalue())
            json.dumps(rep, allow_nan=False)
            self.assertTrue(rep["no_lookahead_verified"])
            trial = rep["summary"]["trials"]["momentum|h=1"]
            # Must have IC observations across BOTH v1_early (days[40..45]) and v2_late (days[46..53])
            expected_obs = (len(tw_days) - 1) - 40
            self.assertEqual(trial["n_ic_obs"], expected_obs)

    def test_live_pit_per_decision_date_bars_prevent_cross_vintage_mixing(self):
        tw_days: list[date] = []
        cur = date(2024, 1, 2)
        while len(tw_days) < 55:
            if MarketCalendar.is_trading_day(cur, market_or_ticker="TW"):
                tw_days.append(cur)
            cur += timedelta(days=1)

        universe = ["2330.TW", "2317.TW", "2454.TW", "2308.TW", "2881.TW", "2882.TW"]
        benchmark = "0050.TW"
        all_tickers = [*universe, benchmark]
        tw_tz = ZoneInfo("Asia/Taipei")

        # Unit check on evaluate_factor_panel: per-decision-date bars isolate ex-ante beta & regime
        # from post-decision merged bars_by_ticker used only for ex-post forward returns.
        d_eval_0 = tw_days[45]
        d_eval_1 = tw_days[46]
        d_exit = tw_days[47]

        def _make_pit_bar(d: date, open_px: float, close_px: float, ing_d: date) -> dict:
            row = _make_bar(
                d,
                open_px,
                close_px,
                ingested_at=datetime.combine(ing_d, dtime(13, 30), tw_tz).astimezone(UTC),
            )
            row["available_at"] = datetime.combine(d, dtime(13, 30), tw_tz).astimezone(UTC)
            return row

        def _series_from_rets(dates: list[date], rets: list[float], ing_d: date, start_px: float = 100.0) -> list[dict]:
            out: list[dict] = []
            px = start_px
            for d, r in zip(dates, rets):
                o = px
                c = px * (1.0 + r)
                out.append(_make_pit_bar(d, o, c, ing_d))
                px = c
            return out

        bm_rets_v0 = [0.006 if i % 2 == 0 else 0.002 for i in range(46)]
        # Later vintage v1 restates benchmark history with a steep crash -> regime becomes choppy_neutral on d_eval_1
        bm_rets_v1 = [-0.015 if i % 2 == 0 else -0.005 for i in range(48)]
        bm_v0 = _series_from_rets(tw_days[:46], bm_rets_v0, d_eval_0, start_px=100.0)
        bm_v1 = _series_from_rets(tw_days[:48], bm_rets_v1, d_eval_1, start_px=200.0)

        bars_v0: dict[str, list[dict]] = {}
        bars_v1: dict[str, list[dict]] = {}
        beta_mults_v0 = [0.4, 2.2, 0.6, 1.9, 0.8, 1.6]
        beta_mults_v1 = [2.2, 0.4, 1.9, 0.6, 1.6, 0.8]
        for tk_idx, tk in enumerate(universe):
            # Vary betas non-monotonically across tickers in v0 vs v1
            beta_mult_v0 = beta_mults_v0[tk_idx]
            beta_mult_v1 = beta_mults_v1[tk_idx]
            bars_v0[tk] = _series_from_rets(
                tw_days[:46],
                [beta_mult_v0 * bm_rets_v0[i] + 0.001 * ((i + tk_idx) % 3 - 1) for i in range(46)],
                d_eval_0,
            )
            bars_v1[tk] = _series_from_rets(
                tw_days[:48],
                [beta_mult_v1 * bm_rets_v1[i] + 0.001 * ((i + tk_idx) % 3 - 1) for i in range(48)],
                d_eval_1,
            )

        panel_split = {
            "f_sig": {
                d_eval_0: {tk: float(i) for i, tk in enumerate(universe)},
                d_eval_1: {tk: float(i) for i, tk in enumerate(universe)},
            }
        }
        macro_obs = {
            "VIX": [
                {"observation_date": d, "value": 15.0, "available_at": datetime.combine(d, dtime(13, 30), tw_tz).astimezone(UTC), "ingested_at": datetime.combine(d, dtime(13, 30), tw_tz).astimezone(UTC)}
                for d in tw_days[:48]
            ],
            "HYG_IEF_PRICE_RATIO": [
                {"observation_date": d, "value": 1.0, "available_at": datetime.combine(d, dtime(13, 30), tw_tz).astimezone(UTC), "ingested_at": datetime.combine(d, dtime(13, 30), tw_tz).astimezone(UTC)}
                for d in tw_days[:48]
            ],
        }
        alloc_spec = RegimeAllocatorSpec(benchmark_ma_window=10, hyg_ief_ma_window=10)
        rep_per_date = evaluate_factor_panel(
            factor_panel=panel_split,
            bars_by_ticker=bars_v1,
            horizons=(1,),
            trading_sessions=[d_eval_0, d_eval_1, d_exit],
            neutralization_mode="beta",
            benchmark_bars=bm_v1,
            bars_by_decision_date={d_eval_0: bars_v0, d_eval_1: bars_v1},
            benchmark_bars_by_decision_date={d_eval_0: bm_v0, d_eval_1: bm_v1},
            macro_observations=macro_obs,
            allocator_spec=alloc_spec,
            pit_mode="live_pit",
            market="TW",
            factor_panel_pit_verified=True,
        )
        self.assertTrue(rep_per_date["no_lookahead_verified"])
        self.assertEqual(rep_per_date["summary"]["neutralization_diagnostics"]["sessions_ok"], 2)
        self.assertLessEqual(rep_per_date["summary"]["neutralization_diagnostics"]["max_abs_corr_observed"], 1e-6)
        ic_rows = rep_per_date["ic_series"]["f_sig|h=1"]
        # d_eval_0 used rising bm_v0 (bull_low_vol), while d_eval_1 used falling bm_v1 (choppy_neutral)
        self.assertEqual(ic_rows[0]["regime"], "bull_low_vol")
        self.assertEqual(ic_rows[1]["regime"], "choppy_neutral")

        # Merging vintages into one flat list (bm_v0[:46] + bm_v1[46:]) mixes v0's base (~120) with v1's
        # restated base (~100), corrupting d_eval_1's regime and beta neutralization — whereas per-decision-date
        # inputs keep d_eval_1 strictly on v1.
        bm_merged_mixed = [*bm_v0, *bm_v1[46:]]
        bars_merged_mixed = {tk: [*bars_v0[tk], *bars_v1[tk][46:]] for tk in universe}
        rep_merged_only = evaluate_factor_panel(
            factor_panel=panel_split,
            bars_by_ticker=bars_merged_mixed,
            horizons=(1,),
            trading_sessions=[d_eval_0, d_eval_1, d_exit],
            neutralization_mode="beta",
            benchmark_bars=bm_merged_mixed,
            macro_observations=macro_obs,
            allocator_spec=alloc_spec,
            pit_mode="live_pit",
            market="TW",
            factor_panel_pit_verified=True,
        )
        self.assertFalse(rep_merged_only["no_lookahead_verified"])
        self.assertEqual(rep_merged_only["ic_series"]["f_sig|h=1"][1]["regime"], "bull_low_vol")
        self.assertNotEqual(
            ic_rows[1]["rank_ic"],
            rep_merged_only["ic_series"]["f_sig|h=1"][1]["rank_ic"],
        )

        # Missing a decision date in bars_by_decision_date or benchmark_bars_by_decision_date -> False
        rep_partial_bars = evaluate_factor_panel(
            factor_panel=panel_split,
            bars_by_ticker=bars_v1,
            horizons=(1,),
            trading_sessions=[d_eval_0, d_eval_1, d_exit],
            neutralization_mode="beta",
            benchmark_bars=bm_v1,
            bars_by_decision_date={d_eval_0: bars_v0},
            benchmark_bars_by_decision_date={d_eval_0: bm_v0, d_eval_1: bm_v1},
            macro_observations=macro_obs,
            allocator_spec=alloc_spec,
            pit_mode="live_pit",
            market="TW",
            factor_panel_pit_verified=True,
        )
        self.assertFalse(rep_partial_bars["no_lookahead_verified"])

        rep_partial_bm = evaluate_factor_panel(
            factor_panel=panel_split,
            bars_by_ticker=bars_v1,
            horizons=(1,),
            trading_sessions=[d_eval_0, d_eval_1, d_exit],
            neutralization_mode="beta",
            benchmark_bars=bm_v1,
            bars_by_decision_date={d_eval_0: bars_v0, d_eval_1: bars_v1},
            benchmark_bars_by_decision_date={d_eval_0: bm_v0},
            macro_observations=macro_obs,
            allocator_spec=alloc_spec,
            pit_mode="live_pit",
            market="TW",
            factor_panel_pit_verified=True,
        )
        self.assertFalse(rep_partial_bm["no_lookahead_verified"])

        # Regime-only with flat benchmark_bars and omitted benchmark_bars_by_decision_date -> False
        rep_regime_flat_bm = evaluate_factor_panel(
            factor_panel=panel_split,
            bars_by_ticker=bars_v1,
            horizons=(1,),
            trading_sessions=[d_eval_0, d_eval_1, d_exit],
            neutralization_mode="none",
            benchmark_bars=bm_v1,
            macro_observations=macro_obs,
            allocator_spec=alloc_spec,
            pit_mode="live_pit",
            market="TW",
            factor_panel_pit_verified=True,
        )
        self.assertFalse(rep_regime_flat_bm["no_lookahead_verified"])

        # Also verify CLI live_pit with --neutralization beta across distinct vintages succeeds cleanly
        bar_rows: list[dict] = []
        for v_end in [45, *range(46, len(tw_days))]:
            v_id = f"v_{v_end:02d}"
            ing_utc = datetime.combine(tw_days[v_end], dtime(13, 30), tw_tz).astimezone(UTC)
            for tk_idx, tk in enumerate(all_tickers):
                px = 100.0 + 10.0 * tk_idx
                ret = 0.002 * ((tk_idx % 3) - 1)
                for d_idx in range(v_end + 1):
                    d = tw_days[d_idx]
                    open_px = px
                    close_px = px * (1.0 + ret + (0.001 if (d_idx % 2 == 0) else -0.0005))
                    px = close_px
                    avail_utc = datetime.combine(d, dtime(13, 30), tw_tz).astimezone(UTC)
                    bar_rows.append(
                        {
                            "market": "TW",
                            "ticker": tk,
                            "date": d,
                            "vintage_id": v_id,
                            "raw_open": open_px,
                            "raw_high": max(open_px, close_px) * 1.005,
                            "raw_low": min(open_px, close_px) * 0.995,
                            "raw_close": close_px,
                            "adj_close": close_px,
                            "adj_factor": 1.0,
                            "volume_shares": 1_000_000,
                            "open_volume_shares": 100_000,
                            "split_ratio": 1.0,
                            "cash_dividend": 0.0,
                            "currency": "TWD",
                            "source": "synthetic_live_pit_beta",
                            "available_at": avail_utc,
                            "ingested_at": ing_utc,
                        }
                    )

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "live_pit_beta_vintages.duckdb"
            db_mgr = DuckDBManager(db_path=str(db_path), init_schema=True)
            db_mgr.append_backtest_daily_bars(bar_rows)

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = run_factor_lab_cli_main(
                    [
                        "--market", "TW",
                        "--start", tw_days[45].isoformat(),
                        "--end", tw_days[-1].isoformat(),
                        "--tickers", *universe,
                        "--benchmark", benchmark,
                        "--factors", "momentum",
                        "--horizons", "1",
                        "--neutralization", "beta",
                        "--pit-mode", "live_pit",
                        "--db-path", str(db_path),
                        "--no-persist",
                    ]
                )
            self.assertEqual(rc, 0)
            cli_rep = json.loads(buf.getvalue())
            json.dumps(cli_rep, allow_nan=False)
            self.assertTrue(cli_rep["no_lookahead_verified"])
            self.assertGreater(cli_rep["summary"]["neutralization_diagnostics"]["sessions_ok"], 0)
            self.assertLessEqual(cli_rep["summary"]["neutralization_diagnostics"]["max_abs_corr_observed"], 1e-6)

    def test_compute_forward_return_rejects_cross_vintage_entry_exit(self):
        days = _trading_days(date(2024, 1, 2), 4)
        decision_utc = datetime.combine(days[0], dtime(16, 0), UTC)

        bar_entry_v1 = {**_make_bar(days[1], 100.0, 102.0), "vintage_id": "v1"}
        bar_exit_v2 = {**_make_bar(days[2], 102.0, 105.0), "vintage_id": "v2"}
        bar_exit_v1 = {**_make_bar(days[2], 102.0, 105.0), "vintage_id": "v1"}
        bar_exit_none = _make_bar(days[2], 102.0, 105.0)

        ret_diff, delisted_diff, clean_diff = _compute_forward_return(
            "AAA",
            0,
            2,
            days,
            {"AAA": {days[1]: bar_entry_v1, days[2]: bar_exit_v2}},
            {},
            decision_utc,
        )
        self.assertIsNone(ret_diff)
        self.assertFalse(delisted_diff)
        self.assertTrue(clean_diff)

        ret_same, delisted_same, clean_same = _compute_forward_return(
            "AAA",
            0,
            2,
            days,
            {"AAA": {days[1]: bar_entry_v1, days[2]: bar_exit_v1}},
            {},
            decision_utc,
        )
        self.assertAlmostEqual(ret_same, 0.05, places=9)
        self.assertFalse(delisted_same)
        self.assertTrue(clean_same)

        # Labeled entry + unlabeled exit MUST also be rejected (mixed labeled/unlabeled)
        ret_none, _, _ = _compute_forward_return(
            "AAA",
            0,
            2,
            days,
            {"AAA": {days[1]: bar_entry_v1, days[2]: bar_exit_none}},
            {},
            decision_utc,
        )
        self.assertIsNone(ret_none)

        # Both unlabeled -> allowed
        bar_entry_none = _make_bar(days[1], 100.0, 102.0)
        ret_both_none, _, _ = _compute_forward_return(
            "AAA",
            0,
            2,
            days,
            {"AAA": {days[1]: bar_entry_none, days[2]: bar_exit_none}},
            {},
            decision_utc,
        )
        self.assertAlmostEqual(ret_both_none, 0.05, places=9)

        # Empty snapshots, mixed shared benchmark_bars, and stock-vs-benchmark vintage mismatch -> False
        p_days = _trading_days(date(2024, 1, 2), 6)
        p_tks = ["A1", "A2", "A3", "A4", "A5", "A6"]
        p_bars = _build_panel_from_daily_returns(p_tks, p_days, {tk: [0.001] * len(p_days) for tk in p_tks})
        for tk in p_tks:
            for b in p_bars[tk]:
                b["vintage_id"] = "v1"
        p_panel = {"f": {d: {tk: float(i) for i, tk in enumerate(p_tks)} for d in p_days[:-1]}}

        # 1) Empty snapshots
        rep_empty = run_factor_lab(
            factor_panel=p_panel,
            bars_by_ticker=p_bars,
            bars_by_decision_date={d: {} for d in p_days},
            horizons=(1,),
            trading_sessions=p_days,
            factor_panel_pit_verified=True,
        )
        self.assertFalse(rep_empty["no_lookahead_verified"])

        # 2) Mixed shared benchmark_bars
        mixed_bm = [
            {**_make_bar(d, 400.0, 401.0), "vintage_id": ("v1" if i == 0 else "v2")}
            for i, d in enumerate(p_days)
        ]
        rep_mixed_bm = run_factor_lab(
            factor_panel=p_panel,
            bars_by_ticker=p_bars,
            bars_by_decision_date={d: {tk: p_bars[tk][: i + 1] for tk in p_tks} for i, d in enumerate(p_days)},
            benchmark_bars=mixed_bm,
            benchmark_bars_by_decision_date={
                d: [{**_make_bar(dd, 400.0, 401.0), "vintage_id": "v1"} for dd in p_days[: i + 1]]
                for i, d in enumerate(p_days)
            },
            horizons=(1,),
            trading_sessions=p_days,
            factor_panel_pit_verified=True,
        )
        self.assertFalse(rep_mixed_bm["no_lookahead_verified"])

        # 3) Stock snapshot (v1) vs benchmark snapshot (v2) mismatch on same decision date
        rep_mismatch = run_factor_lab(
            factor_panel=p_panel,
            bars_by_ticker=p_bars,
            bars_by_decision_date={d: {tk: p_bars[tk][: i + 1] for tk in p_tks} for i, d in enumerate(p_days)},
            benchmark_bars=[{**_make_bar(d, 400.0, 401.0), "vintage_id": "v2"} for d in p_days],
            benchmark_bars_by_decision_date={
                d: [{**_make_bar(dd, 400.0, 401.0), "vintage_id": "v2"} for dd in p_days[: i + 1]]
                for i, d in enumerate(p_days)
            },
            horizons=(1,),
            trading_sessions=p_days,
            factor_panel_pit_verified=True,
        )
        self.assertFalse(rep_mismatch["no_lookahead_verified"])


if __name__ == "__main__":
    unittest.main()
