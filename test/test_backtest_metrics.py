"""
test/test_backtest_metrics.py - Tests for backtest.metrics.
Validates:
1. rf_annual_percent_to_daily_decimal unit conversion (4.0 -> 0.04 / 252).
2. High-beta negative-alpha portfolio detection via OLS CAPM + Newey-West HAC.
3. Positive autocorrelation series matching analytical Newey-West HAC variance and yielding larger SE / smaller |t-stat| than naive OLS.
4. Bounded lag L < N - 2 for small N and large max_holding_days (e.g. N=35, max_holding_days=40).
5. Strict finite rejection and benchmark missing null handling with strict JSON allow_nan=False.
6. Four-pillar metrics: Sortino zero-downside guard, Calmar N >= 252 guard, max underwater sessions + right-censoring, yearly/monthly breakdown matrix.
7. Multiple testing adjustments: Bonferroni & Benjamini-Hochberg FDR excluding None while preserving index alignment.
"""

from datetime import date, timedelta
import json
import math
import unittest
import numpy as np

from backtest.metrics import (
    adjust_multiple_testing,
    compute_capm_hac,
    compute_four_pillar_metrics,
    rf_annual_percent_to_daily_decimal,
)


class TestBacktestMetrics(unittest.TestCase):

    def test_rf_annual_percent_to_daily_decimal(self):
        self.assertEqual(rf_annual_percent_to_daily_decimal(4.0), 0.04 / 252.0)
        self.assertEqual(rf_annual_percent_to_daily_decimal(0.0), 0.0)
        for bad in (None, float("nan"), float("inf"), float("-inf"), "bad", True):
            with self.assertRaises(ValueError):
                rf_annual_percent_to_daily_decimal(bad)  # type: ignore[arg-type]

    def test_high_beta_negative_alpha_detected(self):
        rng = np.random.default_rng(2026)
        n = 120
        rf = np.full(n, rf_annual_percent_to_daily_decimal(4.0))
        bench = rf + rng.normal(0.0005, 0.012, size=n)
        # True beta = 1.5, negative daily alpha = -0.0018
        noise = rng.normal(0.0, 0.002, size=n)
        port = rf + 1.5 * (bench - rf) - 0.0018 + noise

        res = compute_capm_hac(
            portfolio_returns=port,
            benchmark_returns=bench,
            risk_free_returns=rf,
            max_holding_days=1,
            risk_free_basis="fred_dff_pit",
        )
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["risk_free_basis"], "fred_dff_pit")
        self.assertGreater(res["beta"], 1.3)
        self.assertLess(res["capm_alpha_annualized"], 0.0)
        self.assertLess(res["alpha_t_stat_hac"], 0.0)
        self.assertLess(res["alpha_p_value_hac"], 0.05)
        json.dumps(res, allow_nan=False)

    def test_positive_autocorrelation_matches_analytical_newey_west_hac(self):
        rng = np.random.default_rng(7)
        n = 100
        x = rng.normal(0.0004, 0.01, size=n)
        # Strongly positively autocorrelated AR(1) residuals (rho = 0.75)
        u = np.zeros(n, dtype=np.float64)
        eps = rng.normal(0.0, 0.005, size=n)
        u[0] = eps[0]
        for t in range(1, n):
            u[t] = 0.75 * u[t - 1] + eps[t]

        true_alpha = 0.0008
        true_beta = 1.1
        y = true_alpha + true_beta * x + u

        max_holding_days = 5
        res = compute_capm_hac(
            portfolio_returns=y,
            benchmark_returns=x,
            risk_free_returns=None,
            max_holding_days=max_holding_days,
        )
        self.assertEqual(res["status"], "ok")

        # Independent analytical OLS + Newey-West HAC calculation
        design = np.column_stack([np.ones(n), x])
        theta, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
        resid = y - design @ theta
        xtx_inv = np.linalg.inv(design.T @ design)
        scores = design * resid[:, None]

        expected_lag = min(n - 3, max(int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))), max_holding_days))
        self.assertEqual(res["hac_lags_used"], expected_lag)

        omega = scores.T @ scores
        for lag in range(1, expected_lag + 1):
            w = 1.0 - lag / (expected_lag + 1.0)
            gamma = scores[lag:].T @ scores[:-lag]
            omega = omega + w * (gamma + gamma.T)
        cov_hac = xtx_inv @ omega @ xtx_inv
        expected_se_hac = math.sqrt(float(cov_hac[0, 0]))
        expected_t_hac = float(theta[0]) / expected_se_hac

        sigma2_ols = float(np.dot(resid, resid) / (n - 2))
        expected_se_ols = math.sqrt(sigma2_ols * float(xtx_inv[0, 0]))

        self.assertAlmostEqual(res["capm_alpha_daily"], float(theta[0]), places=12)
        self.assertAlmostEqual(res["beta"], float(theta[1]), places=12)
        self.assertAlmostEqual(res["alpha_se_hac"], expected_se_hac, places=12)
        self.assertAlmostEqual(res["alpha_t_stat_hac"], expected_t_hac, places=10)

        # Positive autocorrelation inflates HAC SE relative to naive OLS SE and shrinks |t-stat|
        self.assertGreater(res["alpha_se_hac"], expected_se_ols)
        naive_t_abs = abs(float(theta[0]) / expected_se_ols)
        self.assertLess(abs(res["alpha_t_stat_hac"]), naive_t_abs)
        json.dumps(res, allow_nan=False)

    def test_bounded_hac_lag_for_small_n_and_large_holding_days(self):
        rng = np.random.default_rng(11)
        n = 35
        bench = rng.normal(0.0005, 0.01, size=n)
        port = 1.1 * bench + rng.normal(0.0003, 0.004, size=n)

        res = compute_capm_hac(
            portfolio_returns=port,
            benchmark_returns=bench,
            max_holding_days=40,
        )
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["hac_lags_used"], 32)
        self.assertLess(res["hac_lags_used"], n - 2)
        self.assertGreaterEqual(res["hac_lags_used"], 0)
        json.dumps(res, allow_nan=False)

    def test_strict_finite_rejection_and_missing_benchmark_null_without_nan(self):
        rng = np.random.default_rng(22)
        port = rng.normal(0.001, 0.01, size=45).tolist()
        bench = rng.normal(0.0005, 0.01, size=45).tolist()

        # Non-finite portfolio input fails closed in both CAPM and Four-Pillar
        bad_port = list(port)
        bad_port[12] = float("nan")
        res_capm_bad = compute_capm_hac(bad_port, bench)
        self.assertEqual(res_capm_bad["status"], "invalid_non_finite_input")
        self.assertIsNone(res_capm_bad["capm_alpha_annualized"])
        json.dumps(res_capm_bad, allow_nan=False)

        res_four_bad = compute_four_pillar_metrics(bad_port, benchmark_returns=bench)
        self.assertEqual(res_four_bad["status"], "invalid_non_finite_input")
        self.assertFalse(res_four_bad["is_statistically_significant"])
        json.dumps(res_four_bad, allow_nan=False)

        # Missing benchmark discloses unavailable Alpha without NaN while still computing portfolio risk metrics
        res_missing_bench = compute_four_pillar_metrics(
            port,
            benchmark_returns=None,
            max_holding_days=5,
        )
        self.assertEqual(res_missing_bench["status"], "ok")
        self.assertTrue(res_missing_bench["benchmark_unavailable"])
        self.assertEqual(res_missing_bench["benchmark_status"], "benchmark_unavailable")
        for key in (
            "benchmark_return",
            "excess_return",
            "capm_alpha_annualized",
            "beta",
            "alpha_t_stat_hac",
            "alpha_p_value_hac",
            "information_ratio",
        ):
            self.assertIsNone(res_missing_bench[key])
        self.assertIsNotNone(res_missing_bench["sharpe_annualized"])
        self.assertIsNotNone(res_missing_bench["max_drawdown"])
        json.dumps(res_missing_bench, allow_nan=False)

        # Length mismatch raises ValueError
        with self.assertRaises(ValueError):
            compute_capm_hac(port, bench[:-1])

    def test_capm_insufficient_samples_and_zero_variance_guards(self):
        rng = np.random.default_rng(33)
        short_p = rng.normal(0.001, 0.01, size=20).tolist()
        short_b = rng.normal(0.001, 0.01, size=20).tolist()
        res_short = compute_capm_hac(short_p, short_b)
        self.assertEqual(res_short["status"], "insufficient_samples")
        self.assertIsNone(res_short["capm_alpha_annualized"])
        self.assertIsNone(res_short["beta"])

        flat_b = [0.001] * 40
        valid_p = rng.normal(0.001, 0.01, size=40).tolist()
        res_flat = compute_capm_hac(valid_p, flat_b)
        self.assertEqual(res_flat["status"], "insufficient_samples")
        self.assertIsNone(res_flat["beta"])

        # Identical portfolio and benchmark -> IR is None
        res_zero_ir = compute_capm_hac(valid_p, valid_p)
        self.assertEqual(res_zero_ir["status"], "ok")
        self.assertIsNone(res_zero_ir["information_ratio"])
        self.assertAlmostEqual(res_zero_ir["beta"], 1.0, places=10)
        json.dumps(res_zero_ir, allow_nan=False)

    def test_four_pillar_sortino_calmar_underwater_and_yearly_monthly_matrix(self):
        # 1. Zero downside deviation -> sortino_annualized is None + zero_downside_deviation
        rf = [0.0001] * 40
        all_above_rf = [0.0005 + 0.0001 * (i % 3) for i in range(40)]
        res_no_down = compute_four_pillar_metrics(all_above_rf, risk_free_returns=rf)
        self.assertIsNone(res_no_down["sortino_annualized"])
        self.assertEqual(res_no_down["sortino_status"], "zero_downside_deviation")
        self.assertIsNone(res_no_down["calmar_ratio"])  # N < 252
        self.assertEqual(res_no_down["max_drawdown"], 0.0)
        self.assertEqual(res_no_down["max_underwater_sessions"], 0)
        self.assertFalse(res_no_down["max_underwater_is_right_censored"])

        # 2. Underwater streak & right-censoring
        # +10%, -20%, +5% -> underwater for 2 sessions, ends below peak -> right_censored=True
        rets_censored = [0.10, -0.20, 0.05] * 10
        # Build explicit path where peak is reached early and never recovered
        rets_open = [0.10, -0.20, 0.02, 0.01] + [0.0001] * 26
        res_open = compute_four_pillar_metrics(rets_open)
        self.assertTrue(res_open["max_underwater_is_right_censored"])
        self.assertEqual(res_open["max_underwater_sessions"], 29)
        self.assertAlmostEqual(res_open["max_drawdown"], 0.20, places=10)

        # Recovers cleanly at the end -> right_censored=False
        rets_recovered = [0.10, -0.10, -0.05, 0.30] + [0.001] * 26
        res_rec = compute_four_pillar_metrics(rets_recovered)
        self.assertFalse(res_rec["max_underwater_is_right_censored"])
        self.assertEqual(res_rec["max_underwater_sessions"], 2)

        # 3. Full-year >= 252 sessions yields Calmar ratio and yearly/monthly matrix
        rng = np.random.default_rng(44)
        n_full = 260
        start_d = date(2024, 12, 1)
        dates = [start_d + timedelta(days=i) for i in range(n_full)]
        rets_full = rng.normal(0.0012, 0.01, size=n_full)
        res_full = compute_four_pillar_metrics(
            rets_full,
            session_dates=dates,
            max_holding_days=7,
            risk_free_basis="constant_twd_0.015",
        )
        self.assertEqual(res_full["status"], "ok")
        self.assertEqual(res_full["risk_free_basis"], "constant_twd_0.015")
        self.assertGreaterEqual(res_full["block_length_used"], 7)
        self.assertIsNotNone(res_full["calmar_ratio"])
        self.assertAlmostEqual(
            res_full["calmar_ratio"],
            res_full["cagr"] / res_full["max_drawdown"],
            places=12,
        )
        self.assertIn("2024", res_full["yearly_monthly_returns"])
        self.assertIn("2025", res_full["yearly_monthly_returns"])
        self.assertIn("12", res_full["yearly_monthly_returns"]["2024"]["months"])
        json.dumps(res_full, allow_nan=False)
        del rets_censored  # silence unused lint if any

    def test_adjust_multiple_testing_bonferroni_and_bh_fdr(self):
        p_vals = [0.01, None, 0.04, 0.03, None]
        adj = adjust_multiple_testing(p_vals)
        self.assertEqual(adj["trials_total"], 5)
        self.assertEqual(adj["valid_family_size"], 3)

        self.assertAlmostEqual(adj["bonferroni_p_values"][0], 0.03, places=12)
        self.assertIsNone(adj["bonferroni_p_values"][1])
        self.assertAlmostEqual(adj["bonferroni_p_values"][2], 0.12, places=12)
        self.assertAlmostEqual(adj["bonferroni_p_values"][3], 0.09, places=12)
        self.assertIsNone(adj["bonferroni_p_values"][4])

        # BH-FDR step-up: sorted [0.01, 0.03, 0.04] -> raw [0.03, 0.045, 0.04] -> cummin [0.03, 0.04, 0.04]
        self.assertAlmostEqual(adj["bh_fdr_p_values"][0], 0.03, places=12)
        self.assertIsNone(adj["bh_fdr_p_values"][1])
        self.assertAlmostEqual(adj["bh_fdr_p_values"][2], 0.04, places=12)
        self.assertAlmostEqual(adj["bh_fdr_p_values"][3], 0.04, places=12)
        self.assertIsNone(adj["bh_fdr_p_values"][4])
        json.dumps(adj, allow_nan=False)

        # All-None family
        empty_adj = adjust_multiple_testing([None, None])
        self.assertEqual(empty_adj["valid_family_size"], 0)
        self.assertEqual(empty_adj["bonferroni_p_values"], [None, None])
        self.assertEqual(empty_adj["bh_fdr_p_values"], [None, None])

        # Invalid p-value raises ValueError
        for invalid in (-0.01, 1.01, float("nan"), True):
            with self.assertRaises(ValueError):
                adjust_multiple_testing([0.05, invalid])  # type: ignore[list-item]

    def test_capm_ill_conditioned_and_zero_hac_var_report_hac_unavailable(self):
        rng = np.random.default_rng(123)
        n = 40
        bench = rng.normal(0.0005, 0.01, size=n).tolist()

        # 1. Constant non-zero alpha -> zero residuals -> HAC variance=0 & alpha_t_stat_hac is None -> hac_unavailable
        port_const_alpha = [b + 0.002 for b in bench]
        res_zero_hac = compute_capm_hac(port_const_alpha, bench)
        self.assertEqual(res_zero_hac["status"], "hac_unavailable")
        self.assertEqual(res_zero_hac["capm_status"], "hac_unavailable")
        self.assertIsNone(res_zero_hac["alpha_t_stat_hac"])

        four_zero_hac = compute_four_pillar_metrics(port_const_alpha, benchmark_returns=bench)
        self.assertEqual(four_zero_hac["benchmark_status"], "hac_unavailable")
        self.assertEqual(four_zero_hac["capm_status"], "hac_unavailable")
        self.assertTrue(four_zero_hac["benchmark_unavailable"])
        json.dumps(four_zero_hac, allow_nan=False)

        # 2. Ill-conditioned XtX (cond > 1e12 -> pinv fallback) -> hac_unavailable
        bench_ill = [1e4 + 0.01 * ((-1) ** i) for i in range(n)]
        port_ill = rng.normal(0.001, 0.01, size=n).tolist()
        res_ill = compute_capm_hac(port_ill, bench_ill)
        self.assertEqual(res_ill["status"], "hac_unavailable")
        self.assertEqual(res_ill["capm_status"], "hac_unavailable")

        four_ill = compute_four_pillar_metrics(port_ill, benchmark_returns=bench_ill)
        self.assertEqual(four_ill["benchmark_status"], "hac_unavailable")
        self.assertTrue(four_ill["benchmark_unavailable"])
        json.dumps(four_ill, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
