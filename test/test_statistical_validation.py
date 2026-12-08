"""
test/test_statistical_validation.py - Tests for backtest.statistical_validation.
Validates:
1. Deterministic bit-identical p-values and confidence intervals under same random_seed.
2. Zero-variance and all-zero return series guards (degenerate_zero_variance, p_value=1.0, 0 NaN).
3. Sample count guards for daily returns (T < 30) and trade returns (M < 10).
4. High alpha positive drift yields p < 0.05 and is_statistically_significant=True.
5. Random zero-mean noise does not produce false significance.
6. JSON serialization with allow_nan=False.
"""

import json
import unittest
import numpy as np

from backtest.statistical_validation import validate_returns_significance, _calc_max_drawdown


class TestStatisticalValidation(unittest.TestCase):

    def test_bit_identical_reproducibility(self):
        rng = np.random.default_rng(12345)
        d_rets = rng.normal(0.001, 0.015, size=60).tolist()
        t_rets = rng.normal(0.02, 0.05, size=25).tolist()

        res1 = validate_returns_significance(d_rets, t_rets, random_seed=42)
        res2 = validate_returns_significance(d_rets, t_rets, random_seed=42)

        self.assertEqual(res1["status"], "ok")
        self.assertEqual(res1["p_value_return"], res2["p_value_return"])
        self.assertEqual(res1["p_value_max_drawdown"], res2["p_value_max_drawdown"])
        self.assertEqual(res1["sharpe_ci_low"], res2["sharpe_ci_low"])
        self.assertEqual(res1["sharpe_ci_high"], res2["sharpe_ci_high"])
        self.assertEqual(res1["mc_95_worst_drawdown"], res2["mc_95_worst_drawdown"])

    def test_zero_variance_guard(self):
        # All-zero daily returns (T = 50)
        zeros = [0.0] * 50
        res = validate_returns_significance(daily_returns=zeros)

        self.assertEqual(res["status"], "degenerate_zero_variance")
        self.assertEqual(res["p_value_return"], 1.0)
        self.assertFalse(res["is_statistically_significant"])
        self.assertEqual(res["observed_sharpe"], 0.0)
        self.assertEqual(res["sharpe_ci_low"], 0.0)
        self.assertEqual(res["sharpe_ci_high"], 0.0)

        # Constant non-zero daily returns (std = 0.0)
        constants = [0.005] * 40
        res_const = validate_returns_significance(daily_returns=constants)
        self.assertEqual(res_const["status"], "degenerate_zero_variance")
        self.assertEqual(res_const["p_value_return"], 1.0)
        self.assertFalse(res_const["is_statistically_significant"])

        # Check JSON allow_nan=False
        dumped = json.dumps(res, allow_nan=False)
        self.assertTrue(len(dumped) > 0)

    def test_minimum_sample_guards(self):
        # T = 15 (< 30) and M = 5 (< 10)
        short_d = [0.01] * 15
        short_t = [0.02] * 5
        res = validate_returns_significance(daily_returns=short_d, trade_returns=short_t)

        self.assertEqual(res["status"], "insufficient_samples")
        self.assertIsNone(res["p_value_return"])
        self.assertIsNone(res["p_value_max_drawdown"])
        self.assertFalse(res["is_statistically_significant"])

    def test_high_alpha_significance(self):
        # Strong consistent positive returns (mean = 1.5% daily, vol = 1.0% daily, T = 80)
        rng = np.random.default_rng(999)
        alpha_rets = rng.normal(0.015, 0.010, size=80).tolist()
        trades = rng.normal(0.05, 0.02, size=30).tolist()

        res = validate_returns_significance(alpha_rets, trades, random_seed=42)

        self.assertEqual(res["status"], "ok")
        self.assertTrue(res["p_value_return"] < 0.01)
        self.assertTrue(res["sharpe_ci_low"] > 0)
        self.assertTrue(res["is_statistically_significant"])

    def test_random_noise_not_significant(self):
        # Pure zero-mean noise (mean = 0.0, vol = 2.0% daily, T = 100)
        rng = np.random.default_rng(777)
        noise_rets = rng.normal(0.0, 0.020, size=100).tolist()

        res = validate_returns_significance(noise_rets, random_seed=42)

        self.assertEqual(res["status"], "ok")
        # Should not be statistically significant
        self.assertFalse(res["is_statistically_significant"])
        # Sharpe CI should cover zero (ci_low < 0 and ci_high > 0)
        self.assertTrue(res["sharpe_ci_low"] <= 0)

    def test_calc_max_drawdown_helper(self):
        # +10%, -20%, +10% -> 1.10 -> 0.88 -> 0.968; max drawdown from 1.10 to 0.88 is 0.22/1.10 = 20%
        rets = np.array([0.10, -0.20, 0.10])
        dd = _calc_max_drawdown(rets)
        self.assertAlmostEqual(dd, 0.20, places=4)

    def test_strict_finite_rejects_non_finite_inputs(self):
        valid_rets = [0.002] * 40
        for bad_item in (None, float("nan"), float("inf"), float("-inf"), "not_a_number", True):
            bad_daily = valid_rets[:20] + [bad_item] + valid_rets[21:]
            res = validate_returns_significance(daily_returns=bad_daily, strict_finite=True)
            self.assertEqual(res["status"], "invalid_non_finite_input")
            self.assertFalse(res["is_statistically_significant"])
            self.assertIsNone(res["p_value_return"])
            self.assertIsNone(res["p_value_return_one_sided_rademacher"])
            self.assertIsNone(res["sharpe_ci_low"])
            self.assertIsNone(res["sharpe_ci_high"])
            json.dumps(res, allow_nan=False)

        # Non-finite in risk_free_returns must also fail closed when strict_finite=True
        bad_rf = [0.0001] * 39 + [float("nan")]
        res_rf = validate_returns_significance(
            daily_returns=valid_rets,
            risk_free_returns=bad_rf,
            strict_finite=True,
        )
        self.assertEqual(res_rf["status"], "invalid_non_finite_input")
        self.assertFalse(res_rf["is_statistically_significant"])

        # Backward-compatible default strict_finite=False filters out non-finite elements
        rng = np.random.default_rng(101)
        mixed = rng.normal(0.015, 0.01, size=40).tolist()
        mixed[5] = None
        mixed[10] = float("nan")
        res_lenient = validate_returns_significance(daily_returns=mixed)
        self.assertEqual(res_lenient["status"], "ok")
        self.assertEqual(res_lenient["daily_sample_count"], 38)

    def test_risk_free_excess_alignment_and_length_mismatch(self):
        rng = np.random.default_rng(55)
        d_rets = rng.normal(0.0005, 0.005, size=80).tolist()
        # Length mismatch raises ValueError
        with self.assertRaises(ValueError):
            validate_returns_significance(daily_returns=d_rets, risk_free_returns=[0.0001] * 79)

        # High risk-free rate turns positive raw drift into negative excess Sharpe
        rf_high = [0.0025] * 80
        res = validate_returns_significance(
            daily_returns=d_rets,
            risk_free_returns=rf_high,
            strict_finite=True,
        )
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["risk_free_basis"], "series")
        self.assertEqual(res["rademacher_tail"], "one_sided_upper")
        self.assertEqual(res["p_value_return"], res["p_value_return_one_sided_rademacher"])
        self.assertLess(res["observed_sharpe"], 0.0)
        self.assertGreater(res["p_value_return_one_sided_rademacher"], 0.5)
        self.assertFalse(res["is_statistically_significant"])

        # Zero excess variance (r_p == r_f every day even if r_f fluctuates)
        varying_rf = rng.normal(0.0002, 0.0001, size=50).tolist()
        res_zero_excess = validate_returns_significance(
            daily_returns=varying_rf,
            risk_free_returns=varying_rf,
            strict_finite=True,
        )
        self.assertEqual(res_zero_excess["status"], "degenerate_zero_variance")
        self.assertEqual(res_zero_excess["observed_sharpe"], 0.0)
        self.assertEqual(res_zero_excess["p_value_return_one_sided_rademacher"], 1.0)

    def test_excess_rademacher_avoids_log1p_domain_crash_and_custom_block_length(self):
        rng = np.random.default_rng(77)
        d_rets = rng.normal(-0.02, 0.01, size=50).tolist()
        rf_rets = [0.001] * 50
        # Inject an extreme excess return where r_p - r_f <= -1.0
        d_rets[0] = -0.95
        rf_rets[0] = 0.10  # e_0 = -1.05 <= -1.0

        res = validate_returns_significance(
            daily_returns=d_rets,
            risk_free_returns=rf_rets,
            block_length=15,
            strict_finite=True,
        )
        self.assertEqual(res["status"], "ok")
        self.assertIsNotNone(res["p_value_return_one_sided_rademacher"])
        json.dumps(res, allow_nan=False)

        # Clamped block_length extremes (0 and > N) do not raise
        res_clamp_low = validate_returns_significance(
            daily_returns=d_rets,
            risk_free_returns=rf_rets,
            block_length=0,
            strict_finite=True,
        )
        res_clamp_high = validate_returns_significance(
            daily_returns=d_rets,
            risk_free_returns=rf_rets,
            block_length=999,
            strict_finite=True,
        )
        self.assertEqual(res_clamp_low["status"], "ok")
        self.assertEqual(res_clamp_high["status"], "ok")


if __name__ == "__main__":
    unittest.main()
