"""Unit tests for stochastic volatility simulation, aggregation, and VaR backtesting."""

from __future__ import annotations

import unittest

import numpy as np

from fin_econometrics.stochastic_vol import (
    SVParams,
    backtest_var,
    compute_garch_var,
    simulate_sv,
    subsample_returns,
)


class TestStochasticVolAndVaR(unittest.TestCase):
    """Tests for SV generation, vectorized subsampling, and Kupiec VaR backtest."""

    def test_simulate_sv_deterministic_and_positive_sigma(self) -> None:
        params = SVParams(mu=-2.0, phi=0.98, sigma_v=0.1, sigma_0=0.02)
        r1, s1 = simulate_sv(500, params=params, seed=42)
        r2, s2 = simulate_sv(500, params=params, seed=42)
        np.testing.assert_array_equal(r1, r2)
        np.testing.assert_array_equal(s1, s2)
        self.assertEqual(len(r1), 500)
        self.assertTrue(np.all(s1 > 0.0))
        self.assertAlmostEqual(s1[0], params.sigma_0, places=12)

    def test_subsample_returns_exact_block_sums(self) -> None:
        arr = np.arange(1, 13, dtype=float)
        sub = subsample_returns(arr, freq=4)
        np.testing.assert_array_equal(sub, np.array([10.0, 26.0, 42.0]))

        # Trailing remainder observations are dropped cleanly.
        sub_rem = subsample_returns(np.arange(1, 12, dtype=float), freq=4)
        np.testing.assert_array_equal(sub_rem, np.array([10.0, 26.0]))

    def test_subsample_returns_validation(self) -> None:
        with self.assertRaises(ValueError):
            subsample_returns(np.array([1.0, 2.0]), freq=0)
        with self.assertRaises(ValueError):
            subsample_returns(np.array([1.0, 2.0]), freq=5)

    def test_compute_garch_var_positive_threshold_convention(self) -> None:
        rng = np.random.default_rng(55)
        r = rng.normal(0.0, 0.01, size=300)
        var_loss, sigma2 = compute_garch_var(r, (1e-6, 0.08, 0.88), confidence=0.99)
        self.assertTrue(np.all(var_loss > 0.0))
        self.assertEqual(len(var_loss), len(r))
        self.assertEqual(len(sigma2), len(r))

    def test_backtest_var_calibrated_vs_underestimated(self) -> None:
        rng = np.random.default_rng(77)
        n = 5000
        sigma = 0.01
        r = rng.normal(0.0, sigma, size=n)

        # Correctly calibrated 99% normal VaR threshold.
        good_var = np.full(n, sigma * 2.326347874)
        bt_good = backtest_var(r, good_var, confidence=0.99)
        self.assertFalse(bt_good.reject_h0)
        self.assertAlmostEqual(bt_good.observed_rate, 0.01, delta=0.005)

        # Severely underestimated VaR threshold.
        bad_var = np.full(n, sigma * 1.5)
        bt_bad = backtest_var(r, bad_var, confidence=0.99)
        self.assertTrue(bt_bad.reject_h0)
        self.assertLess(bt_bad.kupiec_pvalue, 1e-6)

    def test_backtest_var_boundary_cases_no_warnings(self) -> None:
        r = np.zeros(100)
        v_high = np.full(100, 1.0)
        bt_zero = backtest_var(r, v_high, confidence=0.99)
        self.assertEqual(bt_zero.n_violations, 0)
        self.assertGreater(bt_zero.kupiec_lr, 0.0)
        self.assertTrue(np.isfinite(bt_zero.kupiec_pvalue))

        r_bad = np.full(100, -2.0)
        bt_all = backtest_var(r_bad, v_high, confidence=0.99)
        self.assertEqual(bt_all.n_violations, 100)
        self.assertGreater(bt_all.kupiec_lr, 0.0)
        self.assertTrue(np.isfinite(bt_all.kupiec_pvalue))


if __name__ == "__main__":
    unittest.main()
