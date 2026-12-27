"""Unit tests for Newey-West HAC variance and volatility equality tests."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from fin_econometrics.volatility_tests import (
    hac_variance,
    paired_volatility_equality_test,
    volatility_equality_test,
)


class TestVolatilityTests(unittest.TestCase):
    """Tests for HAC variance estimation and regime/cross-market tests."""

    def test_hac_variance_matches_sample_variance_at_lag_zero(self) -> None:
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        expected = float(np.var(x, ddof=0))
        self.assertAlmostEqual(hac_variance(x, max_lag=0), expected, places=12)

    def test_hac_variance_higher_for_positively_autocorrelated_series(self) -> None:
        rng = np.random.default_rng(123)
        n = 1500
        eps = rng.standard_normal(n)
        ar = np.empty(n)
        ar[0] = eps[0]
        for t in range(1, n):
            ar[t] = 0.7 * ar[t - 1] + eps[t]
        self.assertGreater(hac_variance(ar), float(np.var(ar)) * 2.0)

    def test_hac_variance_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            hac_variance(np.array([1.0]))
        with self.assertRaises(ValueError):
            hac_variance(np.array([[1.0, 2.0], [3.0, 4.0]]))
        with self.assertRaises(ValueError):
            hac_variance(np.array([1.0, np.nan, 3.0]))
        with self.assertRaises(ValueError):
            hac_variance(np.array([1.0, 2.0, 3.0]), max_lag=-1)

    def test_two_sample_test_detects_volatility_shift(self) -> None:
        rng = np.random.default_rng(7)
        low_vol = rng.normal(0.0, 0.008, size=1000)
        high_vol = rng.normal(0.0, 0.020, size=1000)
        res = volatility_equality_test(low_vol, high_vol, label1="Low", label2="High")
        self.assertTrue(res.reject_h0)
        self.assertFalse(res.paired)
        self.assertLess(res.t_stat, 0.0)
        self.assertLess(res.p_value, 1e-6)

    def test_two_sample_test_retains_equal_volatility(self) -> None:
        rng = np.random.default_rng(19)
        s1 = rng.normal(0.0, 0.01, size=1200)
        s2 = rng.normal(0.0, 0.01, size=1200)
        res = volatility_equality_test(s1, s2, label1="A", label2="B")
        self.assertFalse(res.reject_h0)
        self.assertGreater(res.p_value, 0.05)

    def test_paired_test_aligns_dates_and_detects_spread(self) -> None:
        rng = np.random.default_rng(99)
        dates_a = pd.date_range("2020-01-01", periods=600, freq="B")
        dates_b = dates_a[50:]  # Deliberately shifted index
        common_shock = rng.normal(0.0, 0.01, size=600)
        r1 = pd.Series(common_shock * 1.5, index=dates_a)
        r2 = pd.Series(common_shock[50:] * 1.0, index=dates_b)

        res = paired_volatility_equality_test(r1, r2, label1="M1", label2="M2")
        self.assertTrue(res.paired)
        self.assertEqual(res.n1, 550)
        self.assertEqual(res.n2, 550)
        self.assertTrue(res.reject_h0)
        self.assertGreater(res.t_stat, 0.0)

    def test_paired_test_requires_overlapping_dates(self) -> None:
        s1 = pd.Series([0.01, -0.02], index=pd.date_range("2020-01-01", periods=2))
        s2 = pd.Series([0.01, -0.02], index=pd.date_range("2021-01-01", periods=2))
        with self.assertRaises(ValueError):
            paired_volatility_equality_test(s1, s2)


if __name__ == "__main__":
    unittest.main()
