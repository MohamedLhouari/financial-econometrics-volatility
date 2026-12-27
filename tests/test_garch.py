"""Unit tests for GARCH(1,1), T-GARCH(1,1), E-GARCH(1,1), and Wald leverage tests."""

from __future__ import annotations

import unittest

import numpy as np

from fin_econometrics.garch import (
    egarch_filter,
    fit_egarch,
    fit_garch11,
    fit_tgarch,
    garch11_filter,
    leverage_test_wald,
    tgarch_filter,
)


def _simulate_tgarch(
    n: int,
    omega: float,
    alpha_minus: float,
    alpha_plus: float,
    beta: float,
    seed: int = 42,
) -> np.ndarray:
    """Generate a synthetic T-GARCH(1,1) return series."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n)
    r = np.zeros(n)
    s2 = np.zeros(n)
    uncond = omega / max(1.0 - 0.5 * (alpha_minus + alpha_plus) - beta, 0.02)
    s2[0] = uncond
    r[0] = np.sqrt(s2[0]) * z[0]
    for t in range(1, n):
        coeff = alpha_minus if r[t - 1] < 0.0 else alpha_plus
        s2[t] = omega + coeff * (r[t - 1] ** 2) + beta * s2[t - 1]
        r[t] = np.sqrt(s2[t]) * z[t]
    return r


class TestGarchModels(unittest.TestCase):
    """Tests for conditional variance filters, MLE convergence, and Wald tests."""

    def test_garch11_filter_matches_explicit_loop(self) -> None:
        rng = np.random.default_rng(10)
        r = rng.normal(0.0, 0.012, size=200)
        omega, alpha, beta = 2e-6, 0.09, 0.87

        expected = np.full(len(r), np.var(r))
        for t in range(1, len(r)):
            expected[t] = omega + alpha * (r[t - 1] ** 2) + beta * expected[t - 1]

        actual = garch11_filter((omega, alpha, beta), r)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-15)

    def test_tgarch_filter_matches_explicit_loop(self) -> None:
        rng = np.random.default_rng(11)
        r = rng.normal(0.0, 0.012, size=200)
        omega, alpha_m, alpha_p, beta = 2e-6, 0.14, 0.02, 0.86

        expected = np.full(len(r), np.var(r))
        for t in range(1, len(r)):
            coeff = alpha_m if r[t - 1] < 0.0 else alpha_p
            expected[t] = omega + coeff * (r[t - 1] ** 2) + beta * expected[t - 1]

        actual, std_resid = tgarch_filter((omega, alpha_m, alpha_p, beta), r)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(std_resid, r / np.sqrt(expected), rtol=1e-12, atol=1e-15)

    def test_fit_garch11_recovers_parameters_and_moves_from_init(self) -> None:
        true_alpha, true_beta = 0.12, 0.80
        r = _simulate_tgarch(
            n=3000,
            omega=8e-6,
            alpha_minus=true_alpha,
            alpha_plus=true_alpha,
            beta=true_beta,
            seed=101,
        )
        fit = fit_garch11(r)
        self.assertTrue(fit.converged)
        self.assertAlmostEqual(fit.alpha, true_alpha, delta=0.05)
        self.assertAlmostEqual(fit.beta, true_beta, delta=0.07)
        self.assertLess(fit.persistence, 1.0)
        self.assertGreater(abs(fit.alpha - 0.08) + abs(fit.beta - 0.88), 0.02)

    def test_fit_tgarch_and_wald_detect_strong_asymmetry(self) -> None:
        r = _simulate_tgarch(
            n=3500,
            omega=4e-6,
            alpha_minus=0.18,
            alpha_plus=0.02,
            beta=0.82,
            seed=202,
        )
        fit = fit_tgarch(r)
        self.assertTrue(fit.converged)
        self.assertGreater(fit.alpha_minus, fit.alpha_plus + 0.06)
        self.assertLess(fit.persistence, 1.0)

        wald = leverage_test_wald(fit, r)
        self.assertTrue(wald.reject_h0)
        self.assertLess(wald.p_value, 0.01)
        self.assertGreater(wald.diff, 0.0)

    def test_wald_retains_symmetric_process(self) -> None:
        r = _simulate_tgarch(
            n=3000,
            omega=5e-6,
            alpha_minus=0.09,
            alpha_plus=0.09,
            beta=0.85,
            seed=303,
        )
        fit = fit_tgarch(r)
        wald = leverage_test_wald(fit, r)
        self.assertFalse(wald.reject_h0)
        self.assertGreater(wald.p_value, 0.05)

    def test_fit_egarch_detects_negative_leverage_gamma(self) -> None:
        r = _simulate_tgarch(
            n=3000,
            omega=4e-6,
            alpha_minus=0.18,
            alpha_plus=0.02,
            beta=0.82,
            seed=404,
        )
        fit = fit_egarch(r)
        self.assertLess(fit.gamma, 0.0)
        sigma2, _ = egarch_filter(fit.params, r)
        self.assertTrue(np.all(sigma2 > 0.0))


if __name__ == "__main__":
    unittest.main()
