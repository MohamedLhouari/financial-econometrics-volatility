"""Stochastic volatility simulation, GARCH aggregation study, and VaR backtesting."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from scipy import stats

from fin_econometrics.garch import fit_garch11, garch11_filter

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SVParams:
    """Parameters of the discrete-time log-normal stochastic volatility model.

    Model:
        ``r_t = sigma_t * eps_t``
        ``log(sigma_t) = mu + phi * (log(sigma_{t-1}) - mu) + sigma_v * nu_t``
    with independent standard normal innovations ``eps_t`` and ``nu_t``.
    """

    mu: float = -2.0
    phi: float = 0.98
    sigma_v: float = 0.1
    sigma_0: float = 0.02


@dataclass(frozen=True)
class VaRBacktestResult:
    """Results of a Value-at-Risk Kupiec Proportion-of-Failures (POF) backtest.

    Attributes:
        confidence: Nominal VaR confidence level (e.g. ``0.99``).
        n_obs: Number of return observations evaluated.
        n_violations: Number of days where ``return < -var_loss``.
        observed_rate: Empirical exceedance proportion ``k / n``.
        expected_rate: Nominal exceedance proportion ``1 - confidence``.
        kupiec_lr: Kupiec likelihood-ratio test statistic (chi2 with df=1).
        kupiec_pvalue: Asymptotic p-value of the Kupiec test.
        reject_h0: ``True`` if ``kupiec_pvalue < alpha``.
        mean_var_pct: Mean positive VaR loss threshold in percent.
        violations: Boolean array marking exceedance dates.
    """

    confidence: float
    n_obs: int
    n_violations: int
    observed_rate: float
    expected_rate: float
    kupiec_lr: float
    kupiec_pvalue: float
    reject_h0: bool
    mean_var_pct: float
    violations: np.ndarray


def simulate_sv(
    n: int,
    params: SVParams = SVParams(),
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a discrete-time stochastic volatility (SV) return path.

    Args:
        n: Number of observations to generate.
        params: :class:`SVParams` model parameters.
        seed: Random seed passed to ``np.random.default_rng``.

    Returns:
        Tuple ``(returns, sigma)`` of length ``n``.

    Raises:
        ValueError: If ``n < 1``, ``sigma_0 <= 0``, or ``sigma_v < 0``.
    """
    if n < 1:
        raise ValueError("Number of observations n must be at least 1.")
    if params.sigma_0 <= 0.0:
        raise ValueError("Initial volatility sigma_0 must be strictly positive.")
    if params.sigma_v < 0.0:
        raise ValueError("Volatility-of-volatility sigma_v must be non-negative.")

    rng = np.random.default_rng(seed)
    nu = rng.standard_normal(n)
    eps = rng.standard_normal(n)

    log_sigma = np.empty(n, dtype=float)
    log_sigma[0] = float(np.log(params.sigma_0))
    for t in range(1, n):
        log_sigma[t] = (
            params.mu
            + params.phi * (log_sigma[t - 1] - params.mu)
            + params.sigma_v * nu[t]
        )

    sigma = np.exp(log_sigma)
    returns = sigma * eps
    return returns, sigma


def subsample_returns(high_freq_returns: np.ndarray, freq: int) -> np.ndarray:
    """Aggregate high-frequency log-returns into non-overlapping blocks.

    Args:
        high_freq_returns: 1D array of log-returns at the base frequency.
        freq: Aggregation factor (``freq=5`` sums every 5 consecutive returns).

    Returns:
        Aggregated 1D array of length ``len(high_freq_returns) // freq``.

    Raises:
        ValueError: If ``freq < 1`` or input is shorter than ``freq``.
    """
    if freq < 1:
        raise ValueError("Aggregation frequency must be at least 1.")
    arr = np.asarray(high_freq_returns, dtype=float)
    n_sub = len(arr) // freq
    if n_sub < 1:
        raise ValueError(
            f"Input length ({len(arr)}) is smaller than aggregation frequency ({freq})."
        )
    return arr[: n_sub * freq].reshape(n_sub, freq).sum(axis=1)


def study_garch_convergence(
    n_obs: int,
    frequencies: list[int],
    n_simulations: int = 20,
    sv_params: SVParams = SVParams(),
    base_seed: int = 42,
    min_subsampled_obs: int = 50,
) -> dict[int, dict[str, list[float]]]:
    """Study how GARCH(1,1) MLE estimates behave under temporal aggregation.

    For each Monte Carlo replication, simulates a path from the specified
    :class:`SVParams`, aggregates returns at each frequency in ``frequencies``,
    and fits GARCH(1,1).

    Args:
        n_obs: Length of each simulated high-frequency SV path.
        frequencies: List of integer aggregation factors (e.g. ``[1, 5, 10, 20]``).
        n_simulations: Number of Monte Carlo replications.
        sv_params: SV data-generating parameters used consistently across all runs.
        base_seed: Base RNG seed (replication ``i`` uses ``base_seed + i * 100``).
        min_subsampled_obs: Minimum aggregated sample size required to fit GARCH.

    Returns:
        Nested dictionary mapping ``freq -> {"omega", "alpha", "beta", "ll"}``
        to lists of fitted values across replications.
    """
    results: dict[int, dict[str, list[float]]] = {
        freq: {"omega": [], "alpha": [], "beta": [], "ll": []} for freq in frequencies
    }

    for sim in range(n_simulations):
        r_sim, _ = simulate_sv(n_obs, params=sv_params, seed=base_seed + sim * 100)
        for freq in frequencies:
            if len(r_sim) // freq < min_subsampled_obs:
                logger.warning(
                    "Skipping freq=1/%d on simulation %d: fewer than %d aggregated obs.",
                    freq,
                    sim,
                    min_subsampled_obs,
                )
                continue
            r_sub = subsample_returns(r_sim, freq)
            try:
                fit = fit_garch11(r_sub)
                results[freq]["omega"].append(fit.omega)
                results[freq]["alpha"].append(fit.alpha)
                results[freq]["beta"].append(fit.beta)
                results[freq]["ll"].append(fit.log_likelihood)
            except Exception as exc:
                logger.warning(
                    "GARCH(1,1) fit failed on simulation %d, freq=1/%d: %s",
                    sim,
                    freq,
                    exc,
                )

    return results


def compute_garch_var(
    returns: np.ndarray,
    params: tuple[float, float, float] | np.ndarray,
    confidence: float = 0.99,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute one-step-ahead Gaussian GARCH(1,1) Value-at-Risk loss thresholds.

    Sign convention:
        ``var_loss`` is a strictly **positive** loss magnitude such that a
        VaR exceedance occurs when ``returns[t] < -var_loss[t]``.

    Args:
        returns: 1D array of daily decimal log-returns.
        params: GARCH(1,1) parameters ``(omega, alpha, beta)``.
        confidence: Nominal confidence level strictly between 0 and 1.

    Returns:
        Tuple ``(var_loss, sigma2)`` of 1D arrays.

    Raises:
        ValueError: If ``confidence`` is not strictly between 0 and 1.
    """
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must be strictly between 0 and 1.")

    arr = np.asarray(returns, dtype=float)
    sigma2 = garch11_filter(params, arr)
    z_quantile = abs(float(stats.norm.ppf(1.0 - confidence)))
    var_loss = np.sqrt(sigma2) * z_quantile
    return var_loss, sigma2


def backtest_var(
    returns: np.ndarray,
    var_loss: np.ndarray,
    confidence: float = 0.99,
    alpha: float = 0.05,
) -> VaRBacktestResult:
    """Backtest VaR loss thresholds using the Kupiec POF likelihood-ratio test.

    Args:
        returns: 1D array of realized decimal log-returns.
        var_loss: 1D array of **positive** VaR loss thresholds.
        confidence: Nominal VaR confidence level (e.g. ``0.99``).
        alpha: Significance level for ``reject_h0``.

    Returns:
        A :class:`VaRBacktestResult` containing violation counts and Kupiec stats.

    Raises:
        ValueError: If arrays have mismatched shapes, are empty, or ``var_loss``
            contains negative values.
    """
    r = np.asarray(returns, dtype=float)
    v = np.asarray(var_loss, dtype=float)
    if r.shape != v.shape or r.ndim != 1 or len(r) == 0:
        raise ValueError("returns and var_loss must be non-empty 1D arrays of equal length.")
    if np.any(v < 0.0):
        raise ValueError("var_loss must use positive loss thresholds.")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must be strictly between 0 and 1.")

    violations = r < -v
    n_obs = len(r)
    k = int(np.sum(violations))
    expected_rate = 1.0 - confidence
    observed_rate = k / n_obs

    # Kupiec likelihood ratio with exact boundary handling (k = 0 or k = n).
    ll_h0 = k * np.log(expected_rate) + (n_obs - k) * np.log(1.0 - expected_rate)
    if k == 0:
        ll_h1 = 0.0
    elif k == n_obs:
        ll_h1 = 0.0
    else:
        ll_h1 = k * np.log(observed_rate) + (n_obs - k) * np.log(1.0 - observed_rate)

    kupiec_lr = max(float(-2.0 * (ll_h0 - ll_h1)), 0.0)
    kupiec_pvalue = float(1.0 - stats.chi2.cdf(kupiec_lr, df=1))

    return VaRBacktestResult(
        confidence=confidence,
        n_obs=n_obs,
        n_violations=k,
        observed_rate=observed_rate,
        expected_rate=expected_rate,
        kupiec_lr=kupiec_lr,
        kupiec_pvalue=kupiec_pvalue,
        reject_h0=bool(kupiec_pvalue < alpha),
        mean_var_pct=float(np.mean(v) * 100.0),
        violations=violations,
    )
