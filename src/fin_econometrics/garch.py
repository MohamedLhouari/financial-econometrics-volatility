"""GARCH(1,1), T-GARCH(1,1), and E-GARCH(1,1) estimation and leverage tests.

Optimization for GARCH(1,1) and T-GARCH(1,1) is performed on percentage-scaled
returns (``returns * 100``) so that ``omega`` and persistence parameters share
comparable numerical magnitudes, preventing premature L-BFGS-B/SLSQP stalls.
Reported parameters, conditional variances, log-likelihoods, and information
criteria are always returned on the original decimal-return scale so all models
are directly comparable.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.optimize import minimize
from scipy.signal import lfilter

logger = logging.getLogger(__name__)

_RETURN_SCALE = 100.0
_MIN_VARIANCE = 1e-12
_LOG_SIGMA2_CLIP = 30.0
_E_ABS_NORMAL = float(np.sqrt(2.0 / np.pi))


@dataclass(frozen=True)
class GarchFitResult:
    """Estimated GARCH(1,1) model on decimal returns."""

    omega: float
    alpha: float
    beta: float
    persistence: float
    log_likelihood: float
    aic: float
    bic: float
    sigma2: np.ndarray
    std_resid: np.ndarray
    converged: bool
    n_obs: int

    @property
    def params(self) -> tuple[float, float, float]:
        """Return ``(omega, alpha, beta)`` in decimal-return units."""
        return (self.omega, self.alpha, self.beta)


@dataclass(frozen=True)
class TGarchFitResult:
    """Estimated T-GARCH(1,1) (GJR-GARCH) model on decimal returns."""

    omega: float
    alpha_minus: float
    alpha_plus: float
    beta: float
    persistence: float
    log_likelihood: float
    aic: float
    bic: float
    sigma2: np.ndarray
    std_resid: np.ndarray
    converged: bool
    n_obs: int

    @property
    def params(self) -> tuple[float, float, float, float]:
        """Return ``(omega, alpha_minus, alpha_plus, beta)`` in decimal units."""
        return (self.omega, self.alpha_minus, self.alpha_plus, self.beta)


@dataclass(frozen=True)
class EGarchFitResult:
    """Estimated E-GARCH(1,1) model (Nelson, 1991) on decimal returns."""

    omega: float
    alpha: float
    gamma: float
    beta: float
    log_likelihood: float
    aic: float
    bic: float
    sigma2: np.ndarray
    std_resid: np.ndarray
    converged: bool
    n_obs: int

    @property
    def params(self) -> tuple[float, float, float, float]:
        """Return ``(omega, alpha, gamma, beta)``."""
        return (self.omega, self.alpha, self.gamma, self.beta)


@dataclass(frozen=True)
class WaldTestResult:
    """Wald test result for ``H0: alpha_minus = alpha_plus`` in T-GARCH(1,1)."""

    alpha_minus: float
    alpha_plus: float
    diff: float
    se_diff: float
    wald_stat: float
    p_value: float
    z_stat: float
    p_value_z: float
    covariance_method: str
    reject_h0: bool


def _gaussian_log_likelihood_terms(returns: np.ndarray, sigma2: np.ndarray) -> np.ndarray:
    """Per-observation Gaussian pseudo log-likelihood contributions."""
    return -0.5 * (np.log(2.0 * np.pi) + np.log(sigma2) + (returns**2) / sigma2)


def _information_criteria(log_ll: float, k_params: int, n_obs: int) -> tuple[float, float]:
    """Compute AIC and BIC from maximized log-likelihood."""
    aic = 2.0 * k_params - 2.0 * log_ll
    bic = k_params * float(np.log(n_obs)) - 2.0 * log_ll
    return float(aic), float(bic)


# ---------------------------------------------------------------------------
# GARCH(1,1)
# ---------------------------------------------------------------------------


def garch11_filter(
    params: tuple[float, float, float] | np.ndarray,
    returns: np.ndarray,
) -> np.ndarray:
    """Compute GARCH(1,1) conditional variances using a fast C-level recursion.

    Model:
        ``sigma^2_t = omega + alpha * r^2_{t-1} + beta * sigma^2_{t-1}``
    initialized at ``sigma^2_0 = Var(returns)``.

    Args:
        params: Sequence ``(omega, alpha, beta)``.
        returns: 1D array of return observations.

    Returns:
        1D array of conditional variances ``sigma^2_t``.
    """
    omega, alpha, beta = float(params[0]), float(params[1]), float(params[2])
    arr = np.asarray(returns, dtype=float)
    n = len(arr)
    if n == 0:
        return np.array([], dtype=float)

    u = np.empty(n, dtype=float)
    u[0] = max(float(np.var(arr)), _MIN_VARIANCE)
    if n > 1:
        u[1:] = omega + alpha * (arr[:-1] ** 2)

    sigma2 = lfilter([1.0], [1.0, -beta], u)
    return np.maximum(sigma2, _MIN_VARIANCE)


def _neg_ll_garch11(params: np.ndarray, returns: np.ndarray) -> float:
    omega, alpha, beta = params
    if omega <= 0.0 or alpha < 0.0 or beta < 0.0 or (alpha + beta) >= 0.9999:
        return 1e12
    sigma2 = garch11_filter(params, returns)
    if not np.all(np.isfinite(sigma2)):
        return 1e12
    return float(-np.sum(_gaussian_log_likelihood_terms(returns, sigma2)))


def fit_garch11(returns: np.ndarray) -> GarchFitResult:
    """Estimate a GARCH(1,1) model by Gaussian quasi-maximum likelihood.

    Uses multi-start optimization on percentage-scaled returns for strong
    numerical conditioning, then returns parameters and diagnostics on the
    original decimal-return scale.

    Args:
        returns: 1D array of daily decimal log-returns.

    Returns:
        A :class:`GarchFitResult` instance.

    Raises:
        ValueError: If fewer than 10 valid return observations are provided.
    """
    arr = np.asarray(returns, dtype=float)
    if arr.ndim != 1 or len(arr) < 10:
        raise ValueError("At least 10 1D return observations are required to fit GARCH(1,1).")

    r_pct = arr * _RETURN_SCALE
    var_pct = max(float(np.var(r_pct)), 1e-4)

    bounds = [(1e-6, var_pct * 5.0), (0.0, 0.8), (0.0, 0.999)]
    constraints = [{"type": "ineq", "fun": lambda p: 0.9995 - (p[1] + p[2])}]
    starts = [
        np.array([0.05 * var_pct, 0.08, 0.87]),
        np.array([0.02 * var_pct, 0.05, 0.93]),
        np.array([0.10 * var_pct, 0.12, 0.78]),
        np.array([0.15 * var_pct, 0.18, 0.67]),
    ]

    best_result = None
    best_val = np.inf
    for x0 in starts:
        x0_clipped = np.array(
            [np.clip(x0[i], bounds[i][0], bounds[i][1]) for i in range(3)], dtype=float
        )
        res = minimize(
            _neg_ll_garch11,
            x0_clipped,
            args=(r_pct,),
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 500, "ftol": 1e-12},
        )
        if np.isfinite(res.fun) and res.fun < best_val:
            best_val = float(res.fun)
            best_result = res

    if best_result is None:
        raise RuntimeError("GARCH(1,1) optimization failed for all starting points.")

    omega_pct, alpha, beta = best_result.x
    omega = float(omega_pct / (_RETURN_SCALE**2))
    alpha = float(alpha)
    beta = float(beta)

    sigma2 = garch11_filter((omega, alpha, beta), arr)
    std_resid = arr / np.sqrt(sigma2)
    log_ll = float(np.sum(_gaussian_log_likelihood_terms(arr, sigma2)))
    aic, bic = _information_criteria(log_ll, k_params=3, n_obs=len(arr))

    return GarchFitResult(
        omega=omega,
        alpha=alpha,
        beta=beta,
        persistence=alpha + beta,
        log_likelihood=log_ll,
        aic=aic,
        bic=bic,
        sigma2=sigma2,
        std_resid=std_resid,
        converged=bool(best_result.success),
        n_obs=len(arr),
    )


# ---------------------------------------------------------------------------
# T-GARCH(1,1) / GJR-GARCH(1,1)
# ---------------------------------------------------------------------------


def tgarch_filter(
    params: tuple[float, float, float, float] | np.ndarray,
    returns: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute T-GARCH(1,1) conditional variances and standardized residuals.

    Model:
        ``sigma^2_t = omega + alpha_minus * r^2_{t-1} * 1(r_{t-1} < 0)
                           + alpha_plus  * r^2_{t-1} * 1(r_{t-1} >= 0)
                           + beta * sigma^2_{t-1}``

    Args:
        params: Sequence ``(omega, alpha_minus, alpha_plus, beta)``.
        returns: 1D array of return observations.

    Returns:
        Tuple ``(sigma2, std_resid)``.
    """
    omega, alpha_m, alpha_p, beta = (float(params[i]) for i in range(4))
    arr = np.asarray(returns, dtype=float)
    n = len(arr)
    if n == 0:
        return np.array([], dtype=float), np.array([], dtype=float)

    u = np.empty(n, dtype=float)
    u[0] = max(float(np.var(arr)), _MIN_VARIANCE)
    if n > 1:
        prev = arr[:-1]
        prev_sq = prev**2
        neg_mask = (prev < 0.0).astype(float)
        u[1:] = omega + (alpha_m * neg_mask + alpha_p * (1.0 - neg_mask)) * prev_sq

    sigma2 = lfilter([1.0], [1.0, -beta], u)
    sigma2 = np.maximum(sigma2, _MIN_VARIANCE)
    std_resid = arr / np.sqrt(sigma2)
    return sigma2, std_resid


def _neg_ll_tgarch(params: np.ndarray, returns: np.ndarray) -> float:
    omega, alpha_m, alpha_p, beta = params
    if omega <= 0.0 or alpha_m < 0.0 or alpha_p < 0.0 or beta < 0.0:
        return 1e12
    if 0.5 * (alpha_m + alpha_p) + beta >= 0.9999:
        return 1e12
    sigma2, _ = tgarch_filter(params, returns)
    if not np.all(np.isfinite(sigma2)):
        return 1e12
    return float(-np.sum(_gaussian_log_likelihood_terms(returns, sigma2)))


def fit_tgarch(returns: np.ndarray) -> TGarchFitResult:
    """Estimate a T-GARCH(1,1) model by Gaussian quasi-maximum likelihood.

    Enforces covariance stationarity ``0.5 * (alpha_minus + alpha_plus) + beta < 1``
    under symmetric zero-mean innovations. Optimization is performed on
    percentage-scaled returns for accurate conditioning.

    Args:
        returns: 1D array of daily decimal log-returns.

    Returns:
        A :class:`TGarchFitResult` instance.

    Raises:
        ValueError: If fewer than 10 valid return observations are provided.
    """
    arr = np.asarray(returns, dtype=float)
    if arr.ndim != 1 or len(arr) < 10:
        raise ValueError("At least 10 1D return observations are required to fit T-GARCH(1,1).")

    r_pct = arr * _RETURN_SCALE
    var_pct = max(float(np.var(r_pct)), 1e-4)

    bounds = [(1e-6, var_pct * 5.0), (0.0, 0.8), (0.0, 0.8), (0.0, 0.999)]
    constraints = [{"type": "ineq", "fun": lambda p: 0.9995 - (0.5 * (p[1] + p[2]) + p[3])}]
    starts = [
        np.array([0.04 * var_pct, 0.14, 0.02, 0.88]),
        np.array([0.05 * var_pct, 0.08, 0.08, 0.86]),
        np.array([0.02 * var_pct, 0.10, 0.01, 0.92]),
        np.array([0.08 * var_pct, 0.20, 0.03, 0.80]),
    ]

    best_result = None
    best_val = np.inf
    for x0 in starts:
        x0_clipped = np.array(
            [np.clip(x0[i], bounds[i][0], bounds[i][1]) for i in range(4)], dtype=float
        )
        res = minimize(
            _neg_ll_tgarch,
            x0_clipped,
            args=(r_pct,),
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 600, "ftol": 1e-12},
        )
        if np.isfinite(res.fun) and res.fun < best_val:
            best_val = float(res.fun)
            best_result = res

    if best_result is None:
        raise RuntimeError("T-GARCH(1,1) optimization failed for all starting points.")

    omega_pct, alpha_m, alpha_p, beta = best_result.x
    omega = float(omega_pct / (_RETURN_SCALE**2))
    alpha_m = float(alpha_m)
    alpha_p = float(alpha_p)
    beta = float(beta)
    persistence = 0.5 * (alpha_m + alpha_p) + beta

    sigma2, std_resid = tgarch_filter((omega, alpha_m, alpha_p, beta), arr)
    log_ll = float(np.sum(_gaussian_log_likelihood_terms(arr, sigma2)))
    aic, bic = _information_criteria(log_ll, k_params=4, n_obs=len(arr))

    return TGarchFitResult(
        omega=omega,
        alpha_minus=alpha_m,
        alpha_plus=alpha_p,
        beta=beta,
        persistence=persistence,
        log_likelihood=log_ll,
        aic=aic,
        bic=bic,
        sigma2=sigma2,
        std_resid=std_resid,
        converged=bool(best_result.success),
        n_obs=len(arr),
    )


def _tgarch_raw_ll_terms(params: np.ndarray, r_pct: np.ndarray) -> np.ndarray:
    """Per-observation log-likelihood without hard penalty cliffs for differentiation."""
    omega, alpha_m, alpha_p, beta = (float(params[i]) for i in range(4))
    n = len(r_pct)
    u = np.empty(n, dtype=float)
    u[0] = max(float(np.var(r_pct)), _MIN_VARIANCE)
    if n > 1:
        prev = r_pct[:-1]
        neg_mask = (prev < 0.0).astype(float)
        u[1:] = omega + (alpha_m * neg_mask + alpha_p * (1.0 - neg_mask)) * (prev**2)
    sigma2 = lfilter([1.0], [1.0, -beta], u)
    sigma2 = np.maximum(sigma2, _MIN_VARIANCE)
    return _gaussian_log_likelihood_terms(r_pct, sigma2)


def _numerical_scores_and_hessian(
    p_pct: np.ndarray,
    r_pct: np.ndarray,
    eps: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute boundary-safe finite-difference scores and Hessian of negative log-likelihood."""
    k = len(p_pct)
    n = len(r_pct)

    def nll(p: np.ndarray) -> float:
        return float(-np.sum(_tgarch_raw_ll_terms(p, r_pct)))

    # Choose step direction per coordinate so parameters near 0 stay strictly feasible.
    steps = np.full(k, eps, dtype=float)
    at_lower = p_pct <= (2.0 * eps)

    # Per-observation score matrix G (n x k) of log-likelihood.
    scores = np.zeros((n, k), dtype=float)
    base_ll_terms = _tgarch_raw_ll_terms(p_pct, r_pct)
    for i in range(k):
        h = steps[i]
        if at_lower[i]:
            p_f = p_pct.copy()
            p_f[i] += h
            scores[:, i] = (_tgarch_raw_ll_terms(p_f, r_pct) - base_ll_terms) / h
        else:
            p_f = p_pct.copy()
            p_b = p_pct.copy()
            p_f[i] += h
            p_b[i] -= h
            scores[:, i] = (
                _tgarch_raw_ll_terms(p_f, r_pct) - _tgarch_raw_ll_terms(p_b, r_pct)
            ) / (2.0 * h)

    # Hessian H (k x k) of negative log-likelihood.
    f0 = nll(p_pct)
    hess = np.zeros((k, k), dtype=float)
    for i in range(k):
        hi = steps[i]
        if at_lower[i]:
            p1 = p_pct.copy()
            p2 = p_pct.copy()
            p1[i] += hi
            p2[i] += 2.0 * hi
            hess[i, i] = (nll(p2) - 2.0 * nll(p1) + f0) / (hi**2)
        else:
            p_f = p_pct.copy()
            p_b = p_pct.copy()
            p_f[i] += hi
            p_b[i] -= hi
            hess[i, i] = (nll(p_f) - 2.0 * f0 + nll(p_b)) / (hi**2)

        for j in range(i + 1, k):
            hj = steps[j]
            if at_lower[i] or at_lower[j]:
                p_ij = p_pct.copy()
                p_i = p_pct.copy()
                p_j = p_pct.copy()
                p_ij[i] += hi
                p_ij[j] += hj
                p_i[i] += hi
                p_j[j] += hj
                val = (nll(p_ij) - nll(p_i) - nll(p_j) + f0) / (hi * hj)
            else:
                p_pp = p_pct.copy()
                p_pm = p_pct.copy()
                p_mp = p_pct.copy()
                p_mm = p_pct.copy()
                p_pp[i] += hi
                p_pp[j] += hj
                p_pm[i] += hi
                p_pm[j] -= hj
                p_mp[i] -= hi
                p_mp[j] += hj
                p_mm[i] -= hi
                p_mm[j] -= hj
                val = (nll(p_pp) - nll(p_pm) - nll(p_mp) + nll(p_mm)) / (4.0 * hi * hj)
            hess[i, j] = val
            hess[j, i] = val

    return scores, hess


def leverage_test_wald(
    fit: TGarchFitResult,
    returns: np.ndarray,
    alpha: float = 0.05,
) -> WaldTestResult:
    """Run a Wald test for leverage asymmetry ``H0: alpha_minus = alpha_plus``.

    Computes the Bollerslev-Wooldridge QML sandwich covariance matrix
    ``V = H^{-1} (G^T G) H^{-1}`` on percentage-scaled parameters using
    boundary-safe finite differences, falling back to the inverse Hessian if
    the sandwich variance is non-positive or ill-conditioned.

    Args:
        fit: Estimated :class:`TGarchFitResult`.
        returns: Original 1D array of decimal daily log-returns.
        alpha: Significance level for ``reject_h0``.

    Returns:
        A :class:`WaldTestResult` instance.
    """
    r_pct = np.asarray(returns, dtype=float) * _RETURN_SCALE
    p_pct = np.array(
        [fit.omega * (_RETURN_SCALE**2), fit.alpha_minus, fit.alpha_plus, fit.beta],
        dtype=float,
    )

    scores, hess = _numerical_scores_and_hessian(p_pct, r_pct, eps=1e-4)
    try:
        h_inv = np.linalg.inv(hess)
    except np.linalg.LinAlgError:
        h_inv = np.linalg.pinv(hess)

    meat = scores.T @ scores
    cov_qml = h_inv @ meat @ h_inv

    var_diff_qml = float(cov_qml[1, 1] + cov_qml[2, 2] - 2.0 * cov_qml[1, 2])
    var_diff_hess = float(h_inv[1, 1] + h_inv[2, 2] - 2.0 * h_inv[1, 2])

    if np.isfinite(var_diff_qml) and var_diff_qml > 0.0:
        var_diff = var_diff_qml
        cov_method = "qml_sandwich"
    elif np.isfinite(var_diff_hess) and var_diff_hess > 0.0:
        var_diff = var_diff_hess
        cov_method = "inverse_hessian"
    else:
        logger.warning("Estimated variance of (alpha_minus - alpha_plus) is non-positive.")
        var_diff = 1e-12
        cov_method = "fallback_floor"

    diff = float(fit.alpha_minus - fit.alpha_plus)
    se_diff = float(np.sqrt(var_diff))
    wald_stat = float((diff**2) / var_diff)
    p_value = float(1.0 - stats.chi2.cdf(wald_stat, df=1))
    z_stat = float(diff / se_diff)
    p_value_z = float(2.0 * (1.0 - stats.norm.cdf(abs(z_stat))))

    return WaldTestResult(
        alpha_minus=fit.alpha_minus,
        alpha_plus=fit.alpha_plus,
        diff=diff,
        se_diff=se_diff,
        wald_stat=wald_stat,
        p_value=p_value,
        z_stat=z_stat,
        p_value_z=p_value_z,
        covariance_method=cov_method,
        reject_h0=bool(p_value < alpha),
    )


# ---------------------------------------------------------------------------
# E-GARCH(1,1)
# ---------------------------------------------------------------------------


def egarch_filter(
    params: tuple[float, float, float, float] | np.ndarray,
    returns: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute E-GARCH(1,1) conditional variances and standardized residuals.

    Model (Nelson, 1991):
        ``log(sigma^2_t) = omega + alpha * (|z_{t-1}| - E|z|)
                                 + gamma * z_{t-1}
                                 + beta * log(sigma^2_{t-1})``
    where ``z_t = r_t / sigma_t`` and ``E|z| = sqrt(2 / pi)``.

    Args:
        params: Sequence ``(omega, alpha, gamma, beta)``.
        returns: 1D array of return observations.

    Returns:
        Tuple ``(sigma2, std_resid)``.
    """
    omega, alpha, gamma, beta = (float(params[i]) for i in range(4))
    arr = np.asarray(returns, dtype=float)
    n = len(arr)
    if n == 0:
        return np.array([], dtype=float), np.array([], dtype=float)

    log_sigma2 = np.empty(n, dtype=float)
    log_sigma2[0] = float(np.log(max(float(np.var(arr)), _MIN_VARIANCE)))

    for t in range(1, n):
        z_prev = arr[t - 1] * np.exp(-0.5 * log_sigma2[t - 1])
        next_val = (
            omega
            + alpha * (abs(z_prev) - _E_ABS_NORMAL)
            + gamma * z_prev
            + beta * log_sigma2[t - 1]
        )
        log_sigma2[t] = float(np.clip(next_val, -_LOG_SIGMA2_CLIP, _LOG_SIGMA2_CLIP))

    sigma2 = np.maximum(np.exp(log_sigma2), _MIN_VARIANCE)
    std_resid = arr / np.sqrt(sigma2)
    return sigma2, std_resid


def _neg_ll_egarch(params: np.ndarray, returns: np.ndarray) -> float:
    beta = float(params[3])
    if abs(beta) >= 0.9999:
        return 1e12
    sigma2, _ = egarch_filter(params, returns)
    if not np.all(np.isfinite(sigma2)):
        return 1e12
    return float(-np.sum(_gaussian_log_likelihood_terms(returns, sigma2)))


def fit_egarch(returns: np.ndarray) -> EGarchFitResult:
    """Estimate an E-GARCH(1,1) model using multi-start L-BFGS-B.

    Args:
        returns: 1D array of daily decimal log-returns.

    Returns:
        An :class:`EGarchFitResult` instance.

    Raises:
        ValueError: If fewer than 10 valid return observations are provided.
    """
    arr = np.asarray(returns, dtype=float)
    if arr.ndim != 1 or len(arr) < 10:
        raise ValueError("At least 10 1D return observations are required to fit E-GARCH(1,1).")

    uncond_log_var = float(np.log(max(float(np.var(arr)), _MIN_VARIANCE)))
    bounds = [(-5.0, 5.0), (0.0, 2.0), (-2.0, 2.0), (-0.999, 0.999)]
    starts = [
        np.array([0.05 * uncond_log_var, 0.12, -0.08, 0.95]),
        np.array([0.02 * uncond_log_var, 0.10, -0.10, 0.98]),
        np.array([0.10 * uncond_log_var, 0.15, -0.05, 0.90]),
        np.array([0.08 * uncond_log_var, 0.20, -0.12, 0.92]),
    ]

    best_result = None
    best_val = np.inf
    for x0 in starts:
        x0_clipped = np.array(
            [np.clip(x0[i], bounds[i][0], bounds[i][1]) for i in range(4)], dtype=float
        )
        res = minimize(
            _neg_ll_egarch,
            x0_clipped,
            args=(arr,),
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 2000, "ftol": 1e-12},
        )
        if np.isfinite(res.fun) and res.fun < best_val:
            best_val = float(res.fun)
            best_result = res

    if best_result is None:
        raise RuntimeError("E-GARCH(1,1) optimization failed for all starting points.")

    omega, alpha, gamma, beta = (float(v) for v in best_result.x)
    sigma2, std_resid = egarch_filter((omega, alpha, gamma, beta), arr)
    log_ll = float(np.sum(_gaussian_log_likelihood_terms(arr, sigma2)))
    aic, bic = _information_criteria(log_ll, k_params=4, n_obs=len(arr))

    return EGarchFitResult(
        omega=omega,
        alpha=alpha,
        gamma=gamma,
        beta=beta,
        log_likelihood=log_ll,
        aic=aic,
        bic=bic,
        sigma2=sigma2,
        std_resid=std_resid,
        converged=bool(best_result.success),
        n_obs=len(arr),
    )
