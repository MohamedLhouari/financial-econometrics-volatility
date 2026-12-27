"""HAC-robust hypothesis tests for financial volatility comparisons."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class VolatilityTestResult:
    """Results from a HAC-robust volatility equality test.

    Attributes:
        test_name: Descriptive identifier for the test.
        series1_label: Label for the first return series.
        series2_label: Label for the second return series.
        vol1_pct: Annualized volatility of series 1 (percent).
        vol2_pct: Annualized volatility of series 2 (percent).
        mean_sq1: Mean squared daily return of series 1.
        mean_sq2: Mean squared daily return of series 2.
        hac_var1: HAC long-run variance of squared returns for series 1.
        hac_var2: HAC long-run variance of squared returns for series 2 (or
            of paired differences when ``paired=True``).
        t_stat: Asymptotic Z-statistic for ``H0: sigma^2_1 = sigma^2_2``.
        p_value: Two-sided asymptotic p-value.
        n1: Sample size of series 1.
        n2: Sample size of series 2.
        paired: ``True`` if contemporaneous cross-market pairing was used.
        reject_h0: ``True`` if ``p_value < alpha``.
    """

    test_name: str
    series1_label: str
    series2_label: str
    vol1_pct: float
    vol2_pct: float
    mean_sq1: float
    mean_sq2: float
    hac_var1: float
    hac_var2: float
    t_stat: float
    p_value: float
    n1: int
    n2: int
    paired: bool
    reject_h0: bool


def hac_variance(x: np.ndarray, max_lag: int | None = None) -> float:
    """Estimate the Newey-West HAC long-run variance of a 1D time series.

    Uses the Bartlett kernel with weights ``w_l = 1 - l / (L + 1)``:
    ``V_HAC = gamma(0) + 2 * sum_{l=1}^{L} w_l * gamma(l)``.

    Args:
        x: One-dimensional array of observations.
        max_lag: Maximum truncation lag ``L``. When ``None``, applies the
            Newey-West automatic rule ``floor(4 * (n / 100) ** (2 / 9))``.

    Returns:
        Non-negative HAC long-run variance estimate.

    Raises:
        ValueError: If ``x`` is not 1D, has fewer than 2 observations, contains
            non-finite values, or ``max_lag`` is negative.
    """
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 1:
        raise ValueError("Input array must be one-dimensional.")
    n = len(arr)
    if n < 2:
        raise ValueError("At least two observations are required for HAC variance.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Input array must contain only finite values.")

    if max_lag is None:
        max_lag = min(n - 1, int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))))
    elif max_lag < 0:
        raise ValueError("max_lag must be non-negative.")
    else:
        max_lag = min(max_lag, n - 1)

    centered = arr - np.mean(arr)
    hac = float(np.dot(centered, centered) / n)
    for lag in range(1, max_lag + 1):
        weight = 1.0 - lag / (max_lag + 1.0)
        gamma_lag = float(np.dot(centered[lag:], centered[:-lag]) / n)
        hac += 2.0 * weight * gamma_lag

    return max(hac, 0.0)


def volatility_equality_test(
    r1: np.ndarray,
    r2: np.ndarray,
    label1: str = "Series A",
    label2: str = "Series B",
    test_name: str = "",
    alpha: float = 0.05,
    trading_days: int = 252,
) -> VolatilityTestResult:
    """Two-sample HAC-robust Z-test for equality of average squared returns.

    Appropriate for independent / non-overlapping samples (e.g. pre-COVID vs.
    post-COVID regimes for the same index). Tests ``H0: E[r1^2] = E[r2^2]``.

    Args:
        r1: Daily log-returns for sample 1.
        r2: Daily log-returns for sample 2.
        label1: Display label for sample 1.
        label2: Display label for sample 2.
        test_name: Optional identifier for reporting.
        alpha: Significance level for ``reject_h0``.
        trading_days: Trading days per year used to annualize volatility.

    Returns:
        A :class:`VolatilityTestResult` object.

    Raises:
        ValueError: If standard error is zero or non-finite.
    """
    arr1 = np.asarray(r1, dtype=float)
    arr2 = np.asarray(r2, dtype=float)
    sq1 = arr1**2
    sq2 = arr2**2
    n1, n2 = len(sq1), len(sq2)

    mean_sq1 = float(np.mean(sq1))
    mean_sq2 = float(np.mean(sq2))
    hac1 = hac_variance(sq1)
    hac2 = hac_variance(sq2)

    se = float(np.sqrt(hac1 / n1 + hac2 / n2))
    if not np.isfinite(se) or se <= 0.0:
        raise ValueError("Standard error is zero or non-finite; cannot compute test statistic.")

    t_stat = (mean_sq1 - mean_sq2) / se
    p_value = float(2.0 * (1.0 - stats.norm.cdf(abs(t_stat))))

    vol1_pct = float(np.sqrt(mean_sq1 * trading_days) * 100.0)
    vol2_pct = float(np.sqrt(mean_sq2 * trading_days) * 100.0)

    return VolatilityTestResult(
        test_name=test_name or f"{label1} vs {label2}",
        series1_label=label1,
        series2_label=label2,
        vol1_pct=vol1_pct,
        vol2_pct=vol2_pct,
        mean_sq1=mean_sq1,
        mean_sq2=mean_sq2,
        hac_var1=hac1,
        hac_var2=hac2,
        t_stat=float(t_stat),
        p_value=p_value,
        n1=n1,
        n2=n2,
        paired=False,
        reject_h0=bool(p_value < alpha),
    )


def paired_volatility_equality_test(
    r1: pd.Series,
    r2: pd.Series,
    label1: str = "Series A",
    label2: str = "Series B",
    test_name: str = "",
    alpha: float = 0.05,
    trading_days: int = 252,
) -> VolatilityTestResult:
    """Paired HAC-robust Z-test for two contemporaneous return series.

    Aligns both series on common trading dates and computes the Newey-West HAC
    variance of the paired difference ``d_t = r1_t^2 - r2_t^2``, properly
    accounting for cross-market correlation.

    Args:
        r1: Date-indexed daily log-returns for market 1.
        r2: Date-indexed daily log-returns for market 2.
        label1: Display label for market 1.
        label2: Display label for market 2.
        test_name: Optional identifier for reporting.
        alpha: Significance level for ``reject_h0``.
        trading_days: Trading days per year used to annualize volatility.

    Returns:
        A :class:`VolatilityTestResult` with ``paired=True``.

    Raises:
        ValueError: If fewer than 2 overlapping dates exist or SE is zero/non-finite.
    """
    common_idx = r1.index.intersection(r2.index)
    if len(common_idx) < 2:
        raise ValueError("At least two common trading dates are required for a paired test.")

    s1 = r1.reindex(common_idx).astype(float).to_numpy()
    s2 = r2.reindex(common_idx).astype(float).to_numpy()
    sq1 = s1**2
    sq2 = s2**2
    diff = sq1 - sq2
    n = len(diff)

    mean_sq1 = float(np.mean(sq1))
    mean_sq2 = float(np.mean(sq2))
    hac_diff = hac_variance(diff)
    se = float(np.sqrt(hac_diff / n))
    if not np.isfinite(se) or se <= 0.0:
        raise ValueError("Standard error of paired differences is zero or non-finite.")

    t_stat = float(np.mean(diff) / se)
    p_value = float(2.0 * (1.0 - stats.norm.cdf(abs(t_stat))))

    vol1_pct = float(np.sqrt(mean_sq1 * trading_days) * 100.0)
    vol2_pct = float(np.sqrt(mean_sq2 * trading_days) * 100.0)

    return VolatilityTestResult(
        test_name=test_name or f"{label1} vs {label2} (paired)",
        series1_label=label1,
        series2_label=label2,
        vol1_pct=vol1_pct,
        vol2_pct=vol2_pct,
        mean_sq1=mean_sq1,
        mean_sq2=mean_sq2,
        hac_var1=hac_diff,
        hac_var2=hac_diff,
        t_stat=t_stat,
        p_value=p_value,
        n1=n,
        n2=n,
        paired=True,
        reject_h0=bool(p_value < alpha),
    )
