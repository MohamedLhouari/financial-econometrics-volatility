"""Financial Econometrics & Volatility Modeling package."""

from fin_econometrics.config import ProjectConfig, configure_logging, load_config
from fin_econometrics.data import (
    MarketSeries,
    compute_log_returns,
    download_close_prices,
    load_or_fetch_series,
    slice_period,
)
from fin_econometrics.garch import (
    EGarchFitResult,
    GarchFitResult,
    TGarchFitResult,
    WaldTestResult,
    egarch_filter,
    fit_egarch,
    fit_garch11,
    fit_tgarch,
    garch11_filter,
    leverage_test_wald,
    tgarch_filter,
)
from fin_econometrics.stochastic_vol import (
    SVParams,
    VaRBacktestResult,
    backtest_var,
    compute_garch_var,
    simulate_sv,
    study_garch_convergence,
    subsample_returns,
)
from fin_econometrics.volatility_tests import (
    VolatilityTestResult,
    hac_variance,
    paired_volatility_equality_test,
    volatility_equality_test,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "EGarchFitResult",
    "GarchFitResult",
    "MarketSeries",
    "ProjectConfig",
    "SVParams",
    "TGarchFitResult",
    "VaRBacktestResult",
    "VolatilityTestResult",
    "WaldTestResult",
    "backtest_var",
    "compute_garch_var",
    "compute_log_returns",
    "configure_logging",
    "download_close_prices",
    "egarch_filter",
    "fit_egarch",
    "fit_garch11",
    "fit_tgarch",
    "garch11_filter",
    "hac_variance",
    "leverage_test_wald",
    "load_config",
    "load_or_fetch_series",
    "paired_volatility_equality_test",
    "simulate_sv",
    "slice_period",
    "study_garch_convergence",
    "subsample_returns",
    "tgarch_filter",
    "volatility_equality_test",
]
