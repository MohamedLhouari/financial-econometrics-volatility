"""Market data loading, caching, and log-return utilities."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MarketSeries:
    """Container holding adjusted closing prices and daily log-returns.

    Attributes:
        name: Human-readable series name (e.g. ``"CAC40"``).
        ticker: Source ticker symbol (e.g. ``"^FCHI"``).
        prices: Adjusted closing prices indexed by trading date.
        returns: Daily log-returns indexed by trading date.
    """

    name: str
    ticker: str
    prices: pd.Series
    returns: pd.Series


def compute_log_returns(prices: pd.Series) -> pd.Series:
    """Compute continuously compounded daily log-returns from closing prices.

    Args:
        prices: Series of strictly positive closing prices ordered by date.

    Returns:
        Series of daily log-returns ``log(P_t / P_{t-1})`` with NaNs dropped.

    Raises:
        ValueError: If fewer than two valid prices are available or any price
            is non-positive.
    """
    clean_prices = prices.dropna().sort_index()
    if len(clean_prices) < 2:
        raise ValueError("At least two price observations are required to compute returns.")
    if (clean_prices <= 0).any():
        raise ValueError("Prices must be strictly positive to compute log-returns.")

    log_ret = np.log(clean_prices / clean_prices.shift(1)).dropna()
    log_ret.name = "log_return"
    return log_ret


def download_close_prices(ticker: str, start: str, end: str) -> pd.Series:
    """Download adjusted closing prices from Yahoo Finance.

    Handles both single-level and MultiIndex column frames returned by
    ``yfinance`` 1.x+.

    Args:
        ticker: Yahoo Finance ticker symbol (e.g. ``"^FCHI"``).
        start: Start date in ``YYYY-MM-DD`` format.
        end: End date in ``YYYY-MM-DD`` format.

    Returns:
        Series of adjusted closing prices with a DatetimeIndex.

    Raises:
        RuntimeError: If the download returns no data or lacks a ``Close`` column.
    """
    import yfinance as yf

    logger.info("Downloading %s (%s -> %s) from Yahoo Finance...", ticker, start, end)
    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if df is None or df.empty:
        raise RuntimeError(f"No data returned from Yahoo Finance for ticker '{ticker}'.")

    if isinstance(df.columns, pd.MultiIndex):
        if "Close" not in df.columns.get_level_values(0):
            raise RuntimeError(f"Missing 'Close' column in downloaded data for '{ticker}'.")
        close = df["Close"].iloc[:, 0]
    else:
        if "Close" not in df.columns:
            raise RuntimeError(f"Missing 'Close' column in downloaded data for '{ticker}'.")
        close = df["Close"]

    prices = close.squeeze().dropna().astype(float)
    prices.index = pd.to_datetime(prices.index)
    prices = prices.sort_index()
    prices.name = "close"

    if prices.empty:
        raise RuntimeError(f"Downloaded price series for '{ticker}' is empty after cleaning.")
    return prices


def _read_cached_series(csv_path: Path, name: str, ticker: str) -> MarketSeries:
    """Read a cached CSV supporting both standardized and legacy column names."""
    df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()

    price_candidates = ["close", f"{name}_close"]
    return_candidates = ["log_return", f"{name}_return"]

    price_col = next((c for c in price_candidates if c in df.columns), None)
    if price_col is None:
        raise ValueError(
            f"Cached file {csv_path} is missing a closing price column "
            f"(expected one of {price_candidates})."
        )

    prices = df[price_col].dropna().astype(float)
    prices.name = "close"

    return_col = next((c for c in return_candidates if c in df.columns), None)
    if return_col is not None:
        returns = df[return_col].dropna().astype(float)
        returns.name = "log_return"
    else:
        returns = compute_log_returns(prices)

    return MarketSeries(name=name, ticker=ticker, prices=prices, returns=returns)


def load_or_fetch_series(
    name: str,
    ticker: str,
    data_dir: Path,
    start: str,
    end: str,
    force_download: bool = False,
    offline: bool = False,
) -> MarketSeries:
    """Load a market series from local cache or download it from Yahoo Finance.

    Args:
        name: Series identifier used for the cache filename (``{name.lower()}.csv``).
        ticker: Yahoo Finance ticker symbol.
        data_dir: Directory containing cached CSV files.
        start: Inclusive start date (YYYY-MM-DD).
        end: Inclusive end date (YYYY-MM-DD).
        force_download: If ``True``, ignore any cached CSV and re-download.
        offline: If ``True``, never access the network and raise if cache is missing.

    Returns:
        A :class:`MarketSeries` containing prices and daily log-returns.

    Raises:
        FileNotFoundError: If ``offline=True`` and the cached CSV does not exist.
        ValueError: If both ``force_download=True`` and ``offline=True``.
    """
    if force_download and offline:
        raise ValueError("Cannot combine force_download=True with offline=True.")

    csv_path = data_dir / f"{name.lower()}.csv"

    if csv_path.is_file() and not force_download:
        logger.info("Loading %s from local cache: %s", name, csv_path)
        return _read_cached_series(csv_path, name=name, ticker=ticker)

    if offline:
        raise FileNotFoundError(
            f"Offline mode is enabled, but cached file was not found: {csv_path}"
        )

    prices = download_close_prices(ticker, start=start, end=end)
    returns = compute_log_returns(prices)

    data_dir.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame({"close": prices, "log_return": returns})
    out_df.index.name = "Date"
    out_df.to_csv(csv_path)
    logger.info("Saved %s (%d price rows) to %s", name, len(prices), csv_path)

    return MarketSeries(name=name, ticker=ticker, prices=prices, returns=returns)


def slice_period(series: pd.Series, start: str, end: str) -> pd.Series:
    """Slice a date-indexed time series to an inclusive date window.

    Args:
        series: Time series indexed by ``DatetimeIndex``.
        start: Inclusive start date (YYYY-MM-DD).
        end: Inclusive end date (YYYY-MM-DD).

    Returns:
        Sliced copy of the series.
    """
    return series.loc[start:end].copy()
