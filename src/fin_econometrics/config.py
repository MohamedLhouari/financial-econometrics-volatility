"""Configuration loading and logging setup for the econometrics pipeline."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_TICKERS: dict[str, str] = {
    "CAC40": "^FCHI",
    "SP500": "^GSPC",
}


def _default_project_root() -> Path:
    """Resolve the repository root relative to this module."""
    return Path(__file__).resolve().parents[2]


def _load_dotenv(env_path: Path) -> None:
    """Parse simple KEY=VALUE entries from a `.env` file into `os.environ`.

    Existing environment variables take precedence and are not overwritten.

    Args:
        env_path: Path to the `.env` file.
    """
    if not env_path.is_file():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _parse_bool(value: str | None, default: bool = False) -> bool:
    """Parse common boolean strings from environment variables."""
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class ProjectConfig:
    """Centralized configuration for paths, dates, tickers, and runtime flags.

    Attributes:
        project_root: Absolute path to the repository root.
        data_dir: Directory containing cached market CSV files.
        output_dir: Root directory for generated outputs.
        figures_dir: Directory where generated PNG figures are saved.
        results_dir: Directory where generated CSV tables are saved.
        start_date: Inclusive start date (YYYY-MM-DD) for market data.
        end_date: Inclusive end date (YYYY-MM-DD) for market data.
        pre_covid_end: End date (YYYY-MM-DD) for the pre-COVID subperiod.
        post_covid_start: Start date (YYYY-MM-DD) for the post-COVID subperiod.
        trading_days_per_year: Annualization factor for daily volatility.
        tickers: Mapping from index label (e.g. ``"CAC40"``) to Yahoo ticker.
        offline_mode: If ``True``, forbid network downloads and require cached CSVs.
        log_level: Standard Python logging level name.
    """

    project_root: Path = field(default_factory=_default_project_root)
    data_dir: Path = field(init=False)
    output_dir: Path = field(init=False)
    figures_dir: Path = field(init=False)
    results_dir: Path = field(init=False)
    start_date: str = "2015-01-01"
    end_date: str = "2024-12-31"
    pre_covid_end: str = "2019-12-31"
    post_covid_start: str = "2020-01-01"
    trading_days_per_year: int = 252
    tickers: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_TICKERS))
    offline_mode: bool = False
    log_level: str = "INFO"

    def __post_init__(self) -> None:
        root = Path(self.project_root).resolve()
        object.__setattr__(self, "project_root", root)
        object.__setattr__(self, "data_dir", root / "data")
        object.__setattr__(self, "output_dir", root / "outputs")
        object.__setattr__(self, "figures_dir", root / "outputs" / "figures")
        object.__setattr__(self, "results_dir", root / "outputs" / "results")

    def ensure_directories(self) -> None:
        """Create output and data directories if they do not already exist."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)


def load_config(project_root: Path | None = None) -> ProjectConfig:
    """Load project configuration with optional `.env` and environment overrides.

    Supported environment variables:
        ``DATA_DIR``, ``OUTPUT_DIR``, ``START_DATE``, ``END_DATE``,
        ``OFFLINE_MODE``, ``LOG_LEVEL``.

    Args:
        project_root: Optional explicit repository root. Defaults to auto-detection.

    Returns:
        A fully resolved :class:`ProjectConfig` instance.
    """
    root = (project_root or _default_project_root()).resolve()
    _load_dotenv(root / ".env")

    data_dir_env = os.getenv("DATA_DIR")
    output_dir_env = os.getenv("OUTPUT_DIR")
    start_date = os.getenv("START_DATE", "2015-01-01")
    end_date = os.getenv("END_DATE", "2024-12-31")
    offline_mode = _parse_bool(os.getenv("OFFLINE_MODE"), default=False)
    log_level = os.getenv("LOG_LEVEL", "INFO").upper()

    cfg = ProjectConfig(
        project_root=root,
        start_date=start_date,
        end_date=end_date,
        offline_mode=offline_mode,
        log_level=log_level,
    )

    if data_dir_env:
        data_path = Path(data_dir_env)
        if not data_path.is_absolute():
            data_path = (root / data_path).resolve()
        object.__setattr__(cfg, "data_dir", data_path)

    if output_dir_env:
        output_path = Path(output_dir_env)
        if not output_path.is_absolute():
            output_path = (root / output_path).resolve()
        object.__setattr__(cfg, "output_dir", output_path)
        object.__setattr__(cfg, "figures_dir", output_path / "figures")
        object.__setattr__(cfg, "results_dir", output_path / "results")

    return cfg


def configure_logging(level: str = "INFO") -> None:
    """Configure root logging with a clean, consistent format.

    Args:
        level: Logging level name (e.g. ``"DEBUG"``, ``"INFO"``, ``"WARNING"``).
    """
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )
