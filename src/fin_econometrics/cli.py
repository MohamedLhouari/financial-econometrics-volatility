"""Command-line interface for running the financial econometrics pipeline."""

from __future__ import annotations

import argparse
import dataclasses
import logging
import sys
from collections.abc import Sequence

import matplotlib

from fin_econometrics.config import configure_logging, load_config

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="fin-econ",
        description=(
            "Run financial econometrics analyses (HAC volatility tests, "
            "T-GARCH/E-GARCH leverage modeling, and SV/GARCH VaR backtesting)."
        ),
    )
    parser.add_argument(
        "--topic",
        choices=["all", "1", "2", "3"],
        default="all",
        help="Select which topic to execute (default: all).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Require local cached CSVs in data/ and disable Yahoo Finance downloads.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Force re-downloading market data from Yahoo Finance.",
    )
    parser.add_argument(
        "--n-hf",
        type=int,
        default=50_000,
        help="Number of observations per simulated SV path for Topic 3 (default: 50000).",
    )
    parser.add_argument(
        "--n-sims",
        type=int,
        default=20,
        help="Number of Monte Carlo replications for Topic 3 convergence (default: 20).",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default=None,
        help="Override the logging verbosity level.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute the requested econometrics pipeline stages."""
    parser = build_parser()
    args = parser.parse_args(argv)

    matplotlib.use("Agg")
    from fin_econometrics.pipeline import run_topic1, run_topic2, run_topic3

    config = load_config()
    if args.offline:
        config = dataclasses.replace(config, offline_mode=True)
    log_level = args.log_level or config.log_level
    configure_logging(log_level)

    if args.offline and args.force_download:
        logger.error("Cannot combine --offline and --force-download.")
        return 2

    try:
        if args.topic in {"all", "1"}:
            run_topic1(config, force_download=args.force_download)
        if args.topic in {"all", "2"}:
            run_topic2(config, force_download=args.force_download)
        if args.topic in {"all", "3"}:
            run_topic3(
                config,
                force_download=args.force_download,
                n_hf=args.n_hf,
                n_sims=args.n_sims,
            )
    except Exception:
        logger.exception("Pipeline execution failed.")
        return 1

    logger.info("Pipeline completed successfully. Outputs written to %s", config.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
