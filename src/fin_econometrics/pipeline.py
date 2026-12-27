"""End-to-end orchestration for Topics 1, 2, and 3."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from fin_econometrics.config import ProjectConfig
from fin_econometrics.data import MarketSeries, load_or_fetch_series, slice_period
from fin_econometrics.garch import (
    fit_egarch,
    fit_garch11,
    fit_tgarch,
    leverage_test_wald,
)
from fin_econometrics.plotting import (
    plot_acf_squared_returns,
    plot_garch_convergence,
    plot_garch_vs_realized_vol,
    plot_leverage_effect,
    plot_model_comparison_summary,
    plot_prices_and_returns,
    plot_residual_diagnostics,
    plot_rolling_volatility,
    plot_sv_simulation,
    plot_topic1_summary,
    plot_var_backtest,
    plot_volatility_boxplot,
    plot_volatility_comparison,
)
from fin_econometrics.stochastic_vol import (
    SVParams,
    backtest_var,
    compute_garch_var,
    simulate_sv,
    study_garch_convergence,
)
from fin_econometrics.volatility_tests import (
    VolatilityTestResult,
    paired_volatility_equality_test,
    volatility_equality_test,
)

logger = logging.getLogger(__name__)


def _load_market_data(
    config: ProjectConfig,
    force_download: bool = False,
) -> dict[str, MarketSeries]:
    """Load or download all configured market index series."""
    series_map: dict[str, MarketSeries] = {}
    for name, ticker in config.tickers.items():
        series_map[name] = load_or_fetch_series(
            name=name,
            ticker=ticker,
            data_dir=config.data_dir,
            start=config.start_date,
            end=config.end_date,
            force_download=force_download,
            offline=config.offline_mode,
        )
    return series_map


def run_topic1(
    config: ProjectConfig,
    force_download: bool = False,
) -> dict[str, VolatilityTestResult]:
    """Run Topic 1: HAC-robust COVID-19 and cross-market volatility tests.

    Uses independent two-sample HAC Z-tests for non-overlapping pre- vs.
    post-COVID periods, and paired HAC Z-tests on common trading dates for
    contemporaneous CAC 40 vs. S&P 500 comparisons.
    """
    logger.info("=== Running Topic 1: HAC Volatility Equality Tests ===")
    config.ensure_directories()
    data = _load_market_data(config, force_download=force_download)

    cac = data["CAC40"]
    sp5 = data["SP500"]

    cac_pre = slice_period(cac.returns, config.start_date, config.pre_covid_end)
    cac_post = slice_period(cac.returns, config.post_covid_start, config.end_date)
    sp5_pre = slice_period(sp5.returns, config.start_date, config.pre_covid_end)
    sp5_post = slice_period(sp5.returns, config.post_covid_start, config.end_date)

    results = {
        "cac_pre_vs_post": volatility_equality_test(
            cac_pre.to_numpy(),
            cac_post.to_numpy(),
            label1="CAC40 2015-2019",
            label2="CAC40 2020-2024",
            test_name="cac_pre_vs_post",
            trading_days=config.trading_days_per_year,
        ),
        "sp5_pre_vs_post": volatility_equality_test(
            sp5_pre.to_numpy(),
            sp5_post.to_numpy(),
            label1="SP500 2015-2019",
            label2="SP500 2020-2024",
            test_name="sp5_pre_vs_post",
            trading_days=config.trading_days_per_year,
        ),
        "cross_pre_paired": paired_volatility_equality_test(
            cac_pre,
            sp5_pre,
            label1="CAC40 2015-2019",
            label2="SP500 2015-2019",
            test_name="cross_pre_paired",
            trading_days=config.trading_days_per_year,
        ),
        "cross_post_paired": paired_volatility_equality_test(
            cac_post,
            sp5_post,
            label1="CAC40 2020-2024",
            label2="SP500 2020-2024",
            test_name="cross_post_paired",
            trading_days=config.trading_days_per_year,
        ),
    }

    for res in results.values():
        decision = "REJECT H0" if res.reject_h0 else "FAIL TO REJECT H0"
        pair_tag = "paired" if res.paired else "independent"
        logger.info(
            "%s (%s): vol1=%.2f%%, vol2=%.2f%%, Z=%.4f, p=%.4f -> %s",
            res.test_name,
            pair_tag,
            res.vol1_pct,
            res.vol2_pct,
            res.t_stat,
            res.p_value,
            decision,
        )

    plot_prices_and_returns(
        cac.prices, sp5.prices, cac.returns, sp5.returns, config.figures_dir / "t1_prices_returns.png"
    )
    plot_rolling_volatility(
        cac.returns,
        sp5.returns,
        config.figures_dir / "t1_rolling_volatility.png",
        trading_days=config.trading_days_per_year,
    )
    plot_volatility_boxplot(
        cac_pre, cac_post, sp5_pre, sp5_post, config.figures_dir / "t1_volatility_boxplot.png"
    )
    plot_acf_squared_returns(
        cac.returns, sp5.returns, config.figures_dir / "t1_acf_squared_returns.png"
    )
    plot_topic1_summary(results, config.figures_dir / "t1_test_summary.png")

    rows = [
        {
            "test": res.test_name,
            "series_1": res.series1_label,
            "series_2": res.series2_label,
            "paired": res.paired,
            "vol_1_pct_ann": round(res.vol1_pct, 4),
            "vol_2_pct_ann": round(res.vol2_pct, 4),
            "z_stat": round(res.t_stat, 4),
            "p_value": round(res.p_value, 6),
            "reject_h0_5pct": res.reject_h0,
            "n_1": res.n1,
            "n_2": res.n2,
        }
        for res in results.values()
    ]
    csv_path = config.results_dir / "topic1_volatility_tests.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    logger.info("Saved Topic 1 results: %s", csv_path)
    return results


def run_topic2(
    config: ProjectConfig,
    force_download: bool = False,
) -> pd.DataFrame:
    """Run Topic 2: T-GARCH(1,1) vs. E-GARCH(1,1) and leverage-effect Wald test."""
    logger.info("=== Running Topic 2: Asymmetric GARCH & Leverage Effect ===")
    config.ensure_directories()
    data = _load_market_data(config, force_download=force_download)

    summary_for_plot: dict[str, dict[str, float]] = {}
    rows: list[dict[str, float | str | bool]] = []

    for name, market in data.items():
        r = market.returns.to_numpy()
        logger.info("Estimating asymmetric GARCH models on %s (%d obs.)...", name, len(r))

        tg = fit_tgarch(r)
        wald = leverage_test_wald(tg, r)
        eg = fit_egarch(r)

        logger.info(
            "%s T-GARCH(1,1): omega=%.3e, alpha-=%.4f, alpha+=%.4f, beta=%.4f, "
            "persistence=%.4f, LL=%.2f, converged=%s",
            name,
            tg.omega,
            tg.alpha_minus,
            tg.alpha_plus,
            tg.beta,
            tg.persistence,
            tg.log_likelihood,
            tg.converged,
        )
        logger.info(
            "%s Wald leverage test (%s): diff=%.4f, SE=%.4f, W=%.4f, p=%.4g -> %s",
            name,
            wald.covariance_method,
            wald.diff,
            wald.se_diff,
            wald.wald_stat,
            wald.p_value,
            "REJECT H0" if wald.reject_h0 else "FAIL TO REJECT H0",
        )
        logger.info(
            "%s E-GARCH(1,1): omega=%.4f, alpha=%.4f, gamma=%.4f, beta=%.4f, "
            "LL=%.2f, converged=%s",
            name,
            eg.omega,
            eg.alpha,
            eg.gamma,
            eg.beta,
            eg.log_likelihood,
            eg.converged,
        )

        prefix = name.lower()
        plot_volatility_comparison(
            market.returns,
            tg.sigma2,
            eg.sigma2,
            label=name,
            save_path=config.figures_dir / f"t2_{prefix}_tgarch_vs_egarch.png",
            trading_days=config.trading_days_per_year,
        )
        plot_leverage_effect(
            tg,
            label=name,
            save_path=config.figures_dir / f"t2_{prefix}_leverage_effect.png",
        )
        plot_residual_diagnostics(
            tg.std_resid,
            dates=market.returns.index,
            label=f"{name} T-GARCH(1,1)",
            save_path=config.figures_dir / f"t2_{prefix}_diagnostics.png",
        )

        summary_for_plot[name] = {
            "ll_tgarch": tg.log_likelihood,
            "ll_egarch": eg.log_likelihood,
            "alpha_minus": tg.alpha_minus,
            "alpha_plus": tg.alpha_plus,
        }
        rows.append(
            {
                "index": name,
                "tg_omega": round(tg.omega, 8),
                "tg_alpha_minus": round(tg.alpha_minus, 6),
                "tg_alpha_plus": round(tg.alpha_plus, 6),
                "tg_beta": round(tg.beta, 6),
                "tg_persistence": round(tg.persistence, 6),
                "tg_converged": tg.converged,
                "eg_omega": round(eg.omega, 6),
                "eg_alpha": round(eg.alpha, 6),
                "eg_gamma": round(eg.gamma, 6),
                "eg_beta": round(eg.beta, 6),
                "eg_converged": eg.converged,
                "ll_tgarch": round(tg.log_likelihood, 4),
                "ll_egarch": round(eg.log_likelihood, 4),
                "aic_tgarch": round(tg.aic, 4),
                "bic_tgarch": round(tg.bic, 4),
                "aic_egarch": round(eg.aic, 4),
                "bic_egarch": round(eg.bic, 4),
                "wald_stat": round(wald.wald_stat, 4),
                "wald_pvalue": round(wald.p_value, 6),
                "wald_se_diff": round(wald.se_diff, 6),
                "wald_cov_method": wald.covariance_method,
                "reject_h0_leverage_5pct": wald.reject_h0,
            }
        )

    plot_model_comparison_summary(summary_for_plot, config.figures_dir / "t2_model_comparison.png")

    df = pd.DataFrame(rows)
    csv_path = config.results_dir / "topic2_asymmetric_garch.csv"
    df.to_csv(csv_path, index=False)
    logger.info("Saved Topic 2 results: %s", csv_path)
    return df


def run_topic3(
    config: ProjectConfig,
    force_download: bool = False,
    n_hf: int = 50_000,
    n_sims: int = 20,
    frequencies: list[int] | None = None,
    confidence: float = 0.99,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run Topic 3: SV simulation, GARCH aggregation study, and 99% VaR backtest."""
    logger.info("=== Running Topic 3: Stochastic Volatility, GARCH Aggregation & VaR ===")
    config.ensure_directories()

    freq_list = frequencies or [1, 5, 10, 20, 50, 100]
    sv_params = SVParams(mu=-2.0, phi=0.98, sigma_v=0.1, sigma_0=0.02)

    logger.info(
        "Simulating SV path (n=%d, mu=%.2f, phi=%.2f, sigma_v=%.2f)...",
        n_hf,
        sv_params.mu,
        sv_params.phi,
        sv_params.sigma_v,
    )
    sv_returns, sv_sigma = simulate_sv(n_hf, params=sv_params, seed=42)
    plot_sv_simulation(
        sv_returns,
        sv_sigma,
        config.figures_dir / "t3_sv_simulation.png",
        trading_days=config.trading_days_per_year,
    )

    logger.info(
        "Running aggregation convergence study (%d frequencies x %d replications)...",
        len(freq_list),
        n_sims,
    )
    conv_results = study_garch_convergence(
        n_obs=n_hf,
        frequencies=freq_list,
        n_simulations=n_sims,
        sv_params=sv_params,
        base_seed=42,
    )
    plot_garch_convergence(
        conv_results, freq_list, config.figures_dir / "t3_garch_convergence.png"
    )

    conv_rows = []
    for freq in freq_list:
        alphas = conv_results[freq]["alpha"]
        betas = conv_results[freq]["beta"]
        conv_rows.append(
            {
                "frequency": f"1/{freq}",
                "agg_factor": freq,
                "n_valid_runs": len(alphas),
                "alpha_mean": round(float(np.mean(alphas)), 6) if alphas else np.nan,
                "alpha_std": round(float(np.std(alphas)), 6) if alphas else np.nan,
                "beta_mean": round(float(np.mean(betas)), 6) if betas else np.nan,
                "beta_std": round(float(np.std(betas)), 6) if betas else np.nan,
            }
        )
    conv_df = pd.DataFrame(conv_rows)
    conv_csv_path = config.results_dir / "topic3_convergence_summary.csv"
    conv_df.to_csv(conv_csv_path, index=False)
    logger.info("Saved Topic 3 convergence summary: %s", conv_csv_path)

    data = _load_market_data(config, force_download=force_download)
    var_rows = []
    for name, market in data.items():
        r = market.returns.to_numpy()
        fit = fit_garch11(r)
        var_loss, sigma2 = compute_garch_var(r, fit.params, confidence=confidence)
        bt = backtest_var(r, var_loss, confidence=confidence)

        logger.info(
            "%s GARCH(1,1): omega=%.3e, alpha=%.4f, beta=%.4f, persistence=%.4f, "
            "LL=%.2f, converged=%s",
            name,
            fit.omega,
            fit.alpha,
            fit.beta,
            fit.persistence,
            fit.log_likelihood,
            fit.converged,
        )
        logger.info(
            "%s VaR %.0f%%: mean=%.2f%%, violations=%d/%d (%.2f%% vs %.2f%%), "
            "Kupiec LR=%.4f (p=%.4g) -> %s",
            name,
            confidence * 100,
            bt.mean_var_pct,
            bt.n_violations,
            bt.n_obs,
            bt.observed_rate * 100,
            bt.expected_rate * 100,
            bt.kupiec_lr,
            bt.kupiec_pvalue,
            "REJECT H0" if bt.reject_h0 else "FAIL TO REJECT H0",
        )

        prefix = name.lower()
        plot_garch_vs_realized_vol(
            market.returns,
            sigma2,
            label=name,
            save_path=config.figures_dir / f"t3_{prefix}_garch_vs_realized.png",
            trading_days=config.trading_days_per_year,
        )
        plot_var_backtest(
            market.returns,
            var_loss,
            bt,
            label=name,
            save_path=config.figures_dir / f"t3_{prefix}_var_backtest.png",
        )

        var_rows.append(
            {
                "index": name,
                "omega": round(fit.omega, 8),
                "alpha": round(fit.alpha, 6),
                "beta": round(fit.beta, 6),
                "persistence": round(fit.persistence, 6),
                "converged": fit.converged,
                "log_likelihood": round(fit.log_likelihood, 4),
                "aic": round(fit.aic, 4),
                "bic": round(fit.bic, 4),
                "var_confidence": confidence,
                "mean_var_pct": round(bt.mean_var_pct, 4),
                "n_obs": bt.n_obs,
                "n_violations": bt.n_violations,
                "violation_rate_pct": round(bt.observed_rate * 100.0, 4),
                "expected_rate_pct": round(bt.expected_rate * 100.0, 4),
                "kupiec_lr": round(bt.kupiec_lr, 4),
                "kupiec_pvalue": round(bt.kupiec_pvalue, 6),
                "reject_h0_5pct": bt.reject_h0,
            }
        )

    var_df = pd.DataFrame(var_rows)
    var_csv_path = config.results_dir / "topic3_garch_var.csv"
    var_df.to_csv(var_csv_path, index=False)
    logger.info("Saved Topic 3 VaR results: %s", var_csv_path)
    return var_df, conv_df
