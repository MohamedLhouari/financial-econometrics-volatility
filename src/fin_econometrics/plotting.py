"""Publication-style Matplotlib visualizations for Topics 1, 2, and 3."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import acf

from fin_econometrics.garch import TGarchFitResult
from fin_econometrics.stochastic_vol import VaRBacktestResult
from fin_econometrics.volatility_tests import VolatilityTestResult

logger = logging.getLogger(__name__)

COLORS: dict[str, str] = {
    "cac": "#7c6af5",
    "sp5": "#f5a623",
    "pre": "#4ec9b0",
    "post": "#f47174",
    "sigma": "#f47174",
    "std": "#4ec9b0",
}

PALETTE: list[str] = [
    "#7c6af5",
    "#f5a623",
    "#4ec9b0",
    "#f47174",
    "#a8e6cf",
    "#ffd93d",
]

BG_FIG = "#0f0f23"
BG_AX = "#1a1a2e"


def apply_plot_style(dpi: int = 150) -> None:
    """Apply the unified dark theme used across all figures and notebooks."""
    plt.rcParams.update(
        {
            "figure.facecolor": BG_FIG,
            "axes.facecolor": BG_AX,
            "axes.edgecolor": "#444444",
            "axes.labelcolor": "#e0e0e0",
            "xtick.color": "#aaaaaa",
            "ytick.color": "#aaaaaa",
            "text.color": "#e0e0e0",
            "grid.color": "#2a2a4a",
            "grid.linestyle": "--",
            "grid.alpha": 0.5,
            "font.family": "sans-serif",
            "figure.dpi": dpi,
            "legend.facecolor": BG_AX,
            "legend.edgecolor": "#444444",
        }
    )


def _save_figure(fig: plt.Figure, save_path: Path | None) -> None:
    """Save figure to disk when ``save_path`` is provided, otherwise display."""
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight", facecolor=BG_FIG)
        plt.close(fig)
        logger.info("Saved figure: %s", save_path)


# ---------------------------------------------------------------------------
# Topic 1 Figures
# ---------------------------------------------------------------------------


def plot_prices_and_returns(
    cac_px: pd.Series,
    sp5_px: pd.Series,
    cac_ret: pd.Series,
    sp5_ret: pd.Series,
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot closing prices and daily log-returns for CAC 40 and S&P 500."""
    apply_plot_style()
    fig, axes = plt.subplots(2, 2, figsize=(16, 9))
    fig.suptitle(
        "CAC 40 & S&P 500 — Closing Prices and Daily Log-Returns (2015-2024)",
        fontsize=15,
        fontweight="bold",
        color="white",
        y=1.01,
    )

    axes[0, 0].plot(cac_px.index, cac_px.values, color=COLORS["cac"], lw=1.2)
    axes[0, 0].set_title("CAC 40 — Adjusted Closing Price", color="white")
    axes[0, 0].set_ylabel("Index Level")
    axes[0, 0].axvspan(
        pd.Timestamp("2020-01-01"),
        pd.Timestamp("2020-06-30"),
        color="red",
        alpha=0.15,
        label="COVID-19 shock",
    )
    axes[0, 0].legend(fontsize=8)

    axes[0, 1].plot(sp5_px.index, sp5_px.values, color=COLORS["sp5"], lw=1.2)
    axes[0, 1].set_title("S&P 500 — Adjusted Closing Price", color="white")
    axes[0, 1].set_ylabel("Index Level")
    axes[0, 1].axvspan(
        pd.Timestamp("2020-01-01"),
        pd.Timestamp("2020-06-30"),
        color="red",
        alpha=0.15,
        label="COVID-19 shock",
    )
    axes[0, 1].legend(fontsize=8)

    axes[1, 0].plot(cac_ret.index, cac_ret.values * 100.0, color=COLORS["cac"], lw=0.6, alpha=0.8)
    axes[1, 0].set_title("CAC 40 — Daily Log-Returns (%)", color="white")
    axes[1, 0].set_ylabel("Return (%)")
    axes[1, 0].axhline(0.0, color="white", lw=0.5, linestyle="--")

    axes[1, 1].plot(sp5_ret.index, sp5_ret.values * 100.0, color=COLORS["sp5"], lw=0.6, alpha=0.8)
    axes[1, 1].set_title("S&P 500 — Daily Log-Returns (%)", color="white")
    axes[1, 1].set_ylabel("Return (%)")
    axes[1, 1].axhline(0.0, color="white", lw=0.5, linestyle="--")

    for ax in axes.flatten():
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig


def plot_rolling_volatility(
    cac_ret: pd.Series,
    sp5_ret: pd.Series,
    save_path: Path | None = None,
    window: int = 21,
    trading_days: int = 252,
) -> plt.Figure:
    """Plot annualized rolling volatility for CAC 40 and S&P 500."""
    apply_plot_style()
    fig, ax = plt.subplots(figsize=(16, 6))

    ann_factor = np.sqrt(trading_days) * 100.0
    roll_cac = cac_ret.rolling(window).std() * ann_factor
    roll_sp5 = sp5_ret.rolling(window).std() * ann_factor

    common_idx = roll_cac.index.intersection(roll_sp5.index)
    ax.plot(roll_cac.index, roll_cac.values, color=COLORS["cac"], lw=1.2, label="CAC 40")
    ax.plot(roll_sp5.index, roll_sp5.values, color=COLORS["sp5"], lw=1.2, label="S&P 500")
    ax.fill_between(
        common_idx,
        roll_cac.reindex(common_idx).values,
        roll_sp5.reindex(common_idx).values,
        alpha=0.07,
        color="white",
    )

    ax.axvspan(
        pd.Timestamp("2015-01-01"),
        pd.Timestamp("2019-12-31"),
        color=COLORS["pre"],
        alpha=0.05,
        label="Pre-COVID (2015-2019)",
    )
    ax.axvspan(
        pd.Timestamp("2020-01-01"),
        pd.Timestamp("2024-12-31"),
        color=COLORS["post"],
        alpha=0.05,
        label="Post-COVID (2020-2024)",
    )
    ax.axvline(
        pd.Timestamp("2020-01-01"),
        color="white",
        lw=1.4,
        linestyle="--",
        label="Regime split (2020-01-01)",
    )

    ax.set_title(
        f"{window}-Day Rolling Annualized Volatility (%)",
        fontsize=14,
        fontweight="bold",
        color="white",
    )
    ax.set_ylabel("Annualized Volatility (%)")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig


def plot_volatility_boxplot(
    cac_pre: pd.Series,
    cac_post: pd.Series,
    sp5_pre: pd.Series,
    sp5_post: pd.Series,
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot distribution of daily squared returns across pre- and post-COVID periods."""
    apply_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        "Distribution of Daily Squared Returns by Period (Outliers Hidden)",
        fontsize=14,
        fontweight="bold",
        color="white",
    )

    for ax, pre, post, title in zip(
        axes,
        [cac_pre, sp5_pre],
        [cac_post, sp5_post],
        ["CAC 40", "S&P 500"],
        strict=True,
    ):
        data_pre = (pre.to_numpy() ** 2) * 1e4
        data_post = (post.to_numpy() ** 2) * 1e4
        bp = ax.boxplot(
            [data_pre, data_post],
            tick_labels=["2015-2019\n(Pre-COVID)", "2020-2024\n(Post-COVID)"],
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "white", "linewidth": 2},
        )
        for patch, color in zip(bp["boxes"], [COLORS["pre"], COLORS["post"]], strict=True):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
        ax.set_title(title, color="white", fontsize=13)
        ax.set_ylabel("Daily Squared Return (x10^4)")
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig


def plot_acf_squared_returns(
    cac_ret: pd.Series,
    sp5_ret: pd.Series,
    save_path: Path | None = None,
    n_lags: int = 40,
) -> plt.Figure:
    """Plot ACF of returns vs. squared returns to motivate HAC variance correction."""
    apply_plot_style()
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle(
        "Autocorrelation Function (ACF): Returns vs. Squared Returns — HAC Justification",
        fontsize=13,
        fontweight="bold",
        color="white",
    )

    for row, (ret, label, color) in enumerate(
        [(cac_ret, "CAC 40", COLORS["cac"]), (sp5_ret, "S&P 500", COLORS["sp5"])]
    ):
        for col, (series, title) in enumerate(
            [(ret, "Log-Returns (r_t)"), (ret**2, "Squared Returns (r_t^2)")]
        ):
            ax = axes[row, col]
            vals = series.dropna().to_numpy()
            acf_vals = acf(vals, nlags=n_lags, fft=True)
            conf = 1.96 / np.sqrt(len(vals))
            lags = np.arange(len(acf_vals))

            ax.bar(lags[1:], acf_vals[1:], color=color, alpha=0.75, width=0.8)
            ax.axhline(conf, color="white", linestyle="--", lw=0.8, alpha=0.65, label="95% band")
            ax.axhline(-conf, color="white", linestyle="--", lw=0.8, alpha=0.65)
            ax.axhline(0.0, color="white", lw=0.5)
            ax.set_title(f"{label} — {title}", color="white", fontsize=10)
            ax.set_xlabel("Lag")
            if col == 0:
                ax.legend(fontsize=8)
            ax.grid(True, alpha=0.2)

    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig


def plot_topic1_summary(
    results: dict[str, VolatilityTestResult],
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot summary bar charts of annualized volatilities and HAC test p-values."""
    apply_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        "Topic 1 Summary — COVID-19 Impact & Cross-Market Volatility Tests (HAC)",
        fontsize=14,
        fontweight="bold",
        color="white",
    )

    ax = axes[0]
    labels_vol = ["CAC 40\n2015-19", "CAC 40\n2020-24", "S&P 500\n2015-19", "S&P 500\n2020-24"]
    vols = [
        results["cac_pre_vs_post"].vol1_pct,
        results["cac_pre_vs_post"].vol2_pct,
        results["sp5_pre_vs_post"].vol1_pct,
        results["sp5_pre_vs_post"].vol2_pct,
    ]
    colors_vol = [COLORS["pre"], COLORS["post"], COLORS["pre"], COLORS["post"]]
    bars = ax.bar(labels_vol, vols, color=colors_vol, alpha=0.85, edgecolor="white", lw=0.5)
    for bar, val in zip(bars, vols, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.35,
            f"{val:.2f}%",
            ha="center",
            color="white",
            fontsize=10,
        )
    ax.set_title("Annualized Volatility by Period (%)", color="white")
    ax.set_ylabel("Volatility (%)")
    ax.set_ylim(0, max(vols) * 1.18)
    ax.grid(True, alpha=0.3, axis="y")

    ax2 = axes[1]
    test_names = [
        "CAC 40\nPre vs. Post",
        "S&P 500\nPre vs. Post",
        "CAC vs. S&P\n2015-19 (paired)",
        "CAC vs. S&P\n2020-24 (paired)",
    ]
    keys = ["cac_pre_vs_post", "sp5_pre_vs_post", "cross_pre_paired", "cross_post_paired"]
    pvals = [results[k].p_value for k in keys]
    bar_colors = [COLORS["post"] if p < 0.05 else COLORS["pre"] for p in pvals]
    bars2 = ax2.bar(test_names, pvals, color=bar_colors, alpha=0.85, edgecolor="white", lw=0.5)
    for bar, val in zip(bars2, pvals, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.012,
            f"{val:.4f}",
            ha="center",
            color="white",
            fontsize=9,
        )
    ax2.axhline(0.05, color="#ffd93d", linestyle="--", lw=1.5, label="alpha = 0.05")
    ax2.set_title("HAC Test p-Values (red = reject H0 at 5%)", color="white")
    ax2.set_ylabel("p-Value")
    ax2.set_ylim(0, max(max(pvals) * 1.18, 0.12))
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3, axis="y")

    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig


# ---------------------------------------------------------------------------
# Topic 2 Figures
# ---------------------------------------------------------------------------


def plot_volatility_comparison(
    returns: pd.Series,
    sigma2_tgarch: np.ndarray,
    sigma2_egarch: np.ndarray,
    label: str,
    save_path: Path | None = None,
    trading_days: int = 252,
) -> plt.Figure:
    """Compare annualized conditional volatility from T-GARCH(1,1) vs. E-GARCH(1,1)."""
    apply_plot_style()
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
    fig.suptitle(
        f"T-GARCH(1,1) vs. E-GARCH(1,1) — {label}",
        fontsize=14,
        fontweight="bold",
        color="white",
    )

    dates = returns.index
    ann_factor = np.sqrt(trading_days) * 100.0
    sigma_tg = np.sqrt(sigma2_tgarch) * ann_factor
    sigma_eg = np.sqrt(sigma2_egarch) * ann_factor
    diff = sigma_tg - sigma_eg

    axes[0].plot(dates, returns.to_numpy() * 100.0, color=COLORS["cac"], lw=0.6, alpha=0.8)
    axes[0].set_title("Daily Log-Returns (%)", color="white")
    axes[0].set_ylabel("Return (%)")
    axes[0].axhline(0.0, color="white", lw=0.5, linestyle="--")

    axes[1].plot(dates, sigma_tg, color=COLORS["sigma"], lw=1.1, label="T-GARCH(1,1)", alpha=0.9)
    axes[1].plot(
        dates,
        sigma_eg,
        color=COLORS["std"],
        lw=1.1,
        label="E-GARCH(1,1)",
        alpha=0.9,
        linestyle="--",
    )
    axes[1].set_title("Estimated Annualized Conditional Volatility (%)", color="white")
    axes[1].set_ylabel("Volatility (%)")
    axes[1].legend(fontsize=9)

    axes[2].fill_between(dates, diff, color=COLORS["sp5"], alpha=0.4)
    axes[2].plot(dates, diff, color=COLORS["sp5"], lw=0.8)
    axes[2].axhline(0.0, color="white", lw=0.5, linestyle="--")
    axes[2].set_title("Spread: T-GARCH minus E-GARCH (pp)", color="white")
    axes[2].set_ylabel("Percentage Points")

    for ax in axes:
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig


def plot_leverage_effect(
    tgarch_fit: TGarchFitResult,
    label: str,
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot the T-GARCH News Impact Curve and asymmetry coefficient comparison."""
    apply_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        f"Volatility Leverage Effect (T-GARCH(1,1)) — {label}",
        fontsize=14,
        fontweight="bold",
        color="white",
    )

    omega = tgarch_fit.omega
    alpha_m = tgarch_fit.alpha_minus
    alpha_p = tgarch_fit.alpha_plus
    beta = tgarch_fit.beta
    sigma2_mean = float(np.mean(tgarch_fit.sigma2))

    shocks = np.linspace(-0.06, 0.06, 500)
    nic_tgarch = np.where(
        shocks < 0.0,
        omega + alpha_m * (shocks**2) + beta * sigma2_mean,
        omega + alpha_p * (shocks**2) + beta * sigma2_mean,
    )
    nic_sym = omega + 0.5 * (alpha_m + alpha_p) * (shocks**2) + beta * sigma2_mean

    ax = axes[0]
    ax.plot(
        shocks * 100.0,
        np.sqrt(nic_tgarch) * 100.0,
        color=COLORS["sigma"],
        lw=2.2,
        label="T-GARCH (asymmetric)",
    )
    ax.plot(
        shocks * 100.0,
        np.sqrt(nic_sym) * 100.0,
        color=COLORS["sp5"],
        lw=2.0,
        linestyle="--",
        label="Symmetric benchmark",
    )
    ax.axvline(0.0, color="white", lw=0.8, linestyle="--", alpha=0.6)
    ax.set_xlabel("Previous Shock r_{t-1} (%)")
    ax.set_ylabel("Conditional Daily Volatility sigma_t (%)")
    ax.set_title("News Impact Curve (NIC)", color="white")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    ax2 = axes[1]
    vals = [alpha_m, alpha_p]
    ax2.bar(
        ["alpha_minus\n(negative shocks)", "alpha_plus\n(positive shocks)"],
        vals,
        color=[COLORS["sigma"], COLORS["std"]],
        alpha=0.85,
        edgecolor="white",
        lw=0.8,
        width=0.5,
    )
    y_pad = max(max(vals) * 0.04, 0.002)
    for idx, val in enumerate(vals):
        ax2.text(idx, val + y_pad, f"{val:.4f}", ha="center", color="white", fontsize=12)
    ax2.set_title("Estimated Shock Coefficients", color="white")
    ax2.set_ylabel("Parameter Value")
    ax2.set_ylim(0, max(vals) * 1.22 if max(vals) > 0 else 0.1)
    ax2.grid(True, alpha=0.3, axis="y")

    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig


def plot_residual_diagnostics(
    std_resid: np.ndarray,
    dates: pd.DatetimeIndex | None,
    label: str,
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot QQ-plot, histogram, squared-residual ACF, and standardized residual series."""
    apply_plot_style()
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(
        f"Standardized Residual Diagnostics — {label}",
        fontsize=13,
        fontweight="bold",
        color="white",
    )

    valid_mask = np.isfinite(std_resid)
    resid = std_resid[valid_mask]
    x_axis = dates[valid_mask] if dates is not None else np.arange(len(resid))

    ax = axes[0, 0]
    (osm, osr), (slope, intercept, _) = stats.probplot(resid)
    ax.scatter(osm, osr, color=COLORS["cac"], s=3, alpha=0.55)
    x_line = np.linspace(min(osm), max(osm), 100)
    ax.plot(x_line, slope * x_line + intercept, color="white", lw=1.5, linestyle="--")
    ax.set_title("Normal Q-Q Plot", color="white")
    ax.set_xlabel("Theoretical Quantiles")
    ax.set_ylabel("Sample Quantiles")
    ax.grid(True, alpha=0.3)

    ax2 = axes[0, 1]
    ax2.hist(resid, bins=60, color=COLORS["cac"], alpha=0.75, density=True, edgecolor="none")
    x_norm = np.linspace(resid.min(), resid.max(), 200)
    ax2.plot(x_norm, stats.norm.pdf(x_norm), color="white", lw=2.0, label="N(0, 1)")
    ax2.set_title("Standardized Residual Distribution", color="white")
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    ax3 = axes[1, 0]
    acf_vals = acf(resid**2, nlags=30, fft=True)
    conf = 1.96 / np.sqrt(len(resid))
    ax3.bar(range(1, len(acf_vals)), acf_vals[1:], color=COLORS["sp5"], alpha=0.75, width=0.8)
    ax3.axhline(conf, color="white", linestyle="--", lw=0.8)
    ax3.axhline(-conf, color="white", linestyle="--", lw=0.8)
    ax3.axhline(0.0, color="white", lw=0.5)
    ax3.set_title("ACF of Squared Standardized Residuals (ARCH Check)", color="white")
    ax3.set_xlabel("Lag")
    ax3.grid(True, alpha=0.2)

    ax4 = axes[1, 1]
    ax4.plot(x_axis, resid, color=COLORS["std"], lw=0.55, alpha=0.85)
    ax4.axhline(0.0, color="white", lw=0.5, linestyle="--")
    ax4.axhline(2.0, color="#ffd93d", lw=0.8, linestyle="--", alpha=0.7)
    ax4.axhline(-2.0, color="#ffd93d", lw=0.8, linestyle="--", alpha=0.7)
    ax4.set_title("Standardized Residuals Over Time", color="white")
    ax4.grid(True, alpha=0.3)

    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig


def plot_model_comparison_summary(
    summary_rows: dict[str, dict[str, float]],
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot side-by-side log-likelihood and T-GARCH asymmetry coefficients."""
    apply_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        "Asymmetric GARCH Model Comparison — T-GARCH(1,1) vs. E-GARCH(1,1)",
        fontsize=14,
        fontweight="bold",
        color="white",
    )

    models = list(summary_rows.keys())
    x = np.arange(len(models))
    width = 0.35

    ll_tg = [summary_rows[m]["ll_tgarch"] for m in models]
    ll_eg = [summary_rows[m]["ll_egarch"] for m in models]
    ax = axes[0]
    ax.bar(x - width / 2, ll_tg, width, label="T-GARCH(1,1)", color=COLORS["sigma"], alpha=0.85)
    ax.bar(x + width / 2, ll_eg, width, label="E-GARCH(1,1)", color=COLORS["std"], alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_title("Pseudo Log-Likelihood (higher is better)", color="white")
    ax.set_ylabel("Log-Likelihood")
    y_min = min(ll_tg + ll_eg) * 0.995
    y_max = max(ll_tg + ll_eg) * 1.005
    ax.set_ylim(y_min, y_max)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis="y")

    alpha_m_vals = [summary_rows[m]["alpha_minus"] for m in models]
    alpha_p_vals = [summary_rows[m]["alpha_plus"] for m in models]
    ax2 = axes[1]
    ax2.bar(
        x - width / 2,
        alpha_m_vals,
        width,
        label="alpha_minus (negative shocks)",
        color=COLORS["sigma"],
        alpha=0.85,
    )
    ax2.bar(
        x + width / 2,
        alpha_p_vals,
        width,
        label="alpha_plus (positive shocks)",
        color=COLORS["std"],
        alpha=0.85,
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(models)
    ax2.set_title("T-GARCH Asymmetry: alpha_minus vs. alpha_plus", color="white")
    ax2.set_ylabel("Estimated Value")
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3, axis="y")

    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig


# ---------------------------------------------------------------------------
# Topic 3 Figures
# ---------------------------------------------------------------------------


def plot_sv_simulation(
    sv_returns: np.ndarray,
    sv_sigma: np.ndarray,
    save_path: Path | None = None,
    trading_days: int = 252,
) -> plt.Figure:
    """Plot a simulated stochastic volatility path and latent volatility."""
    apply_plot_style()
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    fig.suptitle(
        f"Simulated Discrete-Time Stochastic Volatility (SV) Process ({len(sv_returns):,} obs.)",
        fontsize=14,
        fontweight="bold",
        color="white",
    )

    axes[0].plot(sv_returns * 100.0, color=PALETTE[0], lw=0.6, alpha=0.8)
    axes[0].set_title("Simulated Returns (%)", color="white")
    axes[0].set_ylabel("Return (%)")
    axes[0].axhline(0.0, color="white", lw=0.5, linestyle="--")

    axes[1].plot(sv_sigma * np.sqrt(trading_days) * 100.0, color=PALETTE[2], lw=1.0)
    axes[1].set_title("Latent Annualized Volatility sigma_t (%)", color="white")
    axes[1].set_ylabel("Volatility (%)")
    axes[1].set_xlabel("Time Step")

    for ax in axes:
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig


def plot_garch_convergence(
    conv_results: dict[int, dict[str, list[float]]],
    frequencies: list[int],
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot mean +/- 1 std of estimated GARCH(1,1) parameters across frequencies."""
    apply_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        "GARCH(1,1) Parameter Estimates Across Sampling Frequencies",
        fontsize=13,
        fontweight="bold",
        color="white",
    )

    x = np.arange(len(frequencies))
    for ax, param in zip(axes, ["alpha", "beta"], strict=True):
        means = np.array([np.mean(conv_results[f][param]) for f in frequencies])
        stds = np.array([np.std(conv_results[f][param]) for f in frequencies])
        ax.errorbar(
            x,
            means,
            yerr=stds,
            fmt="o-",
            color=PALETTE[0],
            capsize=5,
            lw=2.0,
            markersize=7,
            ecolor=PALETTE[1],
            label="Mean +/- 1 std",
        )
        ax.fill_between(x, means - stds, means + stds, alpha=0.2, color=PALETTE[0])
        ax.set_xticks(x)
        ax.set_xticklabels([f"1/{f}" for f in frequencies])
        ax.set_xlabel("Sampling Frequency")
        ax.set_title(f"Parameter {param}", color="white")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig


def plot_garch_vs_realized_vol(
    returns: pd.Series,
    sigma2_garch: np.ndarray,
    label: str,
    save_path: Path | None = None,
    window: int = 21,
    trading_days: int = 252,
) -> plt.Figure:
    """Compare GARCH(1,1) conditional volatility with rolling realized volatility."""
    apply_plot_style()
    fig, ax = plt.subplots(figsize=(14, 6))

    ann_factor = np.sqrt(trading_days) * 100.0
    sigma_garch = np.sqrt(sigma2_garch) * ann_factor
    realized = returns.rolling(window).std() * ann_factor

    ax.plot(
        returns.index,
        sigma_garch,
        color=PALETTE[3],
        lw=1.2,
        label="GARCH(1,1) volatility",
        alpha=0.9,
    )
    ax.plot(
        returns.index,
        realized.values,
        color=PALETTE[2],
        lw=1.2,
        label=f"{window}-day rolling realized vol",
        alpha=0.9,
    )
    ax.set_title(
        f"GARCH(1,1) vs. {window}-Day Realized Volatility — {label}",
        color="white",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_ylabel("Annualized Volatility (%)")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig


def plot_var_backtest(
    returns: pd.Series,
    var_loss: np.ndarray,
    backtest: VaRBacktestResult,
    label: str,
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot realized returns vs. dynamic GARCH VaR threshold and return distribution."""
    apply_plot_style()
    fig, axes = plt.subplots(2, 1, figsize=(14, 9))
    pct_level = int(round(backtest.confidence * 100))
    fig.suptitle(
        f"Gaussian GARCH(1,1) {pct_level}% VaR Backtest — {label} "
        f"(Kupiec p={backtest.kupiec_pvalue:.4g})",
        fontsize=14,
        fontweight="bold",
        color="white",
    )

    dates = returns.index
    r_pct = returns.to_numpy() * 100.0
    var_line = -var_loss * 100.0

    ax = axes[0]
    ax.plot(dates, r_pct, color=PALETTE[0], lw=0.6, alpha=0.8, label="Daily returns (%)")
    ax.plot(dates, var_line, color=PALETTE[3], lw=1.2, alpha=0.9, label=f"{pct_level}% VaR bound")
    viol_dates = dates[backtest.violations]
    ax.scatter(
        viol_dates,
        r_pct[backtest.violations],
        color="#ff4b4b",
        s=18,
        zorder=5,
        label=f"Violations ({backtest.n_violations} / {backtest.n_obs}, "
        f"{backtest.observed_rate * 100:.2f}%)",
        alpha=0.95,
    )
    ax.axhline(0.0, color="white", lw=0.5, linestyle="--")
    ax.set_title(f"Returns vs. {pct_level}% VaR Threshold", color="white")
    ax.set_ylabel("Return (%)")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    ax2 = axes[1]
    ax2.hist(r_pct, bins=80, color=PALETTE[0], alpha=0.65, density=True, label="Empirical returns")
    mean_var = float(np.mean(var_line))
    ax2.axvline(
        mean_var,
        color=PALETTE[3],
        lw=2.0,
        linestyle="--",
        label=f"Mean {pct_level}% VaR = {mean_var:.2f}%",
    )
    x_norm = np.linspace(r_pct.min(), r_pct.max(), 200)
    ax2.plot(
        x_norm,
        stats.norm.pdf(x_norm, r_pct.mean(), r_pct.std()),
        color="white",
        lw=1.5,
        label="Fitted Normal",
    )
    ax2.set_title("Return Distribution & Average VaR Bound", color="white")
    ax2.set_xlabel("Daily Return (%)")
    ax2.set_ylabel("Density")
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig
