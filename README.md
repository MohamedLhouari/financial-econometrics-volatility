# Financial Econometrics — Volatility & Market Risk Analysis

![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![CI](https://github.com/MohamedLhouari/financial-econometrics-volatility/actions/workflows/ci.yml/badge.svg)

An end-to-end, reproducible empirical study of financial market volatility and tail risk on the **CAC 40** (`^FCHI`) and **S&P 500** (`^GSPC`) over **2015–2024**.

> Built as a clean, modular Python package (`src/fin_econometrics/`) with CLI orchestration, automated tests, GitHub Actions CI, an interactive Jupyter walkthrough, and a companion academic LaTeX report.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Key Empirical Findings](#key-empirical-findings)
- [Visual Highlights](#visual-highlights)
- [Architecture & Tech Stack](#architecture--tech-stack)
- [Installation & Configuration](#installation--configuration)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Future Improvements](#future-improvements)
- [Author & License](#author--license)

---

## Project Overview

This repository investigates three core questions in empirical financial econometrics:

1. **Topic 1 — COVID-19 Structural Break & Cross-Market Volatility Tests (HAC):**
   - Tests whether annualized volatility shifted significantly between **pre-COVID (2015–2019)** and **post-COVID (2020–2024)** using independent two-sample **Newey–West HAC** Z-tests on squared returns ($r_t^2$) to correct for volatility clustering.
   - Compares CAC 40 vs. S&P 500 within each regime using **paired HAC Z-tests** aligned on common trading dates to properly account for contemporaneous cross-market correlation.

2. **Topic 2 — Asymmetric GARCH & Leverage Effect (T-GARCH vs. E-GARCH):**
   - Estimates **T-GARCH(1,1) / GJR-GARCH(1,1)** and **E-GARCH(1,1)** (Nelson, 1991) via Gaussian quasi-maximum likelihood (QML) using percentage-scaled optimization for robust convergence and exact decimal-scale likelihood/AIC/BIC comparison.
   - Formally tests leverage asymmetry ($H_0: \alpha_- = \alpha_+$) using a **Bollerslev–Wooldridge QML sandwich Wald test** with boundary-safe finite differences.

3. **Topic 3 — Stochastic Volatility, Temporal Aggregation & VaR Backtesting:**
   - Simulates a discrete-time log-normal **stochastic volatility (SV)** process ($\mu = -2.0$, $\phi = 0.98$, $\sigma_v = 0.10$) and studies GARCH(1,1) parameter dispersion across sampling frequencies (`1/1` to `1/100`, 20 replications × 50,000 observations).
   - Fits GARCH(1,1) on real CAC 40 and S&P 500 returns and backtests **99% Gaussian Value-at-Risk (VaR)** using the **Kupiec Proportion-of-Failures (POF)** likelihood-ratio test.

---

## Key Empirical Findings

### Topic 1 — HAC Volatility Equality Tests

| Test | Comparison | Paired | Vol. 1 (% ann.) | Vol. 2 (% ann.) | Z-stat | p-value | Decision (5%) |
|---|---|---|---|---|---|---|---|
| `cac_pre_vs_post` | CAC 40: 2015–19 vs. 2020–24 | No | 16.85% | 20.57% | -1.7904 | 0.0734 | Fail to reject $H_0$ |
| `sp5_pre_vs_post` | S&P 500: 2015–19 vs. 2020–24 | No | 13.47% | 21.44% | -2.6687 | **0.0076** | **Reject $H_0$** |
| `cross_pre_paired` | CAC 40 vs. S&P 500 (2015–19) | Yes | 16.96% | 13.29% | 4.9673 | **0.000001** | **Reject $H_0$** |
| `cross_post_paired` | CAC 40 vs. S&P 500 (2020–24) | Yes | 20.72% | 21.47% | -0.6849 | 0.4934 | Fail to reject $H_0$ |

> **Insight:** The COVID-19 regime strongly raised US equity volatility (+59%) and eliminated the pre-pandemic volatility gap between Paris and New York.

### Topic 2 — Asymmetric GARCH(1,1) & QML Wald Leverage Test

| Index | T-GARCH $\hat{\alpha}_-$ | T-GARCH $\hat{\alpha}_+$ | T-GARCH $\hat{\beta}$ | Persistence | Wald $W$ (p-value) | E-GARCH $\hat{\gamma}$ | LL (T-GARCH / E-GARCH) |
|---|---|---|---|---|---|---|---|
| **CAC 40** | 0.2215 | 0.0090 | 0.8542 | 0.9695 | **25.83** ($3.74 \times 10^{-7}$) | -0.1529 | 8,164.94 / **8,176.81** |
| **S&P 500** | 0.2874 | 0.0547 | 0.8015 | 0.9725 | **20.60** ($5.65 \times 10^{-6}$) | -0.1614 | 8,372.30 / **8,384.52** |

> **Insight:** Negative shocks amplify conditional variance far more than positive shocks on both markets ($p < 10^{-5}$ under QML sandwich Wald tests), while E-GARCH(1,1) achieves superior log-likelihood and AIC/BIC on both indices.

### Topic 3 — GARCH(1,1) & 99% Gaussian VaR Backtest

| Index | $\hat{\omega}$ | $\hat{\alpha}$ | $\hat{\beta}$ | Persistence | Mean VaR 99% | Violations | Obs. Rate (Exp. 1%) | Kupiec LR (p-value) |
|---|---|---|---|---|---|---|---|---|
| **CAC 40** | $5.95 \times 10^{-6}$ | 0.1512 | 0.8066 | 0.9578 | 2.51% | 49 / 2,558 | **1.92%** | **17.08** ($3.6 \times 10^{-5}$) |
| **S&P 500** | $3.85 \times 10^{-6}$ | 0.1683 | 0.7988 | 0.9671 | 2.25% | 52 / 2,514 | **2.07%** | **22.16** ($2.5 \times 10^{-6}$) |

> **Insight:** Gaussian GARCH(1,1) produces roughly **2×** as many 99% VaR breaches as expected, decisively rejected by Kupiec's POF test due to fat-tailed equity returns.

---

## Visual Highlights

### 1. COVID-19 Impact & Paired Cross-Market HAC Tests
![Topic 1 HAC Test Summary](docs/figures/t1_test_summary.png)

### 2. T-GARCH(1,1) Leverage Effect & News Impact Curve (CAC 40)
![CAC 40 Leverage Effect](docs/figures/t2_cac40_leverage_effect.png)

### 3. Gaussian GARCH(1,1) 99% VaR Backtest (CAC 40)
![CAC 40 VaR Backtest](docs/figures/t3_cac40_var_backtest.png)

---

## Architecture & Tech Stack

- **Core Stack:** Python 3.10+, NumPy, SciPy (`SLSQP`, `L-BFGS-B`, `lfilter` C-level variance recursion), pandas, statsmodels, Matplotlib, yfinance.
- **Engineering Standards:**
  - `src/` package layout with full type annotations and Google-style docstrings.
  - Structured `logging` throughout (no global warning suppression).
  - Percentage-scaled GARCH/T-GARCH MLE optimization with multi-start initialization to eliminate scale-induced optimizer stalls.
  - Environment-driven configuration via `.env` / `.env.example` (no hardcoded machine paths).
  - Automated unit tests (`unittest` / `pytest`) and GitHub Actions CI (`ruff` + `pytest` on Python 3.11 & 3.12).

---

## Installation & Configuration

### 1. Clone and create a virtual environment

```bash
git clone https://github.com/MohamedLhouari/financial-econometrics-volatility.git
cd financial-econometrics-volatility
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1
```

### 2. Install the package

```bash
# Recommended editable install with dev tools (pytest, ruff, jupyter)
pip install -e ".[dev]"

# Or runtime dependencies only
pip install -r requirements.txt
```

### 3. Optional environment configuration

No API keys are required (`yfinance` fetches public Yahoo Finance data anonymously). To override default paths, date windows, or offline mode:

```bash
cp .env.example .env
```

Available variables: `DATA_DIR`, `OUTPUT_DIR`, `START_DATE`, `END_DATE`, `OFFLINE_MODE`, `LOG_LEVEL`.

---

## Usage

### Run via CLI

```bash
# Run all three topics (downloads data to data/ if not already cached)
python -m fin_econometrics --topic all

# Run an individual topic
python -m fin_econometrics --topic 2

# Use installed console script offline with cached CSVs
fin-econ --topic all --offline

# Customize Topic 3 Monte Carlo simulation size
fin-econ --topic 3 --n-hf 20000 --n-sims 10
```

All generated CSV tables and PNG charts are written to `outputs/results/` and `outputs/figures/` (both gitignored).

### Explore the Interactive Notebook

```bash
jupyter notebook notebooks/financial_econometrics_analysis.ipynb
```

### Run the Test Suite & Linter

```bash
# With pytest (recommended)
pytest -v

# Or built-in unittest (zero extra dev dependencies)
python -m unittest discover -s tests -v

# Lint check
ruff check src tests
```

### Compile the Companion LaTeX Report

After running the pipeline so `outputs/figures/` is populated:

```bash
cd docs
pdflatex report.tex
pdflatex report.tex  # second pass resolves cross-references & TOC
```

---

## Project Structure

```text
financial-econometrics-volatility/
├── .github/
│   └── workflows/
│       └── ci.yml                       # Ruff linting + pytest matrix (3.11, 3.12)
├── docs/
│   ├── figures/                         # Curated summary PNGs rendered in README
│   └── report.tex                       # Academic English LaTeX report
├── notebooks/
│   └── financial_econometrics_analysis.ipynb
├── src/
│   └── fin_econometrics/
│       ├── __init__.py
│       ├── __main__.py
│       ├── cli.py                       # Unified argparse CLI (`fin-econ`)
│       ├── config.py                    # ProjectConfig, .env loader, logging setup
│       ├── data.py                      # Cached CSV loader & yfinance downloader
│       ├── garch.py                     # Scaled GARCH, T-GARCH, E-GARCH & QML Wald
│       ├── pipeline.py                  # Topic 1–3 orchestration & CSV exports
│       ├── plotting.py                  # Unified dark-theme Matplotlib figures
│       ├── stochastic_vol.py            # SV simulation, aggregation, VaR & Kupiec
│       └── volatility_tests.py          # Newey-West HAC independent & paired tests
├── tests/
│   ├── test_garch.py
│   ├── test_stochastic_vol.py
│   └── test_volatility_tests.py
├── .env.example
├── .gitignore
├── LICENSE                              # MIT License
├── pyproject.toml
├── README.md
└── requirements.txt
```

*(Local directories `data/` and `outputs/` are created automatically at runtime and excluded from version control via `.gitignore`.)*

---

## Future Improvements

- Replace Gaussian innovations with **Student-*t*** and **skewed-*t*** distributions to capture excess kurtosis and skewness in VaR forecasting.
- Implement **Extreme Value Theory (EVT / GPD)** tail modeling and **Expected Shortfall (ES)** backtesting.
- Add **Christoffersen (1998)** conditional coverage and exceedance-independence tests alongside Kupiec POF.
- Extend Topic 3 to genuine intraday high-frequency data (e.g., 5-minute realized volatility and bipower variation).
- Add **rolling out-of-sample** forecasting evaluation (QLIKE / MSE loss functions) and **Model Confidence Sets**.

---

## Author & License

- **Author:** AIT LHOUARI Mohamed
- **License:** Distributed under the [MIT License](LICENSE).
