# Global Multi-Asset Portfolio Optimization & FRM Risk Analytics Lab (v2.0)

[![Live Interactive Terminal](https://img.shields.io/badge/Live%20Terminal-GitHub%20Pages-38bdf8?style=flat-square&logo=github)](https://zhaoxinming89-hash.github.io/quant-portfolio-lab/)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab?style=flat-square&logo=python&logoColor=white)](requirements.txt)
[![Tests](https://img.shields.io/badge/pytest-8%20passed-34d399?style=flat-square&logo=pytest&logoColor=white)](tests/test_quant_engine.py)

> **Author**: Xinming Zhao (Financial Engineering Undergraduate, Nanjing Audit University)  
> **Stack**: Python · NumPy · Pandas · SciPy (`SLSQP` & Hierarchical Clustering) · Matplotlib · yfinance · Zero-Dependency Interactive HTML/SVG Terminal  
> **Live Interactive Terminal (EN / 中文 + Real-Time VaR Sandbox)**: [Open Full Quant Terminal on GitHub Pages →](https://zhaoxinming89-hash.github.io/quant-portfolio-lab/)

An institutional, from-first-principles quantitative portfolio construction and **FRM Part 1/2 market risk laboratory** built on **5 years of real daily market data (`2021-12-27` to `2026-12-24`, 1,255 trading days)** across 6 global cross-asset ETFs.

![V2.0 Quant & FRM Dashboard Preview](output/dashboard_preview.png)

---

## What's New in V2.0

- **6 Institutional Allocation Models** (all implemented transparently from first principles): added **Hierarchical Risk Parity (HRP — López de Prado, 2016)** and **Black-Litterman Bayesian Equilibrium (He & Litterman, 1999)** with strictly causal walk-forward momentum views.
- **Causal Basel III / Kupiec POF & Christoffersen VaR Backtesting**: daily pre-market 99% Historical vs. Gaussian VaR forecasts across 1,002 out-of-sample days with Basel III 250-day Traffic Light classification.
- **10,000-Path Correlated Multivariate Student-$t$ (`df = 4.7`) vs. Gaussian Monte Carlo**: variance-matched correlated simulations exposing short-horizon 10-day Basel fat-tail risk (`+76 to +90 bps` higher 99% CVaR) alongside 1-year CLT wealth cones.
- **Historical Crisis Stress-Test Replay (2022–2026) & Hypothetical Factor Shocks**: evaluates resilience across 5 real market regimes (2022 Fed rate-hike stock-bond crash, 2023 5% yield surge, 2024 Yen carry unwind, 2025 tariff shock, 2026 Q4 equity-gold pullback) + 3 forward macro shocks.
- **Live Client-Side Portfolio Sandbox (EN / 中文)**: interactive browser terminal with real-time 6-asset weight sliders computing exact Historical VaR, Parametric VaR, CVaR, Beta, and Euler Risk Contributions across all 1,254 real trading days instantaneously.
- **Automated Verification (`pytest`)**: 8 mathematical invariant tests (Euler identity, HRP permutation invariance, Black-Litterman Bayesian neutrality, Kupiec edge cases, and strict anti-look-ahead verification).

---

## 1. Asset Universe (Global Cross-Asset Allocation)

| Ticker | Asset Class | Benchmark / Exposure | BL Strategic Prior |
| :--- | :--- | :--- | :---: |
| **SPY** | US Equities | S&P 500 Large Cap | 35% |
| **QQQ** | US Growth / Tech | Nasdaq-100 | 15% |
| **VGK** | European Equities | FTSE Developed Europe | 15% |
| **EEM** | Emerging Markets | MSCI Emerging Markets | 10% |
| **TLT** | Sovereign Duration | US 20+ Year Treasury Bonds | 18% |
| **GLD** | Commodity / Safe Haven | Physical Gold | 7% |

---

## 2. Quantitative Models & Mathematical Formulations

All optimizers enforce long-only full-investment constraints ($\sum_{i=1}^N w_i = 1,\; w_i \ge 0$):

1. **Equal-Weight ($1/N$)**: $w_i = 1/N$.
2. **Global Minimum Variance (GMVP)**: $\min_{\mathbf{w}} \; \mathbf{w}^\top \Sigma \mathbf{w}$.
3. **Maximum Sharpe Ratio (Markowitz Tangency)** ($r_f = 4.0\%$): $\max_{\mathbf{w}} \; \frac{\mathbf{w}^\top \boldsymbol{\mu} - r_f}{\sqrt{\mathbf{w}^\top \Sigma \mathbf{w}}}$.
4. **Risk Parity / Equal Risk Contribution (ERC)**: Using Euler's decomposition $RC_i = w_i \cdot \frac{(\Sigma \mathbf{w})_i}{\sigma_p}$, minimizes $\sum_{i=1}^N \left(\frac{RC_i}{\sigma_p} - \frac{1}{N}\right)^2$.
5. **Hierarchical Risk Parity (HRP)**:
   - Tree clustering on correlation distance $d_{ij} = \sqrt{\frac{1}{2}(1 - \rho_{ij})}$ with Ward linkage;
   - Quasi-diagonalization along dendrogram leaf order (`SPY → QQQ → VGK → EEM → TLT → GLD`);
   - Recursive inverse-variance bisection $\alpha = 1 - \frac{V_L}{V_L + V_R}$ (**zero covariance matrix inversion**).
6. **Black-Litterman Bayesian Model**:
   - Market-implied equilibrium excess returns: $\boldsymbol{\Pi} = \delta \Sigma \mathbf{w}_{\text{mkt}}$ ($\delta = 2.5,\; \tau = 0.05$);
   - Exact Bayesian posterior blending prior equilibrium with macro / causal momentum views $(\mathbf{P}, \mathbf{Q}, \Omega)$:
     $$\boldsymbol{\mu}_{BL} = \left[(\tau \Sigma)^{-1} + \mathbf{P}^\top \Omega^{-1} \mathbf{P}\right]^{-1} \left[(\tau \Sigma)^{-1} \boldsymbol{\Pi} + \mathbf{P}^\top \Omega^{-1} \mathbf{Q}\right], \qquad \Sigma_{BL} = \Sigma + \left[(\tau \Sigma)^{-1} + \mathbf{P}^\top \Omega^{-1} \mathbf{P}\right]^{-1}$$

### Anti-Look-Ahead Walk-Forward Protocol
Out-of-sample evaluation (`2022-12-28` to `2026-12-24`, **1,002 trading days**):
- Trailing **252-day estimation window** with 10% diagonal covariance shrinkage;
- Rebalanced every **63 trading days** (16 quarters) with **10 bps one-way turnover cost**;
- Black-Litterman walk-forward views generated strictly causally from trailing 12M-skip-1M risk-adjusted momentum;
- Natural weight drift tracked daily between rebalance dates.

---

## 3. Empirical Results (Out-of-Sample Walk-Forward)

| Strategy | OOS CAGR | Ann. Vol | Sharpe (4%) | Sortino | Max Drawdown | Hist VaR 95% | CVaR 99% | Avg Qtr Turnover |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Equal Weight (1/N)** | 15.75% | 12.97% | 0.88 | 1.29 | -13.32% | 1.25% | 2.83% | 4.2% |
| **Min Variance (GMVP)** | 13.10% | **10.29%** | 0.86 | 1.25 | -10.30% | **0.99%** | **2.11%** | 23.3% |
| **Max Sharpe (Tangency)** | **19.05%** | 16.39% | 0.90 | 1.27 | -20.42% | 1.54% | 4.19% | 57.6% |
| **Risk Parity (ERC)** | 14.45% | 11.58% | 0.88 | 1.28 | -10.17% | 1.14% | 2.41% | **8.3%** |
| **Hierarchical Risk Parity (HRP)** | 14.26% | 11.12% | 0.89 | 1.30 | **-9.76%** | 1.08% | 2.35% | 16.2% |
| **Black-Litterman (BL)** | 18.17% | 13.77% | **0.99** | **1.45** | -12.95% | 1.32% | 3.14% | 38.2% |

### Causal Basel III / Kupiec 99% VaR Backtest (1,002 OOS Days · Expected: 10.0)

| Strategy | Hist 99% Exc | Kupiec p-val | Basel III (250d) | Gaussian 99% Exc | Gaussian p-val |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Hierarchical Risk Parity (HRP)** | **14** | **0.233 (PASS)** | YELLOW (5) | 21 | 0.002 (REJECT) |
| **Risk Parity (ERC)** | 15 | **0.141 (PASS)** | YELLOW (5) | 23 | 0.000 (REJECT) |
| **Equal Weight (1/N)** | 15 | **0.141 (PASS)** | YELLOW (6) | 21 | 0.002 (REJECT) |
| **Black-Litterman (BL)** | 18 | 0.023 (REJECT) | YELLOW (8) | 22 | 0.001 (REJECT) |
| **Min Variance (GMVP)** | 18 | 0.023 (REJECT) | YELLOW (5) | 24 | 0.000 (REJECT) |
| **Max Sharpe (Tangency)** | 22 | 0.001 (REJECT) | YELLOW (9) | 29 | 0.000 (REJECT) |

### Key Quantitative & FRM Insights
- **Black-Litterman Beats Markowitz Out-of-Sample**: By anchoring expected returns to market equilibrium instead of noisy sample means, Black-Litterman achieves the **highest OOS Sharpe (`0.99`) and Sortino (`1.45`)**, slashing Max Sharpe's drawdown by **747 bps** (`-12.95%` vs. `-20.42%`) and reducing turnover by 34%.
- **HRP Delivers Single-Digit Drawdown Without Matrix Inversion**: HRP is the only strategy with single-digit OOS maximum drawdown (`-9.76%`), outperforming GMVP on CAGR, Sharpe, Sortino, MaxDD, and Kupiec VaR calibration.
- **Empirical Proof of Fat Tails**: Parametric Gaussian 99% VaR is **rejected by Kupiec POF across all 6 strategies (`p <= 0.002`)**; in 10,000-path correlated simulations (`Student-t df = 4.7`), 10-day Basel regulatory 99% CVaR exceeds Gaussian CVaR by **+76 to +90 bps**.

---

## 4. Quick Start & Automated Testing

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python 01_fetch_data.py          # Fetch 5Y adjusted ETF prices -> data/prices.csv
python 02_portfolio_optimizer.py # Run 6 models, Kupiec VaR backtest, 10k Student-t MC & stress tests
python 03_generate_report.py     # Build output/portfolio_report.html, docs/index.html & dashboard_preview.png
pytest -v                        # Run 8 mathematical invariant & anti-look-ahead tests
open output/portfolio_report.html
```
