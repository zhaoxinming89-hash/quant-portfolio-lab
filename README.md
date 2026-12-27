# Global Multi-Asset Portfolio Optimization & FRM Risk Analytics Lab

> **Author**: Xinming Zhao (Financial Engineering Undergraduate, Nanjing Audit University)  
> **Stack**: Python · NumPy · Pandas · SciPy (`SLSQP`) · Matplotlib · yfinance · HTML/SVG Interactive Tearsheet  
> **Live Interactive Tearsheet**: [Open Full Wall Street Tearsheet on GitHub Pages →](https://zhaoxinming89-hash.github.io/quant-portfolio-lab/)

A transparent, from-first-principles quantitative portfolio construction and **FRM-aligned market risk analytics** project built on **5 years of real daily market data (`2021-12-16` to `2026-12-15`, 1,254 trading days)** across 6 global cross-asset ETFs.

![Dashboard Preview](output/dashboard_preview.png)

---

## 1. Asset Universe (Global Cross-Asset Allocation)

| Ticker | Asset Class | Benchmark / Exposure |
| :--- | :--- | :--- |
| **SPY** | US Equities | S&P 500 Large Cap |
| **QQQ** | US Growth / Tech | Nasdaq-100 |
| **VGK** | European Equities | FTSE Developed Europe |
| **EEM** | Emerging Markets | MSCI Emerging Markets |
| **TLT** | Sovereign Duration | US 20+ Year Treasury Bonds |
| **GLD** | Commodity / Safe Haven | Physical Gold |

---

## 2. Quantitative Models & Mathematical Formulations

All optimizers are implemented transparently using `scipy.optimize.minimize` (SLSQP) under long-only full-investment constraints ($\sum_{i=1}^N w_i = 1,\; w_i \ge 0$):

1. **Equal-Weight ($1/N$) Benchmark**: $w_i = 1/N$.
2. **Global Minimum Variance Portfolio (GMVP)**:
   $$\min_{\mathbf{w}} \; \mathbf{w}^\top \Sigma \mathbf{w}$$
3. **Maximum Sharpe Ratio (Markowitz Tangency Portfolio)** ($r_f = 4.0\%$):
   $$\max_{\mathbf{w}} \; \frac{\mathbf{w}^\top \boldsymbol{\mu} - r_f}{\sqrt{\mathbf{w}^\top \Sigma \mathbf{w}}}$$
4. **Risk Parity / Equal Risk Contribution (ERC)**:
   Using Euler's decomposition of portfolio volatility $\sigma_p = \sum_{i=1}^N RC_i$ where $RC_i = w_i \cdot \frac{(\Sigma \mathbf{w})_i}{\sigma_p}$:
   $$\min_{\mathbf{w}} \; \sum_{i=1}^N \left(\frac{RC_i}{\sigma_p} - \frac{1}{N}\right)^2$$

### Anti-Look-Ahead Walk-Forward Backtest
To prevent look-ahead bias, strategies are evaluated via **out-of-sample quarterly walk-forward rebalancing** (`2022-12-19` to `2026-12-15`):
- Trailing **252-day estimation window** with 10% diagonal covariance shrinkage;
- Rebalanced every **63 trading days** with **10 bps one-way transaction cost** deducted on turnover;
- Natural weight drift tracked daily between rebalance dates.

---

## 3. Empirical Results (Out-of-Sample Walk-Forward)

| Strategy | OOS CAGR | Ann. Vol | Sharpe (4%) | Sortino | Max Drawdown | Hist VaR 95% | Norm VaR 95% | CVaR 95% | Hist VaR 99% | CVaR 99% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Equal Weight (1/N)** | 14.41% | 12.95% | 0.80 | 1.15 | -13.46% | 1.26% | 1.29% | 1.83% | 2.37% | 2.83% |
| **Min Variance (GMVP)** | 12.66% | **10.32%** | 0.82 | 1.19 | -10.26% | **0.98%** | 1.02% | **1.42%** | **1.81%** | **2.11%** |
| **Max Sharpe (Tangency)** | **17.93%** | 16.32% | **0.85** | 1.19 | -18.95% | 1.56% | 1.62% | 2.46% | 2.95% | 4.10% |
| **Risk Parity (ERC)** | 13.43% | 11.59% | 0.80 | 1.16 | **-10.16%** | 1.15% | 1.15% | 1.63% | 1.88% | 2.41% |

### Key Financial Insights
- **Markowitz Concentration vs. Risk Parity**: Unconstrained Max Sharpe allocates 67.6% to Gold (`GLD`) in-sample and suffers the deepest out-of-sample drawdown (`-18.95%`) and 99% tail CVaR (`4.10%`).
- **True Risk Diversification**: Risk Parity equalizes marginal risk contributions to `16.7%` across all 6 assets, achieving the **shallowest maximum drawdown (`-10.16%`)** while maintaining solid `13.43%` CAGR.
- **Fat Tails in Daily Returns**: Across every strategy, 99% **Expected Shortfall (CVaR)** substantially exceeds 95% Gaussian VaR, illustrating why Basel III / FRM frameworks prioritize ES over normal-assumption VaR.

---

## 4. Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python 01_fetch_data.py          # Fetch 5Y adjusted ETF prices -> data/prices.csv
python 02_portfolio_optimizer.py # Run optimization, FRM metrics & OOS walk-forward
python 03_generate_report.py     # Generate output/portfolio_report.html & dashboard_preview.png
open output/portfolio_report.html
```
