#!/usr/bin/env python3
"""
Step 2: Quantitative Portfolio Optimization & FRM Risk Analytics Engine
-----------------------------------------------------------------------
Implements 4 institutional portfolio allocation models from first principles
using pure NumPy & SciPy (transparent, inspectable math — zero black boxes):
  1. Equal-Weight (1/N Benchmark)
  2. Global Minimum Variance Portfolio (GMVP)
  3. Maximum Sharpe Ratio Portfolio (Markowitz Tangency Portfolio)
  4. Risk Parity / Equal Risk Contribution (ERC — Bridgewater All Weather core)

Evaluates both:
  - Full-Sample Efficient Frontier, Monte Carlo Cloud (5,000 portfolios), and Risk Contributions
  - Walk-Forward Out-of-Sample Backtest (252d rolling lookback, quarterly rebalancing, 10bps cost)
    to eliminate look-ahead bias.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "prices.csv"
OUT_JSON = ROOT / "output" / "results.json"

TRADING_DAYS = 252
RF_ANNUAL = 0.04          # 4.0% annualized risk-free rate (US Treasury bill proxy)
TX_COST_BPS = 10.0        # 10 bps (0.10%) one-way transaction cost on rebalance turnover

ASSET_META = {
    "SPY": {"name": "US Large Cap (S&P 500)", "class": "Equities", "color": "#38bdf8"},
    "QQQ": {"name": "US Tech (Nasdaq-100)",   "class": "Equities", "color": "#818cf8"},
    "VGK": {"name": "European Equities",      "class": "Equities", "color": "#a78bfa"},
    "EEM": {"name": "Emerging Markets",       "class": "Equities", "color": "#f472b6"},
    "TLT": {"name": "US 20Y+ Treasuries",     "class": "Bonds",    "color": "#34d399"},
    "GLD": {"name": "Gold",                   "class": "Commodity","color": "#fbbf24"},
}


# =============================================================================
# 1. Core Financial Math Functions
# =============================================================================

def portfolio_stats(weights: np.ndarray, mu: np.ndarray, cov: np.ndarray) -> tuple[float, float, float]:
    """Return annualized (expected_return, volatility, sharpe_ratio)."""
    ret = float(weights @ mu)
    vol = float(np.sqrt(max(1e-12, weights @ cov @ weights)))
    sharpe = (ret - RF_ANNUAL) / vol
    return ret, vol, sharpe


def risk_contributions(weights: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """
    Compute fractional Risk Contribution (RC_i / sigma_p) of each asset:
      MRC_i = (Sigma @ w)_i / sigma_p
      RC_i  = w_i * MRC_i
      sum(RC_i) == sigma_p   (Euler's homogeneous function theorem!)
    """
    port_var = float(weights @ cov @ weights)
    if port_var <= 1e-12:
        return np.full(len(weights), 1.0 / len(weights))
    port_vol = np.sqrt(port_var)
    marginal_rc = (cov @ weights) / port_vol
    rc = weights * marginal_rc
    return rc / port_vol


# =============================================================================
# 2. Portfolio Optimizers (Long-Only: w_i >= 0, sum(w) = 1)
# =============================================================================

def solve_equal_weight(n: int) -> np.ndarray:
    return np.full(n, 1.0 / n)


def solve_min_variance(cov: np.ndarray) -> np.ndarray:
    n = cov.shape[0]
    w0 = np.full(n, 1.0 / n)
    bounds = [(0.0, 1.0)] * n
    cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    res = minimize(lambda w: float(w @ cov @ w), w0, method="SLSQP", bounds=bounds, constraints=cons, options={"ftol": 1e-12})
    w = np.clip(res.x, 0.0, 1.0)
    return w / w.sum()


def solve_max_sharpe(mu: np.ndarray, cov: np.ndarray, max_weight: float = 1.0) -> np.ndarray:
    n = len(mu)
    w0 = np.full(n, 1.0 / n)
    bounds = [(0.0, max_weight)] * n
    cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

    def neg_sharpe(w):
        ret, vol, sr = portfolio_stats(w, mu, cov)
        return -sr

    res = minimize(neg_sharpe, w0, method="SLSQP", bounds=bounds, constraints=cons, options={"ftol": 1e-12})
    w = np.clip(res.x, 0.0, 1.0)
    return w / w.sum()


def solve_risk_parity(cov: np.ndarray) -> np.ndarray:
    """
    Equal Risk Contribution (ERC / Risk Parity):
    Find weights w such that every asset contributes exactly 1/N of portfolio volatility.
    """
    n = cov.shape[0]
    target = np.full(n, 1.0 / n)
    w0 = (1.0 / np.sqrt(np.diag(cov)))
    w0 = w0 / w0.sum()
    bounds = [(1e-4, 1.0)] * n
    cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

    def obj(w):
        rc_pct = risk_contributions(w, cov)
        return float(np.sum((rc_pct - target) ** 2))

    res = minimize(obj, w0, method="SLSQP", bounds=bounds, constraints=cons, options={"ftol": 1e-14, "maxiter": 500})
    w = np.clip(res.x, 0.0, 1.0)
    return w / w.sum()


def compute_efficient_frontier(mu: np.ndarray, cov: np.ndarray, n_points: int = 45) -> list[dict]:
    """Trace the upper Markowitz Efficient Frontier from GMVP return to max single-asset return."""
    n = len(mu)
    w_gmvp = solve_min_variance(cov)
    r_min, _, _ = portfolio_stats(w_gmvp, mu, cov)
    r_max = float(np.max(mu)) * 0.995
    targets = np.linspace(r_min, r_max, n_points)
    bounds = [(0.0, 1.0)] * n

    frontier = []
    w_prev = w_gmvp
    for tr in targets:
        cons = [
            {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            {"type": "eq", "fun": lambda w, t=tr: float(w @ mu) - t},
        ]
        res = minimize(lambda w: float(w @ cov @ w), w_prev, method="SLSQP", bounds=bounds, constraints=cons, options={"ftol": 1e-11})
        if res.success:
            w_prev = res.x
            r, v, s = portfolio_stats(res.x, mu, cov)
            frontier.append({"ret": round(r, 6), "vol": round(v, 6), "sharpe": round(s, 4)})
    return frontier


# =============================================================================
# 3. FRM Risk & Performance Metrics Suite
# =============================================================================

def compute_frm_metrics(daily_returns: pd.Series) -> dict:
    """Calculate comprehensive institutional & FRM Part 1/2 risk-return statistics."""
    r = daily_returns.dropna().values
    n = len(r)
    nav = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(nav)
    drawdowns = nav / peak - 1.0

    total_ret = float(nav[-1] - 1.0)
    cagr = float(nav[-1] ** (TRADING_DAYS / n) - 1.0)
    ann_vol = float(np.std(r, ddof=1) * np.sqrt(TRADING_DAYS))
    mean_ann = float(np.mean(r) * TRADING_DAYS)
    sharpe = (mean_ann - RF_ANNUAL) / ann_vol if ann_vol > 0 else 0.0

    # Downside deviation for Sortino Ratio (MAR = daily risk-free rate)
    rf_daily = RF_ANNUAL / TRADING_DAYS
    downside = np.minimum(0.0, r - rf_daily)
    downside_vol = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(TRADING_DAYS))
    sortino = (mean_ann - RF_ANNUAL) / downside_vol if downside_vol > 0 else 0.0

    max_dd = float(np.min(drawdowns))
    calmar = cagr / abs(max_dd) if max_dd < 0 else 0.0

    # Value at Risk (VaR) & Expected Shortfall (CVaR) expressed as POSITIVE daily loss %
    hist_var_95 = float(-np.percentile(r, 5))
    hist_var_99 = float(-np.percentile(r, 1))
    cvar_95 = float(-np.mean(r[r <= -hist_var_95]))
    cvar_99 = float(-np.mean(r[r <= -hist_var_99]))

    # Parametric (Gaussian) VaR for comparison — highlights fat-tail risk when Hist > Param!
    mu_d = float(np.mean(r))
    sig_d = float(np.std(r, ddof=1))
    param_var_95 = float(-(mu_d + norm.ppf(0.05) * sig_d))
    param_var_99 = float(-(mu_d + norm.ppf(0.01) * sig_d))

    return {
        "total_return": round(total_ret, 6),
        "cagr": round(cagr, 6),
        "ann_vol": round(ann_vol, 6),
        "sharpe": round(sharpe, 4),
        "sortino": round(sortino, 4),
        "max_drawdown": round(max_dd, 6),
        "calmar": round(calmar, 4),
        "hist_var_95": round(hist_var_95, 6),
        "param_var_95": round(param_var_95, 6),
        "cvar_95": round(cvar_95, 6),
        "hist_var_99": round(hist_var_99, 6),
        "param_var_99": round(param_var_99, 6),
        "cvar_99": round(cvar_99, 6),
        "win_rate": round(float(np.mean(r > 0)), 4),
    }


# =============================================================================
# 4. Walk-Forward Out-of-Sample Backtest (Zero Look-Ahead Bias!)
# =============================================================================

def run_walk_forward(returns: pd.DataFrame, lookback: int = 252, rebal_freq: int = 63) -> dict:
    """
    Quarterly rebalanced out-of-sample backtest:
    At each rebalance date t, estimate mu & cov STRICTLY using past [t-lookback : t] data,
    solve weights, deduct 10bps transaction cost on turnover, and hold for next 63 trading days.
    """
    n_assets = returns.shape[1]
    dates = returns.index[lookback:]
    strategies = ["Equal Weight (1/N)", "Min Variance (GMVP)", "Max Sharpe (Tangency)", "Risk Parity (ERC)"]
    daily_rets = {s: [] for s in strategies}
    cur_weights = {s: solve_equal_weight(n_assets) for s in strategies}
    turnovers = {s: [] for s in strategies}

    arr = returns.values
    for idx in range(lookback, len(returns)):
        step = idx - lookback
        if step % rebal_freq == 0:
            hist = arr[idx - lookback : idx]
            mu_est = np.mean(hist, axis=0) * TRADING_DAYS
            cov_est = np.cov(hist, rowvar=False) * TRADING_DAYS
            # Mild Ledoit-style diagonal shrinkage (10%) stabilizes covariance estimation out-of-sample
            cov_shrunk = 0.90 * cov_est + 0.10 * np.diag(np.diag(cov_est))

            new_w = {
                "Equal Weight (1/N)": solve_equal_weight(n_assets),
                "Min Variance (GMVP)": solve_min_variance(cov_shrunk),
                # Cap max weight at 50% out-of-sample to prevent extreme single-asset corner bets
                "Max Sharpe (Tangency)": solve_max_sharpe(mu_est, cov_shrunk, max_weight=0.50),
                "Risk Parity (ERC)": solve_risk_parity(cov_shrunk),
            }
            for s in strategies:
                to = float(np.sum(np.abs(new_w[s] - cur_weights[s]))) if step > 0 else 0.0
                turnovers[s].append(to)
                cur_weights[s] = new_w[s]
        else:
            to_zero = True

        r_today = arr[idx]
        for s in strategies:
            gross = float(cur_weights[s] @ r_today)
            cost = (turnovers[s][-1] * (TX_COST_BPS / 10000.0)) if (step % rebal_freq == 0 and step > 0) else 0.0
            net = gross - cost
            daily_rets[s].append(net)
            # Drift weights naturally with market moves between rebalances
            drifted = cur_weights[s] * (1.0 + r_today)
            cur_weights[s] = drifted / np.sum(drifted)

    out = {"dates": [str(d.date()) for d in dates], "strategies": {}}
    for s in strategies:
        ser = pd.Series(daily_rets[s], index=dates)
        nav = (1.0 + ser).cumprod()
        dd = nav / nav.cummax() - 1.0
        # Subsample every 3rd day for snappy HTML chart rendering (~330 points) while keeping exact end point
        idxs = sorted(set(list(range(0, len(dates), 3)) + [len(dates) - 1]))
        out["strategies"][s] = {
            "metrics": compute_frm_metrics(ser),
            "avg_qtr_turnover": round(float(np.mean(turnovers[s][1:])) if len(turnovers[s]) > 1 else 0.0, 4),
            "nav_curve": [round(float(nav.iloc[i]), 5) for i in idxs],
            "dd_curve": [round(float(dd.iloc[i]), 5) for i in idxs],
        }
    idxs = sorted(set(list(range(0, len(dates), 3)) + [len(dates) - 1]))
    out["plot_dates"] = [str(dates[i].date()) for i in idxs]
    return out


# =============================================================================
# 5. Main Pipeline
# =============================================================================

def main():
    prices = pd.read_csv(DATA_FILE, index_col="Date", parse_dates=True)
    tickers = list(prices.columns)
    # Use simple daily returns for cross-sectional portfolio aggregation: R_p,t = sum(w_i * r_i,t)
    returns = prices.pct_change().dropna()

    mu = returns.mean().values * TRADING_DAYS
    cov = returns.cov().values * TRADING_DAYS
    corr = returns.corr()

    # Solve 4 full-sample reference portfolios
    w_map = {
        "Equal Weight (1/N)": solve_equal_weight(len(tickers)),
        "Min Variance (GMVP)": solve_min_variance(cov),
        "Max Sharpe (Tangency)": solve_max_sharpe(mu, cov),
        "Risk Parity (ERC)": solve_risk_parity(cov),
    }

    full_sample = {}
    for name, w in w_map.items():
        r_ann, v_ann, sr = portfolio_stats(w, mu, cov)
        rc = risk_contributions(w, cov)
        port_daily = pd.Series(returns.values @ w, index=returns.index)
        full_sample[name] = {
            "weights": {t: round(float(w[i]), 5) for i, t in enumerate(tickers)},
            "risk_contrib": {t: round(float(rc[i]), 5) for i, t in enumerate(tickers)},
            "expected_return": round(r_ann, 6),
            "volatility": round(v_ann, 6),
            "sharpe": round(sr, 4),
            "metrics": compute_frm_metrics(port_daily),
        }

    # Monte Carlo cloud: 3,500 random long-only portfolios (Dirichlet sampling)
    rng = np.random.default_rng(42)
    rand_w = rng.dirichlet(np.ones(len(tickers)), size=3500)
    mc_rets = rand_w @ mu
    mc_vols = np.sqrt(np.einsum("ij,jk,ik->i", rand_w, cov, rand_w))
    mc_sharpes = (mc_rets - RF_ANNUAL) / mc_vols
    # Store 800 well-distributed points for crisp SVG scatter
    mc_points = [
        {"ret": round(float(mc_rets[i]), 5), "vol": round(float(mc_vols[i]), 5), "sharpe": round(float(mc_sharpes[i]), 3)}
        for i in range(0, 3500, 4)
    ]

    frontier = compute_efficient_frontier(mu, cov, n_points=45)
    walk_forward = run_walk_forward(returns, lookback=252, rebal_freq=63)

    # Individual asset stats
    assets_info = []
    for i, t in enumerate(tickers):
        m = compute_frm_metrics(returns[t])
        assets_info.append({
            "ticker": t,
            "name": ASSET_META[t]["name"],
            "class": ASSET_META[t]["class"],
            "color": ASSET_META[t]["color"],
            "ann_return": round(float(mu[i]), 6),
            "ann_vol": round(float(np.sqrt(cov[i, i])), 6),
            "metrics": m,
        })

    payload = {
        "meta": {
            "start_date": str(prices.index[0].date()),
            "end_date": str(prices.index[-1].date()),
            "trading_days": len(returns),
            "rf_annual": RF_ANNUAL,
            "tx_cost_bps": TX_COST_BPS,
            "tickers": tickers,
        },
        "assets": assets_info,
        "correlation": [[round(float(corr.iloc[i, j]), 3) for j in range(len(tickers))] for i in range(len(tickers))],
        "full_sample": full_sample,
        "efficient_frontier": frontier,
        "monte_carlo": mc_points,
        "walk_forward": walk_forward,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Print executive console table
    print(f"\n=== Out-of-Sample Walk-Forward Backtest ({walk_forward['dates'][0]} -> {walk_forward['dates'][-1]}) ===")
    print(f"{'Strategy':<24} {'CAGR':>8} {'Vol':>8} {'Sharpe':>8} {'MaxDD':>9} {'VaR95':>8} {'CVaR95':>8} {'VaR99':>8}")
    print("-" * 89)
    for name, d in walk_forward["strategies"].items():
        m = d["metrics"]
        print(f"{name:<24} {m['cagr']:>7.2%} {m['ann_vol']:>7.2%} {m['sharpe']:>8.2f} {m['max_drawdown']:>8.2%} {m['hist_var_95']:>7.2%} {m['cvar_95']:>7.2%} {m['hist_var_99']:>7.2%}")

    print("\n=== Full-Sample Optimal Weights ===")
    header = f"{'Strategy':<24} " + " ".join(f"{t:>7}" for t in tickers)
    print(header)
    print("-" * len(header))
    for name, d in full_sample.items():
        w_str = " ".join(f"{d['weights'][t]:>6.1%}" for t in tickers)
        print(f"{name:<24} {w_str}")


if __name__ == "__main__":
    main()
