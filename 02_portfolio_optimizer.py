#!/usr/bin/env python3
"""
Step 2 (V2.0): Institutional Quantitative Portfolio Optimization & FRM Risk Analytics Engine
--------------------------------------------------------------------------------------------
Implements 6 institutional portfolio allocation models from first principles using pure
NumPy & SciPy (transparent, inspectable math — zero black-box wrappers):
  1. Equal Weight (1/N Benchmark)
  2. Global Minimum Variance Portfolio (GMVP)
  3. Maximum Sharpe Ratio Portfolio (Markowitz Tangency Portfolio)
  4. Risk Parity / Equal Risk Contribution (ERC — Euler decomposition)
  5. Hierarchical Risk Parity (HRP — Marcos López de Prado, 2016)
  6. Black-Litterman Bayesian Equilibrium Model (Black & Litterman, 1992; He & Litterman, 1999)

Institutional FRM Part 1/2 Risk Laboratory:
  - Anti-Look-Ahead Quarterly Walk-Forward Backtest (252d rolling window, 10bps turnover cost)
  - Causal Basel III / Kupiec POF & Christoffersen Independence VaR Backtesting (Traffic Light)
  - 10,000-Path Correlated Multivariate Student-t (Fat-Tail) vs. Gaussian Monte Carlo (1Y)
  - Historical Crisis Stress-Test Replay (2022–2026 regimes) & Hypothetical Factor Shocks
  - Dynamic 60-Day Rolling Volatility & Stock-Bond / Stock-Gold Correlation Regimes
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.optimize import minimize
from scipy.spatial.distance import squareform
from scipy.stats import chi2, norm, t as student_t

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "prices.csv"
OUT_JSON = ROOT / "output" / "results.json"

TRADING_DAYS = 252
RF_ANNUAL = 0.04          # 4.0% annualized risk-free rate (US Treasury bill proxy)
TX_COST_BPS = 10.0        # 10 bps (0.10%) one-way transaction cost on rebalance turnover
BL_RISK_AVERSION = 2.5    # Standard institutional market risk aversion (He & Litterman, 1999)
BL_TAU = 0.05             # Scaling factor for uncertainty in prior equilibrium returns

ASSET_META = {
    "SPY": {"name": "US Large Cap (S&P 500)", "class": "Equities",  "color": "#38bdf8", "mkt_weight": 0.35},
    "QQQ": {"name": "US Tech (Nasdaq-100)",   "class": "Equities",  "color": "#818cf8", "mkt_weight": 0.15},
    "VGK": {"name": "European Equities",      "class": "Equities",  "color": "#a78bfa", "mkt_weight": 0.15},
    "EEM": {"name": "Emerging Markets",       "class": "Equities",  "color": "#f472b6", "mkt_weight": 0.10},
    "TLT": {"name": "US 20Y+ Treasuries",     "class": "Bonds",     "color": "#34d399", "mkt_weight": 0.18},
    "GLD": {"name": "Gold",                   "class": "Commodity", "color": "#fbbf24", "mkt_weight": 0.07},
}

STRATEGIES = [
    "Equal Weight (1/N)",
    "Min Variance (GMVP)",
    "Max Sharpe (Tangency)",
    "Risk Parity (ERC)",
    "Hierarchical Risk Parity (HRP)",
    "Black-Litterman (BL)",
]

# Full-sample strategic macro views for Black-Litterman illustration
# Each tuple: (label, P_dict, Q_annual_excess, confidence_scale)
BL_FULL_SAMPLE_VIEWS = [
    ("US Tech (QQQ) outperforms Emerging Markets (EEM) by +2.5% p.a.", {"QQQ": 1.0, "EEM": -1.0}, 0.025, 0.75),
    ("Gold (GLD) outperforms US 20Y+ Treasuries (TLT) by +3.0% p.a.",  {"GLD": 1.0, "TLT": -1.0}, 0.030, 0.75),
    ("US Large Cap (SPY) delivers +6.0% annualized excess return",     {"SPY": 1.0},              0.060, 0.65),
]

HISTORICAL_STRESS_EPISODES = [
    {
        "id": "fed_2022",
        "name": "2022 Fed Aggressive Rate-Hike Crash",
        "name_zh": "2022 美联储暴力加息股债双杀",
        "start": "2022-01-03",
        "end": "2022-10-12",
        "regime": "Equities & Long Bonds fell simultaneously (60/40 breakdown)",
        "regime_zh": "美股与美债罕见同步暴跌，传统 60/40 组合失效",
    },
    {
        "id": "yield_2023",
        "name": "2023 US 10Y 5% Yield Surge",
        "name_zh": "2023 美债十年期收益率破 5% 冲击",
        "start": "2023-07-31",
        "end": "2023-10-27",
        "regime": "Duration selloff hammered TLT (-15%); Gold hedged positively",
        "regime_zh": "久期资产大幅抛售，黄金逆势提供正收益对冲",
    },
    {
        "id": "yen_2024",
        "name": "2024 Yen Carry-Trade Liquidity Unwind",
        "name_zh": "2024 日元套息交易平仓流动性冲击",
        "start": "2024-07-16",
        "end": "2024-08-05",
        "regime": "Abrupt risk-off equity flush; US Treasuries rallied +5.3%",
        "regime_zh": "风险资产短线急跌，美债重现避险属性逆势大涨",
    },
    {
        "id": "tariff_2025",
        "name": "2025 Tariff & Macro Growth Shock",
        "name_zh": "2025 关税与宏观增长冲击",
        "start": "2025-02-19",
        "end": "2025-04-08",
        "regime": "Sharp -18.8% S&P 500 drawdown cushioned by Gold & Bonds",
        "regime_zh": "标普 500 急撤 18.8%，黄金与国债共同缓冲尾部损失",
    },
    {
        "id": "q4_2026",
        "name": "2026 Q4 Equity & Gold Simultaneous Pullback",
        "name_zh": "2026 Q4 股金共振回调",
        "start": "2026-10-06",
        "end": "2026-12-15",
        "regime": "Both SPY (-11.6%) & GLD (-11.3%) fell; TLT surged +7.4%",
        "regime_zh": "美股与黄金双双回撤逾 11%，长端美债逆势上涨 +7.4%",
    },
]

HYPOTHETICAL_SHOCKS = [
    {
        "id": "stagflation",
        "name": "Stagflation Shock (High CPI + Slowdown)",
        "name_zh": "滞胀冲击（高通胀 + 增长失速）",
        "shocks": {"SPY": -0.20, "QQQ": -0.26, "VGK": -0.18, "EEM": -0.22, "TLT": -0.12, "GLD": 0.15},
    },
    {
        "id": "liquidity_crunch",
        "name": "Global Liquidity & Credit Crunch",
        "name_zh": "全球流动性危机（股跌债涨）",
        "shocks": {"SPY": -0.25, "QQQ": -0.30, "VGK": -0.24, "EEM": -0.28, "TLT": 0.10, "GLD": 0.05},
    },
    {
        "id": "tech_unwind",
        "name": "US Tech / AI Valuation Unwind",
        "name_zh": "美国科技股估值回调",
        "shocks": {"SPY": -0.16, "QQQ": -0.30, "VGK": -0.08, "EEM": -0.10, "TLT": 0.08, "GLD": 0.06},
    },
]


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
      sum(RC_i) == sigma_p   (Euler's homogeneous function theorem)
    """
    port_var = float(weights @ cov @ weights)
    if port_var <= 1e-12:
        return np.full(len(weights), 1.0 / len(weights))
    port_vol = np.sqrt(port_var)
    marginal_rc = (cov @ weights) / port_vol
    rc = weights * marginal_rc
    return rc / port_vol


def cov_to_corr(cov: np.ndarray) -> np.ndarray:
    """Convert a covariance matrix cleanly to a valid correlation matrix."""
    std = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    corr = cov / np.outer(std, std)
    corr = np.clip(0.5 * (corr + corr.T), -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    return corr


# =============================================================================
# 2. Six Institutional Portfolio Optimizers (Long-Only: w_i >= 0, sum(w) = 1)
# =============================================================================

def solve_equal_weight(n: int) -> np.ndarray:
    return np.full(n, 1.0 / n)


def solve_min_variance(cov: np.ndarray) -> np.ndarray:
    n = cov.shape[0]
    w0 = np.full(n, 1.0 / n)
    bounds = [(0.0, 1.0)] * n
    cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    res = minimize(
        lambda w: float(w @ cov @ w),
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=cons,
        options={"ftol": 1e-12},
    )
    w = np.clip(res.x, 0.0, 1.0)
    return w / w.sum()


def solve_max_sharpe(mu: np.ndarray, cov: np.ndarray, max_weight: float = 1.0) -> np.ndarray:
    n = len(mu)
    w0 = np.full(n, 1.0 / n)
    bounds = [(0.0, max_weight)] * n
    cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

    def neg_sharpe(w):
        _, _, sr = portfolio_stats(w, mu, cov)
        return -sr

    res = minimize(
        neg_sharpe,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=cons,
        options={"ftol": 1e-12},
    )
    w = np.clip(res.x, 0.0, 1.0)
    return w / w.sum()


def solve_risk_parity(cov: np.ndarray) -> np.ndarray:
    """
    Equal Risk Contribution (ERC / Risk Parity):
    Find weights w such that every asset contributes exactly 1/N of portfolio volatility.
    """
    n = cov.shape[0]
    target = np.full(n, 1.0 / n)
    w0 = 1.0 / np.sqrt(np.maximum(np.diag(cov), 1e-12))
    w0 = w0 / w0.sum()
    bounds = [(1e-4, 1.0)] * n
    cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

    def obj(w):
        rc_pct = risk_contributions(w, cov)
        return float(np.sum((rc_pct - target) ** 2))

    res = minimize(
        obj,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=cons,
        options={"ftol": 1e-14, "maxiter": 500},
    )
    w = np.clip(res.x, 0.0, 1.0)
    return w / w.sum()


def _hrp_cluster_var(cov: np.ndarray, items: list[int]) -> float:
    """Compute inverse-variance portfolio variance for a cluster subset."""
    sub_cov = cov[np.ix_(items, items)]
    ivp = 1.0 / np.maximum(np.diag(sub_cov), 1e-12)
    ivp = ivp / ivp.sum()
    return float(ivp @ sub_cov @ ivp)


def solve_hrp(cov: np.ndarray, corr: np.ndarray | None = None, return_meta: bool = False):
    """
    Hierarchical Risk Parity (Marcos López de Prado, 2016):
      1. Tree Clustering: distance d_ij = sqrt(0.5 * (1 - rho_ij)) with Ward linkage
      2. Quasi-Diagonalization: reorder covariance along hierarchical leaf ordering
      3. Recursive Bisection: allocate inversely to sub-cluster variance (zero matrix inversion!)
    """
    n = cov.shape[0]
    if corr is None:
        corr = cov_to_corr(cov)
    dist = np.sqrt(np.maximum(0.0, 0.5 * (1.0 - corr)))
    dist = 0.5 * (dist + dist.T)
    np.fill_diagonal(dist, 0.0)

    condensed = squareform(dist, checks=False)
    link = linkage(condensed, method="ward")
    sort_ix = [int(i) for i in leaves_list(link)]

    w = np.ones(n, dtype=float)
    clusters = [sort_ix]
    while clusters:
        next_clusters = []
        for cluster in clusters:
            if len(cluster) <= 1:
                continue
            split = len(cluster) // 2
            left = cluster[:split]
            right = cluster[split:]
            v_left = _hrp_cluster_var(cov, left)
            v_right = _hrp_cluster_var(cov, right)
            alpha = 1.0 - v_left / max(1e-12, v_left + v_right)
            w[left] *= alpha
            w[right] *= (1.0 - alpha)
            if len(left) > 1:
                next_clusters.append(left)
            if len(right) > 1:
                next_clusters.append(right)
        clusters = next_clusters

    w = np.clip(w, 0.0, 1.0)
    w = w / w.sum()
    if return_meta:
        return w, {"leaf_order": sort_ix, "linkage": [[round(float(x), 4) for x in row] for row in link]}
    return w


def black_litterman_posterior(
    cov: np.ndarray,
    w_mkt: np.ndarray,
    P: np.ndarray,
    Q: np.ndarray,
    tau: float = BL_TAU,
    delta: float = BL_RISK_AVERSION,
    omega: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact Black-Litterman Bayesian Posterior (He & Litterman, 1999):
      Pi        = delta * Sigma @ w_mkt                           (Market-implied equilibrium excess returns)
      M^-1      = [(tau * Sigma)^-1 + P^T @ Omega^-1 @ P]^-1      (Posterior estimation covariance)
      mu_BL_exc = M^-1 @ [(tau * Sigma)^-1 @ Pi + P^T @ Omega^-1 @ Q]
      Sigma_BL  = Sigma + M^-1
    """
    n = cov.shape[0]
    pi = delta * (cov @ w_mkt)
    tau_cov = tau * cov + 1e-10 * np.eye(n)

    if P.size == 0 or len(Q) == 0:
        return pi, pi.copy(), cov + tau_cov

    if omega is None:
        # He-Litterman proportional view uncertainty: diag(P (tau Sigma) P^T)
        diag_val = np.maximum(np.diag(P @ tau_cov @ P.T), 1e-8)
        omega = np.diag(diag_val)

    tau_cov_inv = np.linalg.inv(tau_cov)
    omega_inv = np.linalg.inv(omega + 1e-10 * np.eye(omega.shape[0]))

    precision = tau_cov_inv + P.T @ omega_inv @ P
    post_err_cov = np.linalg.inv(precision)
    mu_bl_excess = post_err_cov @ (tau_cov_inv @ pi + P.T @ omega_inv @ Q)
    cov_bl = cov + post_err_cov
    return pi, mu_bl_excess, cov_bl


def solve_black_litterman(
    cov: np.ndarray,
    w_mkt: np.ndarray,
    P: np.ndarray,
    Q: np.ndarray,
    tau: float = BL_TAU,
    delta: float = BL_RISK_AVERSION,
    omega: np.ndarray | None = None,
    max_weight: float = 0.45,
) -> tuple[np.ndarray, dict]:
    """Solve long-only mean-variance utility maximization under Black-Litterman posterior."""
    pi, mu_bl_exc, cov_bl = black_litterman_posterior(cov, w_mkt, P, Q, tau=tau, delta=delta, omega=omega)
    n = len(w_mkt)
    w0 = w_mkt.copy()
    bounds = [(0.0, max_weight)] * n
    cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

    def neg_utility(w):
        return float(0.5 * delta * (w @ cov_bl @ w) - (w @ mu_bl_exc))

    res = minimize(
        neg_utility,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=cons,
        options={"ftol": 1e-12},
    )
    w = np.clip(res.x, 0.0, 1.0)
    w = w / w.sum()
    info = {
        "prior_excess": pi,
        "posterior_excess": mu_bl_exc,
        "prior_total": pi + RF_ANNUAL,
        "posterior_total": mu_bl_exc + RF_ANNUAL,
    }
    return w, info


def build_causal_bl_views(hist_returns: np.ndarray, cov: np.ndarray, tau: float = BL_TAU) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate strictly causal systematic momentum views from trailing returns [t-lookback : t]:
    Uses 12M-skip-1M risk-adjusted momentum to pick top vs bottom pairs with conservative view tilt.
    """
    n_obs, n_assets = hist_returns.shape
    mom_slice = hist_returns[:-21] if n_obs > 63 else hist_returns
    ann_ret = np.mean(mom_slice, axis=0) * TRADING_DAYS
    ann_vol = np.maximum(np.std(mom_slice, axis=0, ddof=1) * np.sqrt(TRADING_DAYS), 1e-6)
    score = (ann_ret - RF_ANNUAL) / ann_vol
    order = np.argsort(score)  # ascending: order[0] worst, order[-1] best

    P = np.zeros((2, n_assets), dtype=float)
    Q = np.zeros(2, dtype=float)

    # View 1: strongest risk-adjusted momentum vs weakest
    P[0, order[-1]] = 1.0
    P[0, order[0]] = -1.0
    spread1 = float(score[order[-1]] - score[order[0]])
    Q[0] = float(np.clip(0.015 + 0.012 * spread1, 0.010, 0.045))

    # View 2: 2nd strongest vs 2nd weakest
    P[1, order[-2]] = 1.0
    P[1, order[1]] = -1.0
    spread2 = float(score[order[-2]] - score[order[1]])
    Q[1] = float(np.clip(0.010 + 0.008 * spread2, 0.005, 0.030))

    # Proportional view uncertainty scaled by 0.65 moderate confidence
    tau_cov = tau * cov
    omega_diag = np.maximum(np.diag(P @ tau_cov @ P.T), 1e-8) / 0.65
    omega = np.diag(omega_diag)
    return P, Q, omega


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
        res = minimize(
            lambda w: float(w @ cov @ w),
            w_prev,
            method="SLSQP",
            bounds=bounds,
            constraints=cons,
            options={"ftol": 1e-11},
        )
        if res.success:
            w_prev = res.x
            r, v, s = portfolio_stats(res.x, mu, cov)
            frontier.append({"ret": round(r, 6), "vol": round(v, 6), "sharpe": round(s, 4)})
    return frontier


# =============================================================================
# 3. FRM Risk Metrics, Kupiec POF & Christoffersen VaR Backtesting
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

    rf_daily = RF_ANNUAL / TRADING_DAYS
    downside = np.minimum(0.0, r - rf_daily)
    downside_vol = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(TRADING_DAYS))
    sortino = (mean_ann - RF_ANNUAL) / downside_vol if downside_vol > 0 else 0.0

    max_dd = float(np.min(drawdowns))
    calmar = cagr / abs(max_dd) if max_dd < 0 else 0.0

    # Value at Risk (VaR) & Expected Shortfall (CVaR) expressed as POSITIVE daily loss %
    hist_var_95 = float(-np.percentile(r, 5))
    hist_var_99 = float(-np.percentile(r, 1))
    tail_95 = r[r <= -hist_var_95]
    tail_99 = r[r <= -hist_var_99]
    cvar_95 = float(-np.mean(tail_95)) if len(tail_95) > 0 else hist_var_95
    cvar_99 = float(-np.mean(tail_99)) if len(tail_99) > 0 else hist_var_99

    mu_d = float(np.mean(r))
    sig_d = float(np.std(r, ddof=1))
    param_var_95 = float(-(mu_d + norm.ppf(0.05) * sig_d))
    param_var_99 = float(-(mu_d + norm.ppf(0.01) * sig_d))

    # Skewness & Excess Kurtosis (higher-moment FRM fat-tail diagnostics)
    z = (r - mu_d) / max(sig_d, 1e-12)
    skew = float(np.mean(z ** 3))
    ex_kurt = float(np.mean(z ** 4) - 3.0)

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
        "skewness": round(skew, 3),
        "excess_kurtosis": round(ex_kurt, 3),
        "win_rate": round(float(np.mean(r > 0)), 4),
    }


def _safe_xlogx(k: int, prob: float) -> float:
    if k == 0:
        return 0.0
    return float(k * np.log(max(prob, 1e-15)))


def kupiec_pof_test(exceptions: int, n_obs: int, alpha: float) -> dict:
    """
    Kupiec (1995) Proportion of Failures (POF) Likelihood Ratio Test:
      H0: true exceedance rate == alpha (e.g. 0.05 for 95% VaR, 0.01 for 99% VaR)
      LR_POF = -2 * [ll(alpha) - ll(p_hat)] ~ Chi^2(df=1)
    """
    p_hat = exceptions / max(1, n_obs)
    ll_null = _safe_xlogx(n_obs - exceptions, 1.0 - alpha) + _safe_xlogx(exceptions, alpha)
    ll_alt = _safe_xlogx(n_obs - exceptions, 1.0 - p_hat) + _safe_xlogx(exceptions, p_hat)
    lr_pof = float(max(0.0, -2.0 * (ll_null - ll_alt)))
    p_val = float(chi2.sf(lr_pof, df=1))
    return {
        "n_obs": int(n_obs),
        "exceptions": int(exceptions),
        "expected": round(n_obs * alpha, 2),
        "rate": round(p_hat, 5),
        "lr_pof": round(lr_pof, 4),
        "p_value": round(p_val, 4),
        "pass_5pct": bool(p_val >= 0.05),
    }


def christoffersen_ind_test(breaches: np.ndarray) -> dict:
    """
    Christoffersen (1998) Independence Test for VaR Breach Clustering:
      Checks whether consecutive VaR exceptions are serially independent (LR_ind ~ Chi^2(1)).
    """
    b = np.asarray(breaches, dtype=int)
    if len(b) < 2:
        return {"lr_ind": 0.0, "p_value": 1.0, "pass_5pct": True}
    b0, b1 = b[:-1], b[1:]
    n00 = int(np.sum((b0 == 0) & (b1 == 0)))
    n01 = int(np.sum((b0 == 0) & (b1 == 1)))
    n10 = int(np.sum((b0 == 1) & (b1 == 0)))
    n11 = int(np.sum((b0 == 1) & (b1 == 1)))

    n0 = n00 + n01
    n1 = n10 + n11
    n_tot = n0 + n1
    if n0 == 0 or n1 == 0 or (n01 + n11) == 0 or (n00 + n10) == 0:
        return {"lr_ind": 0.0, "p_value": 1.0, "pass_5pct": True}

    pi = (n01 + n11) / n_tot
    pi0 = n01 / n0
    pi1 = n11 / n1

    ll_ind = _safe_xlogx(n00 + n10, 1.0 - pi) + _safe_xlogx(n01 + n11, pi)
    ll_dep = (
        _safe_xlogx(n00, 1.0 - pi0) + _safe_xlogx(n01, pi0)
        + _safe_xlogx(n10, 1.0 - pi1) + _safe_xlogx(n11, pi1)
    )
    lr_ind = float(max(0.0, -2.0 * (ll_ind - ll_dep)))
    p_val = float(chi2.sf(lr_ind, df=1))
    return {"lr_ind": round(lr_ind, 4), "p_value": round(p_val, 4), "pass_5pct": bool(p_val >= 0.05)}


def basel_traffic_light(exc_250: int) -> dict:
    """Basel III Internal Models Approach 99% VaR Traffic Light Classification (250-day window)."""
    if exc_250 <= 4:
        return {"zone": "GREEN", "multiplier": 3.00, "exceptions_250d": int(exc_250)}
    if exc_250 <= 9:
        sched = {5: 3.40, 6: 3.50, 7: 3.65, 8: 3.75, 9: 3.85}
        return {"zone": "YELLOW", "multiplier": sched[exc_250], "exceptions_250d": int(exc_250)}
    return {"zone": "RED", "multiplier": 4.00, "exceptions_250d": int(exc_250)}


# =============================================================================
# 4. Walk-Forward Out-of-Sample Backtest + Causal VaR Backtesting
# =============================================================================

def run_walk_forward(
    returns: pd.DataFrame,
    w_mkt: np.ndarray,
    lookback: int = 252,
    rebal_freq: int = 63,
) -> tuple[dict, dict]:
    """
    Strictly anti-look-ahead quarterly rebalanced walk-forward backtest across all 6 strategies.
    Simultaneously executes daily causal Historical & Parametric VaR backtesting (Basel III).
    """
    tickers = list(returns.columns)
    n_assets = len(tickers)
    dates = returns.index[lookback:]
    arr = returns.values

    daily_rets = {s: [] for s in STRATEGIES}
    cur_weights = {s: solve_equal_weight(n_assets) for s in STRATEGIES}
    turnovers = {s: [] for s in STRATEGIES}
    rebal_dates = []
    weight_history = {s: [] for s in STRATEGIES}

    # Causal VaR backtest trackers
    var_series = {
        s: {"hist95": [], "param95": [], "hist99": [], "param99": []}
        for s in STRATEGIES
    }

    for idx in range(lookback, len(returns)):
        step = idx - lookback
        hist = arr[idx - lookback : idx]

        if step % rebal_freq == 0:
            mu_est = np.mean(hist, axis=0) * TRADING_DAYS
            cov_est = np.cov(hist, rowvar=False) * TRADING_DAYS
            # 10% diagonal shrinkage stabilizes out-of-sample covariance estimation
            cov_shrunk = 0.90 * cov_est + 0.10 * np.diag(np.diag(cov_est))

            P_c, Q_c, Omega_c = build_causal_bl_views(hist, cov_shrunk, tau=BL_TAU)
            w_bl, _ = solve_black_litterman(
                cov_shrunk, w_mkt, P_c, Q_c, tau=BL_TAU, delta=BL_RISK_AVERSION, omega=Omega_c, max_weight=0.45
            )

            new_w = {
                "Equal Weight (1/N)": solve_equal_weight(n_assets),
                "Min Variance (GMVP)": solve_min_variance(cov_shrunk),
                "Max Sharpe (Tangency)": solve_max_sharpe(mu_est, cov_shrunk, max_weight=0.50),
                "Risk Parity (ERC)": solve_risk_parity(cov_shrunk),
                "Hierarchical Risk Parity (HRP)": solve_hrp(cov_shrunk),
                "Black-Litterman (BL)": w_bl,
            }
            rebal_dates.append(str(returns.index[idx].date()))
            for s in STRATEGIES:
                to = float(np.sum(np.abs(new_w[s] - cur_weights[s]))) if step > 0 else 0.0
                turnovers[s].append(to)
                cur_weights[s] = new_w[s]
                weight_history[s].append([round(float(x), 4) for x in new_w[s]])

        # Pre-market causal 1-day VaR forecast using current weights applied to trailing 252d asset returns
        r_today = arr[idx]
        for s in STRATEGIES:
            w_pre = cur_weights[s]
            hyp_hist = hist @ w_pre
            h95 = float(-np.percentile(hyp_hist, 5))
            h99 = float(-np.percentile(hyp_hist, 1))
            m_h = float(np.mean(hyp_hist))
            s_h = float(np.std(hyp_hist, ddof=1))
            p95 = float(-(m_h + norm.ppf(0.05) * s_h))
            p99 = float(-(m_h + norm.ppf(0.01) * s_h))
            var_series[s]["hist95"].append(h95)
            var_series[s]["hist99"].append(h99)
            var_series[s]["param95"].append(p95)
            var_series[s]["param99"].append(p99)

            gross = float(w_pre @ r_today)
            cost = (turnovers[s][-1] * (TX_COST_BPS / 10000.0)) if (step % rebal_freq == 0 and step > 0) else 0.0
            net = gross - cost
            daily_rets[s].append(net)

            # Natural daily weight drift between quarterly rebalances
            drifted = w_pre * (1.0 + r_today)
            cur_weights[s] = drifted / np.sum(drifted)

    idxs = sorted(set(list(range(0, len(dates), 3)) + [len(dates) - 1]))
    wf_out = {
        "dates": [str(d.date()) for d in dates],
        "plot_dates": [str(dates[i].date()) for i in idxs],
        "rebal_dates": rebal_dates,
        "strategies": {},
    }

    var_backtest = {
        "window_start": str(dates[0].date()),
        "window_end": str(dates[-1].date()),
        "total_oos_days": len(dates),
        "strategies": {},
        "chart_series": {},
    }

    for s in STRATEGIES:
        ser = pd.Series(daily_rets[s], index=dates)
        nav = (1.0 + ser).cumprod()
        dd = nav / nav.cummax() - 1.0
        wf_out["strategies"][s] = {
            "metrics": compute_frm_metrics(ser),
            "avg_qtr_turnover": round(float(np.mean(turnovers[s][1:])) if len(turnovers[s]) > 1 else 0.0, 4),
            "nav_curve": [round(float(nav.iloc[i]), 5) for i in idxs],
            "dd_curve": [round(float(dd.iloc[i]), 5) for i in idxs],
            "weight_history": weight_history[s],
        }

        # Causal VaR backtest evaluation
        r_arr = np.asarray(daily_rets[s], dtype=float)
        h95 = np.asarray(var_series[s]["hist95"])
        p95 = np.asarray(var_series[s]["param95"])
        h99 = np.asarray(var_series[s]["hist99"])
        p99 = np.asarray(var_series[s]["param99"])

        br_h95 = (r_arr < -h95).astype(int)
        br_p95 = (r_arr < -p95).astype(int)
        br_h99 = (r_arr < -h99).astype(int)
        br_p99 = (r_arr < -p99).astype(int)

        kup_h95 = kupiec_pof_test(int(br_h95.sum()), len(r_arr), 0.05)
        kup_p95 = kupiec_pof_test(int(br_p95.sum()), len(r_arr), 0.05)
        kup_h99 = kupiec_pof_test(int(br_h99.sum()), len(r_arr), 0.01)
        kup_p99 = kupiec_pof_test(int(br_p99.sum()), len(r_arr), 0.01)

        ind_h99 = christoffersen_ind_test(br_h99)
        lr_cc = round(kup_h99["lr_pof"] + ind_h99["lr_ind"], 4)
        p_cc = round(float(chi2.sf(lr_cc, df=2)), 4)

        recent_250_h99 = int(br_h99[-250:].sum())
        recent_250_p99 = int(br_p99[-250:].sum())

        var_backtest["strategies"][s] = {
            "hist_95": kup_h95,
            "param_95": kup_p95,
            "hist_99": {**kup_h99, "lr_ind": ind_h99["lr_ind"], "lr_cc": lr_cc, "p_cc": p_cc},
            "param_99": kup_p99,
            "basel_hist_99": basel_traffic_light(recent_250_h99),
            "basel_param_99": basel_traffic_light(recent_250_p99),
        }

        # Chart data: keep every 2nd day + ALL 99% breach dates for exact visual fidelity
        breach_idx = set(np.where((br_h99 == 1) | (br_p99 == 1))[0].tolist())
        c_idx = sorted(set(list(range(0, len(dates), 2)) + list(breach_idx) + [len(dates) - 1]))
        var_backtest["chart_series"][s] = {
            "dates": [str(dates[i].date()) for i in c_idx],
            "ret": [round(float(r_arr[i]), 5) for i in c_idx],
            "neg_h99": [round(float(-h99[i]), 5) for i in c_idx],
            "neg_p99": [round(float(-p99[i]), 5) for i in c_idx],
            "breach_h99": [int(br_h99[i]) for i in c_idx],
            "breach_p99": [int(br_p99[i]) for i in c_idx],
        }

    return wf_out, var_backtest


# =============================================================================
# 5. 10,000-Path Correlated Multivariate Student-t vs. Gaussian Monte Carlo
# =============================================================================

def run_monte_carlo_sim(
    returns: pd.DataFrame,
    weights_map: dict[str, np.ndarray],
    n_sims: int = 10000,
    horizon: int = 252,
    seed: int = 2026,
) -> dict:
    """
    Correlated 1-year (252d) Monte Carlo path simulation comparing:
      - Multivariate Student-t (fat-tailed, variance-matched to empirical Sigma_d)
      - Multivariate Gaussian (normal baseline with identical mean & covariance)
    """
    mu_d = returns.mean().values
    cov_d = returns.cov().values
    n_assets = len(mu_d)

    # Estimate multivariate fat-tail degrees of freedom nu via MLE on equal-weight standardized returns
    ew_r = returns.mean(axis=1).values
    df_fit, _, _ = student_t.fit(ew_r)
    nu = float(np.clip(df_fit, 4.5, 25.0))

    # Variance-matched Cholesky factors: Cov(Z * L_t^T / sqrt(W)) == cov_d
    chol_norm = np.linalg.cholesky(cov_d + 1e-12 * np.eye(n_assets))
    chol_t = np.linalg.cholesky(cov_d * ((nu - 2.0) / nu) + 1e-12 * np.eye(n_assets))

    # Sample in 5 chunks of 2,000 paths to keep peak RAM < 30 MB
    rng = np.random.default_rng(seed)
    chunk_size = 2000
    n_chunks = n_sims // chunk_size

    milestones = sorted(set(list(range(0, horizon + 1, 10)) + [horizon]))
    W_mat = np.vstack([weights_map[s] for s in STRATEGIES])  # (6, N)

    t_paths = {s: [] for s in STRATEGIES}
    g_paths = {s: [] for s in STRATEGIES}

    for _ in range(n_chunks):
        Z = rng.standard_normal((chunk_size, horizon, n_assets))
        # Multivariate Gaussian daily asset returns
        r_g = mu_d + np.einsum("ijk,lk->ijl", Z, chol_norm)
        r_g = np.clip(r_g, -0.95, 3.0)

        # Multivariate Student-t (shared chi-square scale factor captures simultaneous cross-asset tail spikes!)
        chi_scale = rng.chisquare(nu, size=(chunk_size, horizon, 1)) / nu
        r_t = mu_d + np.einsum("ijk,lk->ijl", Z, chol_t) / np.sqrt(chi_scale)
        r_t = np.clip(r_t, -0.95, 3.0)

        # Portfolio returns: (chunk, horizon, 6)
        pr_g = np.einsum("ijk,sk->ijs", r_g, W_mat)
        pr_t = np.einsum("ijk,sk->ijs", r_t, W_mat)

        # Wealth paths starting at $1.00
        nav_g = np.concatenate([np.ones((chunk_size, 1, len(STRATEGIES))), np.cumprod(1.0 + pr_g, axis=1)], axis=1)
        nav_t = np.concatenate([np.ones((chunk_size, 1, len(STRATEGIES))), np.cumprod(1.0 + pr_t, axis=1)], axis=1)

        for si, s in enumerate(STRATEGIES):
            g_paths[s].append(nav_g[:, milestones, si])
            t_paths[s].append(nav_t[:, milestones, si])

    out = {
        "n_sims": n_sims,
        "horizon_days": horizon,
        "student_t_df": round(nu, 2),
        "milestone_days": milestones,
        "strategies": {},
    }

    for s in STRATEGIES:
        arr_t = np.vstack(t_paths[s])  # (n_sims, len(milestones))
        arr_g = np.vstack(g_paths[s])

        def summarize(mat: np.ndarray) -> dict:
            term = mat[:, -1]
            loss_1y = 1.0 - term  # positive loss if wealth < 1
            var95 = float(np.percentile(loss_1y, 95))
            var99 = float(np.percentile(loss_1y, 99))
            cvar95 = float(np.mean(loss_1y[loss_1y >= var95]))
            cvar99 = float(np.mean(loss_1y[loss_1y >= var99]))
            # Basel III 10-day market risk horizon (milestones[1] == Day 10)
            loss_10d = 1.0 - mat[:, 1]
            var99_10d = float(np.percentile(loss_10d, 99))
            cvar99_10d = float(np.mean(loss_10d[loss_10d >= var99_10d]))
            pcts = np.percentile(mat, [5, 25, 50, 75, 95], axis=0)
            return {
                "p5": [round(float(x), 4) for x in pcts[0]],
                "p25": [round(float(x), 4) for x in pcts[1]],
                "p50": [round(float(x), 4) for x in pcts[2]],
                "p75": [round(float(x), 4) for x in pcts[3]],
                "p95": [round(float(x), 4) for x in pcts[4]],
                "median_wealth": round(float(np.median(term)), 4),
                "mean_wealth": round(float(np.mean(term)), 4),
                "prob_loss": round(float(np.mean(term < 1.0)), 4),
                "var_95_1y": round(var95, 4),
                "cvar_95_1y": round(cvar95, 4),
                "var_99_1y": round(var99, 4),
                "cvar_99_1y": round(cvar99, 4),
                "var_99_10d": round(var99_10d, 4),
                "cvar_99_10d": round(cvar99_10d, 4),
            }

        out["strategies"][s] = {
            "student_t": summarize(arr_t),
            "gaussian": summarize(arr_g),
        }

    return out


# =============================================================================
# 6. Historical Crisis Stress-Tests & Dynamic Correlation Regimes
# =============================================================================

def run_stress_tests(returns: pd.DataFrame, weights_map: dict[str, np.ndarray]) -> dict:
    """Evaluate all 6 models across real historical market drawdowns + hypothetical FRM factor shocks."""
    tickers = list(returns.columns)
    historical_out = []

    for ep in HISTORICAL_STRESS_EPISODES:
        sub = returns.loc[ep["start"] : ep["end"]]
        if len(sub) < 5:
            continue
        spy_cum = float((1.0 + sub["SPY"]).prod() - 1.0)
        tlt_cum = float((1.0 + sub["TLT"]).prod() - 1.0)
        gld_cum = float((1.0 + sub["GLD"]).prod() - 1.0)
        strat_res = {}
        for s in STRATEGIES:
            w = weights_map[s]
            pr = pd.Series(sub.values @ w, index=sub.index)
            nav = (1.0 + pr).cumprod()
            cum_ret = float(nav.iloc[-1] - 1.0)
            mdd = float((nav / nav.cummax() - 1.0).min())
            strat_res[s] = {"cum_return": round(cum_ret, 5), "max_drawdown": round(mdd, 5)}

        historical_out.append({
            **ep,
            "trading_days": len(sub),
            "spy_return": round(spy_cum, 5),
            "tlt_return": round(tlt_cum, 5),
            "gld_return": round(gld_cum, 5),
            "strategies": strat_res,
        })

    hypothetical_out = []
    for sh in HYPOTHETICAL_SHOCKS:
        shock_vec = np.array([sh["shocks"][t] for t in tickers], dtype=float)
        strat_impact = {s: round(float(weights_map[s] @ shock_vec), 5) for s in STRATEGIES}
        hypothetical_out.append({
            "id": sh["id"],
            "name": sh["name"],
            "name_zh": sh["name_zh"],
            "asset_shocks": sh["shocks"],
            "strategies": strat_impact,
        })

    return {"historical": historical_out, "hypothetical": hypothetical_out}


def compute_dynamic_regimes(returns: pd.DataFrame, weights_map: dict[str, np.ndarray], window: int = 60) -> dict:
    """Compute 60-day rolling annualized volatility and cross-asset diversification correlations."""
    roll_corr_spy_tlt = returns["SPY"].rolling(window).corr(returns["TLT"]).dropna()
    roll_corr_spy_gld = returns["SPY"].rolling(window).corr(returns["GLD"]).dropna()

    spy_vol = returns["SPY"].rolling(window).std() * np.sqrt(TRADING_DAYS)
    rp_r = pd.Series(returns.values @ weights_map["Risk Parity (ERC)"], index=returns.index)
    hrp_r = pd.Series(returns.values @ weights_map["Hierarchical Risk Parity (HRP)"], index=returns.index)
    bl_r = pd.Series(returns.values @ weights_map["Black-Litterman (BL)"], index=returns.index)

    rp_vol = rp_r.rolling(window).std() * np.sqrt(TRADING_DAYS)
    hrp_vol = hrp_r.rolling(window).std() * np.sqrt(TRADING_DAYS)
    bl_vol = bl_r.rolling(window).std() * np.sqrt(TRADING_DAYS)

    valid = roll_corr_spy_tlt.index
    idxs = sorted(set(list(range(0, len(valid), 5)) + [len(valid) - 1]))
    dates_sub = [str(valid[i].date()) for i in idxs]

    return {
        "window_days": window,
        "dates": dates_sub,
        "corr_spy_tlt": [round(float(roll_corr_spy_tlt.iloc[i]), 3) for i in idxs],
        "corr_spy_gld": [round(float(roll_corr_spy_gld.iloc[i]), 3) for i in idxs],
        "vol_spy": [round(float(spy_vol.loc[valid[i]]), 4) for i in idxs],
        "vol_rp": [round(float(rp_vol.loc[valid[i]]), 4) for i in idxs],
        "vol_hrp": [round(float(hrp_vol.loc[valid[i]]), 4) for i in idxs],
        "vol_bl": [round(float(bl_vol.loc[valid[i]]), 4) for i in idxs],
    }


# =============================================================================
# 7. Main Pipeline
# =============================================================================

def main():
    prices = pd.read_csv(DATA_FILE, index_col="Date", parse_dates=True)
    tickers = list(prices.columns)
    returns = prices.pct_change().dropna()

    mu = returns.mean().values * TRADING_DAYS
    cov = returns.cov().values * TRADING_DAYS
    corr = returns.corr()
    w_mkt = np.array([ASSET_META[t]["mkt_weight"] for t in tickers], dtype=float)
    w_mkt = w_mkt / w_mkt.sum()

    # Construct full-sample Black-Litterman view matrices (P, Q, Omega)
    n_views = len(BL_FULL_SAMPLE_VIEWS)
    P_full = np.zeros((n_views, len(tickers)), dtype=float)
    Q_full = np.zeros(n_views, dtype=float)
    conf_scales = np.zeros(n_views, dtype=float)
    bl_views_meta = []
    for vi, (label, p_dict, q_val, conf) in enumerate(BL_FULL_SAMPLE_VIEWS):
        for tk, coeff in p_dict.items():
            P_full[vi, tickers.index(tk)] = coeff
        Q_full[vi] = q_val
        conf_scales[vi] = conf
        bl_views_meta.append({"label": label, "q_annual": q_val, "confidence": conf})

    omega_full = np.diag(np.maximum(np.diag(P_full @ (BL_TAU * cov) @ P_full.T), 1e-8) / conf_scales)
    w_hrp, hrp_meta = solve_hrp(cov, corr=corr.values, return_meta=True)
    w_bl, bl_info = solve_black_litterman(
        cov, w_mkt, P_full, Q_full, tau=BL_TAU, delta=BL_RISK_AVERSION, omega=omega_full, max_weight=0.45
    )

    w_map = {
        "Equal Weight (1/N)": solve_equal_weight(len(tickers)),
        "Min Variance (GMVP)": solve_min_variance(cov),
        "Max Sharpe (Tangency)": solve_max_sharpe(mu, cov),
        "Risk Parity (ERC)": solve_risk_parity(cov),
        "Hierarchical Risk Parity (HRP)": w_hrp,
        "Black-Litterman (BL)": w_bl,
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

    # Monte Carlo Frontier Cloud: 3,500 random long-only portfolios
    rng = np.random.default_rng(42)
    rand_w = rng.dirichlet(np.ones(len(tickers)), size=3500)
    mc_rets = rand_w @ mu
    mc_vols = np.sqrt(np.einsum("ij,jk,ik->i", rand_w, cov, rand_w))
    mc_sharpes = (mc_rets - RF_ANNUAL) / mc_vols
    mc_points = [
        {"ret": round(float(mc_rets[i]), 5), "vol": round(float(mc_vols[i]), 5), "sharpe": round(float(mc_sharpes[i]), 3)}
        for i in range(0, 3500, 4)
    ]

    frontier = compute_efficient_frontier(mu, cov, n_points=45)
    walk_forward, var_backtest = run_walk_forward(returns, w_mkt=w_mkt, lookback=252, rebal_freq=63)
    mc_sim = run_monte_carlo_sim(returns, w_map, n_sims=10000, horizon=252, seed=2026)
    stress_tests = run_stress_tests(returns, w_map)
    dynamic_regimes = compute_dynamic_regimes(returns, w_map, window=60)

    assets_info = []
    for i, t in enumerate(tickers):
        m = compute_frm_metrics(returns[t])
        assets_info.append({
            "ticker": t,
            "name": ASSET_META[t]["name"],
            "class": ASSET_META[t]["class"],
            "color": ASSET_META[t]["color"],
            "mkt_weight": round(float(w_mkt[i]), 4),
            "ann_return": round(float(mu[i]), 6),
            "ann_vol": round(float(np.sqrt(cov[i, i])), 6),
            "metrics": m,
        })

    bl_detail = {
        "risk_aversion": BL_RISK_AVERSION,
        "tau": BL_TAU,
        "views": bl_views_meta,
        "assets": [
            {
                "ticker": t,
                "mkt_weight": round(float(w_mkt[i]), 4),
                "prior_total": round(float(bl_info["prior_total"][i]), 5),
                "posterior_total": round(float(bl_info["posterior_total"][i]), 5),
                "shift_bps": round(float((bl_info["posterior_total"][i] - bl_info["prior_total"][i]) * 10000.0), 1),
                "bl_weight": round(float(w_bl[i]), 5),
            }
            for i, t in enumerate(tickers)
        ],
    }

    # Compact daily returns matrix (~65 KB) for exact client-side Live Portfolio Sandbox VaR/CVaR
    sandbox_data = {
        "tickers": tickers,
        "mu_ann": [round(float(x), 6) for x in mu],
        "cov_ann": [[round(float(cov[i, j]), 6) for j in range(len(tickers))] for i in range(len(tickers))],
        "daily_returns": [[round(float(v), 5) for v in row] for row in returns.values],
    }

    payload = {
        "version": "2.0",
        "meta": {
            "start_date": str(prices.index[0].date()),
            "end_date": str(prices.index[-1].date()),
            "trading_days": len(returns),
            "rf_annual": RF_ANNUAL,
            "tx_cost_bps": TX_COST_BPS,
            "tickers": tickers,
            "strategies": STRATEGIES,
        },
        "assets": assets_info,
        "correlation": [[round(float(corr.iloc[i, j]), 3) for j in range(len(tickers))] for i in range(len(tickers))],
        "full_sample": full_sample,
        "hrp_tree": {
            "leaf_order_tickers": [tickers[i] for i in hrp_meta["leaf_order"]],
            "linkage": hrp_meta["linkage"],
        },
        "black_litterman": bl_detail,
        "efficient_frontier": frontier,
        "monte_carlo": mc_points,
        "walk_forward": walk_forward,
        "var_backtest": var_backtest,
        "mc_simulation": mc_sim,
        "stress_tests": stress_tests,
        "dynamic_regimes": dynamic_regimes,
        "sandbox": sandbox_data,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")

    # Executive console summary
    print(f"\n=== V2.0 Out-of-Sample Walk-Forward Backtest ({walk_forward['dates'][0]} -> {walk_forward['dates'][-1]}) ===")
    print(f"{'Strategy':<32} {'CAGR':>7} {'Vol':>7} {'Sharpe':>7} {'Sortino':>8} {'MaxDD':>8} {'VaR95':>7} {'CVaR99':>7} {'QtrTO':>7}")
    print("-" * 102)
    for name in STRATEGIES:
        d = walk_forward["strategies"][name]
        m = d["metrics"]
        print(
            f"{name:<32} {m['cagr']:>6.2%} {m['ann_vol']:>6.2%} {m['sharpe']:>7.2f} "
            f"{m['sortino']:>8.2f} {m['max_drawdown']:>7.2%} {m['hist_var_95']:>6.2%} "
            f"{m['cvar_99']:>6.2%} {d['avg_qtr_turnover']:>6.1%}"
        )

    print(f"\n=== Causal Basel III / Kupiec 99% VaR Backtest ({var_backtest['total_oos_days']} OOS Days) ===")
    print(f"{'Strategy':<32} {'H99 Exc':>8} {'Kup p':>7} {'Basel250':>10} {'P99 Exc':>8} {'P99 p':>7}")
    print("-" * 78)
    for name in STRATEGIES:
        vb = var_backtest["strategies"][name]
        print(
            f"{name:<32} {vb['hist_99']['exceptions']:>8d} {vb['hist_99']['p_value']:>7.3f} "
            f"{vb['basel_hist_99']['zone'] + '(' + str(vb['basel_hist_99']['exceptions_250d']) + ')':>10} "
            f"{vb['param_99']['exceptions']:>8d} {vb['param_99']['p_value']:>7.3f}"
        )

    print(f"\n=== 10,000-Path 1Y Monte Carlo: Student-t (df={mc_sim['student_t_df']}) vs Gaussian ===")
    print(f"{'Strategy':<32} {'t-Med':>7} {'t-P(Loss)':>10} {'t-CVaR99':>9} {'g-CVaR99':>9} {'TailGap':>8}")
    print("-" * 80)
    for name in STRATEGIES:
        st = mc_sim["strategies"][name]["student_t"]
        sg = mc_sim["strategies"][name]["gaussian"]
        gap = st["cvar_99_1y"] - sg["cvar_99_1y"]
        print(
            f"{name:<32} ${st['median_wealth']:>5.2f} {st['prob_loss']:>9.1%} "
            f"{st['cvar_99_1y']:>8.2%} {sg['cvar_99_1y']:>8.2%} {gap:>+7.2%}"
        )


if __name__ == "__main__":
    main()
