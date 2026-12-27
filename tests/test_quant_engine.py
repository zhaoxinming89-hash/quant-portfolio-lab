"""
Institutional Unit Test Suite for Quantitative Portfolio Optimization & FRM Risk Engine (V2.0)
----------------------------------------------------------------------------------------------
Verifies core mathematical invariants, numerical stability, and anti-look-ahead guarantees:
  1. Long-only full-investment constraints (sum(w)=1, w>=0) across all 6 optimizers
  2. Euler's homogeneous function theorem: sum(RC_i) == 1.0 and Risk Parity equalization
  3. Hierarchical Risk Parity (HRP) inverse-variance behavior & invariance to asset ordering
  4. Black-Litterman exact Bayesian neutrality: when views Q == P @ Pi, posterior == prior
  5. FRM coherent tail risk ordering: CVaR_99 >= VaR_99 >= VaR_95 and CVaR_95 >= VaR_95
  6. Kupiec POF & Christoffersen VaR backtest edge cases + Basel III Traffic Light thresholds
  7. Anti-look-ahead invariance in walk-forward engine (perturbing future returns never alters past weights)
"""

import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location("optimizer", ROOT / "02_portfolio_optimizer.py")
opt = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(opt)


@pytest.fixture(scope="module")
def market_data():
    prices = pd.read_csv(ROOT / "data" / "prices.csv", index_col="Date", parse_dates=True)
    returns = prices.pct_change().dropna()
    mu = returns.mean().values * opt.TRADING_DAYS
    cov = returns.cov().values * opt.TRADING_DAYS
    w_mkt = np.array([opt.ASSET_META[t]["mkt_weight"] for t in prices.columns], dtype=float)
    w_mkt /= w_mkt.sum()
    return prices, returns, mu, cov, w_mkt


def test_all_six_optimizers_constraints(market_data):
    _, _, mu, cov, w_mkt = market_data
    n = len(mu)
    P = np.zeros((1, n))
    P[0, 1] = 1.0
    P[0, 3] = -1.0
    Q = np.array([0.025])

    w_bl, _ = opt.solve_black_litterman(cov, w_mkt, P, Q)
    candidates = [
        opt.solve_equal_weight(n),
        opt.solve_min_variance(cov),
        opt.solve_max_sharpe(mu, cov),
        opt.solve_risk_parity(cov),
        opt.solve_hrp(cov),
        w_bl,
    ]
    for w in candidates:
        assert w.shape == (n,)
        assert np.isclose(np.sum(w), 1.0, atol=1e-6)
        assert np.all(w >= -1e-9)
        assert np.all(np.isfinite(w))


def test_euler_risk_parity_equalization(market_data):
    _, _, _, cov, _ = market_data
    w_rp = opt.solve_risk_parity(cov)
    rc = opt.risk_contributions(w_rp, cov)
    # Euler's theorem: fractional risk contributions sum to 1.0
    assert np.isclose(np.sum(rc), 1.0, atol=1e-8)
    # Risk Parity: every asset contributes 1/N of portfolio volatility
    expected = np.full(len(w_rp), 1.0 / len(w_rp))
    assert np.allclose(rc, expected, atol=1e-3)


def test_gmvp_has_minimum_variance(market_data):
    _, _, mu, cov, _ = market_data
    w_gmvp = opt.solve_min_variance(cov)
    v_gmvp = float(w_gmvp @ cov @ w_gmvp)
    for w_other in [opt.solve_equal_weight(len(mu)), opt.solve_risk_parity(cov), opt.solve_hrp(cov)]:
        assert v_gmvp <= float(w_other @ cov @ w_other) + 1e-10


def test_hrp_permutation_invariance(market_data):
    _, _, _, cov, _ = market_data
    w_orig = opt.solve_hrp(cov)
    perm = [5, 2, 0, 4, 1, 3]
    cov_perm = cov[np.ix_(perm, perm)]
    w_perm = opt.solve_hrp(cov_perm)
    # Reordering input columns should recover the exact same asset weights after un-permuting
    unperm = np.zeros_like(w_perm)
    for i, p in enumerate(perm):
        unperm[p] = w_perm[i]
    assert np.allclose(w_orig, unperm, atol=1e-6)


def test_black_litterman_equilibrium_neutrality(market_data):
    _, _, _, cov, w_mkt = market_data
    pi = opt.BL_RISK_AVERSION * (cov @ w_mkt)
    P = np.array([
        [0.0, 1.0, 0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, -1.0, 1.0],
    ])
    # Views exactly matching market equilibrium implied returns must leave posterior unchanged
    Q_neutral = P @ pi
    pi_out, mu_post, _ = opt.black_litterman_posterior(cov, w_mkt, P, Q_neutral)
    assert np.allclose(pi_out, pi, atol=1e-10)
    assert np.allclose(mu_post, pi, atol=1e-8)


def test_frm_coherent_tail_risk_ordering(market_data):
    _, returns, _, cov, _ = market_data
    w_hrp = opt.solve_hrp(cov)
    port_r = pd.Series(returns.values @ w_hrp, index=returns.index)
    m = opt.compute_frm_metrics(port_r)
    assert m["cvar_95"] >= m["hist_var_95"] - 1e-8
    assert m["cvar_99"] >= m["hist_var_99"] - 1e-8
    assert m["hist_var_99"] >= m["hist_var_95"] - 1e-8
    assert m["cvar_99"] >= m["cvar_95"] - 1e-8
    assert -1.0 < m["max_drawdown"] <= 0.0


def test_kupiec_and_basel_traffic_light():
    # Exact nominal rate (10 / 1000 for 99% VaR) -> LR == 0, p == 1.0, PASS
    res_exact = opt.kupiec_pof_test(exceptions=10, n_obs=1000, alpha=0.01)
    assert np.isclose(res_exact["lr_pof"], 0.0, atol=1e-8)
    assert np.isclose(res_exact["p_value"], 1.0, atol=1e-8)
    assert res_exact["pass_5pct"] is True

    # Extreme under-estimation (35 / 1000 for 99% VaR) -> REJECT
    res_fail = opt.kupiec_pof_test(exceptions=35, n_obs=1000, alpha=0.01)
    assert res_fail["p_value"] < 0.001
    assert res_fail["pass_5pct"] is False

    # Zero exceptions edge case must not produce NaN/Inf
    res_zero = opt.kupiec_pof_test(exceptions=0, n_obs=250, alpha=0.01)
    assert np.isfinite(res_zero["lr_pof"]) and 0.0 <= res_zero["p_value"] <= 1.0

    # Basel III zones
    assert opt.basel_traffic_light(4)["zone"] == "GREEN"
    assert opt.basel_traffic_light(5)["zone"] == "YELLOW"
    assert opt.basel_traffic_light(9)["zone"] == "YELLOW"
    assert opt.basel_traffic_light(10)["zone"] == "RED"


def test_walk_forward_strict_no_lookahead(market_data):
    _, returns, _, _, w_mkt = market_data
    sub = returns.iloc[:400].copy()
    wf_orig, _ = opt.run_walk_forward(sub, w_mkt=w_mkt, lookback=252, rebal_freq=63)

    # Perturb the final 20 days massively; earlier rebalance weights MUST remain bit-for-bit identical
    sub_mod = sub.copy()
    sub_mod.iloc[-20:] = sub_mod.iloc[-20:] * 3.0 - 0.05
    wf_mod, _ = opt.run_walk_forward(sub_mod, w_mkt=w_mkt, lookback=252, rebal_freq=63)

    for s in opt.STRATEGIES:
        assert wf_orig["strategies"][s]["weight_history"][0] == wf_mod["strategies"][s]["weight_history"][0]
        assert wf_orig["strategies"][s]["weight_history"][1] == wf_mod["strategies"][s]["weight_history"][1]
