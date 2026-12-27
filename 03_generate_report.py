#!/usr/bin/env python3
"""
Step 3: Generate Institutional-Grade Interactive HTML Tearsheet & GitHub README Preview Chart
---------------------------------------------------------------------------------------------
Produces:
  1. output/portfolio_report.html  — Self-contained Bloomberg/Quant dark terminal HTML report
  2. output/dashboard_preview.png  — High-DPI matplotlib 4-panel chart for GitHub README.md
"""

from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
IN_JSON = ROOT / "output" / "results.json"
OUT_HTML = ROOT / "output" / "portfolio_report.html"
OUT_PNG = ROOT / "output" / "dashboard_preview.png"

STRAT_COLORS = {
    "Equal Weight (1/N)":     "#94a3b8",
    "Min Variance (GMVP)":    "#34d399",
    "Max Sharpe (Tangency)":  "#f59e0b",
    "Risk Parity (ERC)":      "#38bdf8",
}


def build_matplotlib_preview(data: dict):
    """Render a crisp 2x2 publication-grade PNG summary for GitHub README embedding."""
    plt.rcParams.update({
        "figure.facecolor": "#0b1120",
        "axes.facecolor": "#111827",
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#cbd5e1",
        "xtick.color": "#94a3b8",
        "ytick.color": "#94a3b8",
        "text.color": "#f1f5f9",
        "grid.color": "#1e293b",
        "font.size": 10,
    })

    fig, axes = plt.subplots(2, 2, figsize=(14, 8.6), dpi=180)
    fig.suptitle(
        f"Global Multi-Asset Portfolio Optimization & FRM Risk Analytics ({data['meta']['start_date']} to {data['meta']['end_date']})",
        fontsize=14, fontweight="bold", y=0.97, color="#f8fafc"
    )

    # Panel 1: Markowitz Efficient Frontier + Monte Carlo Cloud
    ax = axes[0, 0]
    mc_v = [p["vol"] * 100 for p in data["monte_carlo"]]
    mc_r = [p["ret"] * 100 for p in data["monte_carlo"]]
    mc_s = [p["sharpe"] for p in data["monte_carlo"]]
    sc = ax.scatter(mc_v, mc_r, c=mc_s, cmap="viridis", s=12, alpha=0.55, edgecolors="none")
    ef_v = [p["vol"] * 100 for p in data["efficient_frontier"]]
    ef_r = [p["ret"] * 100 for p in data["efficient_frontier"]]
    ax.plot(ef_v, ef_r, color="#38bdf8", lw=2.3, label="Efficient Frontier")
    for sname, sd in data["full_sample"].items():
        ax.scatter(sd["volatility"] * 100, sd["expected_return"] * 100,
                   s=115, color=STRAT_COLORS[sname], edgecolors="#ffffff", linewidths=1.3, zorder=6, label=sname)
    ax.set_title("Markowitz Efficient Frontier & 3,500 Random Portfolios", fontweight="bold", pad=8)
    ax.set_xlabel("Annualized Volatility (%)")
    ax.set_ylabel("Annualized Return (%)")
    ax.grid(True, alpha=0.6)
    ax.legend(fontsize=7.8, loc="lower right", facecolor="#0f172a", edgecolor="#334155")

    # Panel 2: Out-of-Sample Walk-Forward Cumulative Growth of $1
    ax = axes[0, 1]
    wf = data["walk_forward"]
    x_idx = np.arange(len(wf["plot_dates"]))
    for sname, sd in wf["strategies"].items():
        lw = 2.4 if "Risk Parity" in sname or "Max Sharpe" in sname else 1.7
        ax.plot(x_idx, sd["nav_curve"], color=STRAT_COLORS[sname], lw=lw, label=f"{sname} (SR {sd['metrics']['sharpe']:.2f})")
    tick_pos = np.linspace(0, len(x_idx) - 1, 5, dtype=int)
    ax.set_xticks(tick_pos)
    ax.set_xticklabels([wf["plot_dates"][i][:7] for i in tick_pos])
    ax.set_title("Out-of-Sample Walk-Forward NAV ($1, Quarterly Rebal, 10bps)", fontweight="bold", pad=8)
    ax.set_ylabel("Portfolio NAV ($)")
    ax.grid(True, alpha=0.6)
    ax.legend(fontsize=8, loc="upper left", facecolor="#0f172a", edgecolor="#334155")

    # Panel 3: Risk Contribution Comparison (Equal Weight vs Risk Parity)
    ax = axes[1, 0]
    tickers = data["meta"]["tickers"]
    x = np.arange(len(tickers))
    w_bar = 0.26
    ew_rc = [data["full_sample"]["Equal Weight (1/N)"]["risk_contrib"][t] * 100 for t in tickers]
    ms_rc = [data["full_sample"]["Max Sharpe (Tangency)"]["risk_contrib"][t] * 100 for t in tickers]
    rp_rc = [data["full_sample"]["Risk Parity (ERC)"]["risk_contrib"][t] * 100 for t in tickers]
    ax.bar(x - w_bar, ew_rc, width=w_bar, color="#94a3b8", label="Equal Weight (1/N)")
    ax.bar(x,         ms_rc, width=w_bar, color="#f59e0b", label="Max Sharpe")
    ax.bar(x + w_bar, rp_rc, width=w_bar, color="#38bdf8", label="Risk Parity (ERC)")
    ax.axhline(100.0 / len(tickers), color="#38bdf8", ls="--", lw=1.1, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(tickers, fontweight="bold")
    ax.set_ylabel("Share of Portfolio Risk (%)")
    ax.set_title("Euler Risk Contribution Decomposition by Asset", fontweight="bold", pad=8)
    ax.grid(True, axis="y", alpha=0.6)
    ax.legend(fontsize=8, facecolor="#0f172a", edgecolor="#334155")

    # Panel 4: Out-of-Sample Underwater Drawdown Curves
    ax = axes[1, 1]
    for sname, sd in wf["strategies"].items():
        dd_pct = [v * 100 for v in sd["dd_curve"]]
        ax.plot(x_idx, dd_pct, color=STRAT_COLORS[sname], lw=1.8, label=f"{sname} (Max {sd['metrics']['max_drawdown']*100:.1f}%)")
        if "Risk Parity" in sname:
            ax.fill_between(x_idx, dd_pct, 0, color=STRAT_COLORS[sname], alpha=0.14)
    ax.set_xticks(tick_pos)
    ax.set_xticklabels([wf["plot_dates"][i][:7] for i in tick_pos])
    ax.set_title("Out-of-Sample Underwater Drawdown Profile (%)", fontweight="bold", pad=8)
    ax.set_ylabel("Drawdown (%)")
    ax.grid(True, alpha=0.6)
    ax.legend(fontsize=8, loc="lower left", facecolor="#0f172a", edgecolor="#334155")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_PNG, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved GitHub dashboard preview: {OUT_PNG}")


def build_html_report(data: dict):
    """Build a self-contained, interactive Bloomberg-style HTML tearsheet."""
    meta = data["meta"]
    wf = data["walk_forward"]
    tickers = meta["tickers"]

    # Find best out-of-sample Sharpe strategy for KPI highlight
    best_sr_name = max(wf["strategies"].items(), key=lambda kv: kv[1]["metrics"]["sharpe"])[0]
    best_m = wf["strategies"][best_sr_name]["metrics"]
    rp_m = wf["strategies"]["Risk Parity (ERC)"]["metrics"]
    gmvp_m = wf["strategies"]["Min Variance (GMVP)"]["metrics"]

    # Build FRM comparison table rows
    table_rows = []
    for name, d in wf["strategies"].items():
        m = d["metrics"]
        dot = f'<span class="dot" style="background:{STRAT_COLORS[name]}"></span>'
        badge = ' <span class="badge">TOP SHARPE</span>' if name == best_sr_name else ""
        table_rows.append(f"""
        <tr>
          <td class="left">{dot}<strong>{name}</strong>{badge}</td>
          <td class="pos">{m['cagr']*100:.2f}%</td>
          <td>{m['ann_vol']*100:.2f}%</td>
          <td class="accent">{m['sharpe']:.2f}</td>
          <td>{m['sortino']:.2f}</td>
          <td class="neg">{m['max_drawdown']*100:.2f}%</td>
          <td>{m['hist_var_95']*100:.2f}%</td>
          <td class="muted">{m['param_var_95']*100:.2f}%</td>
          <td class="warn">{m['cvar_95']*100:.2f}%</td>
          <td class="neg">{m['hist_var_99']*100:.2f}%</td>
          <td class="neg">{m['cvar_99']*100:.2f}%</td>
        </tr>""")

    # Build weights table rows
    weight_rows = []
    for name, d in data["full_sample"].items():
        dot = f'<span class="dot" style="background:{STRAT_COLORS[name]}"></span>'
        cells = "".join(
            f'<td><div class="wbar-wrap"><span>{d["weights"][t]*100:.1f}%</span>'
            f'<div class="wbar"><div style="width:{min(100, d["weights"][t]*100):.1f}%;background:{STRAT_COLORS[name]}"></div></div></div></td>'
            for t in tickers
        )
        weight_rows.append(f'<tr><td class="left">{dot}<strong>{name}</strong></td>{cells}</tr>')

    # Build correlation heatmap HTML
    corr = data["correlation"]
    corr_head = "<th></th>" + "".join(f"<th>{t}</th>" for t in tickers)
    corr_rows = []
    for i, t in enumerate(tickers):
        cells = []
        for j in range(len(tickers)):
            v = corr[i][j]
            if v >= 0:
                bg = f"rgba(56, 189, 248, {0.10 + 0.65 * v:.2f})"
            else:
                bg = f"rgba(244, 114, 182, {0.12 + 0.70 * abs(v):.2f})"
            cells.append(f'<td style="background:{bg}">{v:+.2f}</td>')
        corr_rows.append(f'<tr><th class="left">{t}</th>{"".join(cells)}</tr>')

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Quant Portfolio & FRM Risk Report — Xinming Zhao</title>
<style>
  :root {{
    --bg: #070d1a;
    --card: #0f172a;
    --card2: #131f38;
    --border: rgba(148, 163, 184, 0.16);
    --text: #f1f5f9;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --pos: #34d399;
    --neg: #fb7185;
    --warn: #fbbf24;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: radial-gradient(circle at 12% 0%, #13213d 0%, var(--bg) 52%);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Inter", sans-serif;
    line-height: 1.5;
    padding: 32px clamp(16px, 4vw, 48px) 64px;
  }}
  .wrap {{ max-width: 1320px; margin: 0 auto; }}
  header {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end;
    gap: 16px; border-bottom: 1px solid var(--border); padding-bottom: 20px; margin-bottom: 26px;
  }}
  .eyebrow {{
    font-size: 11px; letter-spacing: 0.24em; text-transform: uppercase;
    color: var(--accent); font-weight: 600; margin-bottom: 6px;
  }}
  h1 {{ font-size: clamp(24px, 3vw, 34px); font-weight: 700; letter-spacing: -0.02em; }}
  .sub {{ color: var(--muted); font-size: 14px; margin-top: 4px; }}
  .pill-row {{ display: flex; gap: 10px; flex-wrap: wrap; }}
  .pill {{
    background: rgba(56, 189, 248, 0.10); border: 1px solid rgba(56, 189, 248, 0.26);
    color: #bae6fd; padding: 6px 12px; border-radius: 999px; font-size: 12px; font-weight: 500;
  }}

  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 16px; margin-bottom: 24px;
  }}
  .kpi {{
    background: linear-gradient(180deg, var(--card2), var(--card));
    border: 1px solid var(--border); border-radius: 14px; padding: 18px 20px;
  }}
  .kpi-label {{ font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.08em; }}
  .kpi-val {{ font-size: 28px; font-weight: 700; margin: 6px 0 4px; letter-spacing: -0.02em; }}
  .kpi-note {{ font-size: 12px; color: var(--muted); }}

  .grid-2 {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(520px, 1fr));
    gap: 20px; margin-bottom: 22px;
  }}
  .card {{
    background: var(--card); border: 1px solid var(--border);
    border-radius: 16px; padding: 20px 22px; margin-bottom: 22px;
  }}
  .grid-2 .card {{ margin-bottom: 0; }}
  .card h2 {{ font-size: 16px; font-weight: 600; margin-bottom: 4px; }}
  .card .desc {{ font-size: 12.5px; color: var(--muted); margin-bottom: 14px; }}

  svg.chart {{ width: 100%; height: auto; display: block; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 14px; margin-top: 10px; font-size: 12px; color: #cbd5e1; }}
  .dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 7px; vertical-align: middle; }}

  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 11px 10px; text-align: right; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--muted); font-weight: 600; font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.05em; }}
  .left {{ text-align: left; }}
  .pos {{ color: var(--pos); font-weight: 600; }}
  .neg {{ color: var(--neg); font-weight: 600; }}
  .warn {{ color: var(--warn); font-weight: 600; }}
  .accent {{ color: var(--accent); font-weight: 700; }}
  .muted {{ color: var(--muted); }}
  .badge {{
    font-size: 10px; background: rgba(56, 189, 248, 0.16); color: #7dd3fc;
    border: 1px solid rgba(56, 189, 248, 0.35); border-radius: 999px; padding: 2px 7px; margin-left: 6px;
  }}
  .wbar-wrap {{ display: flex; flex-direction: column; align-items: flex-end; gap: 4px; }}
  .wbar {{ width: 76px; height: 5px; background: rgba(148, 163, 184, 0.16); border-radius: 999px; overflow: hidden; }}
  .wbar > div {{ height: 100%; border-radius: 999px; }}

  .corr-table th, .corr-table td {{ text-align: center; padding: 10px; font-variant-numeric: tabular-nums; font-weight: 600; }}
  .corr-table th.left {{ text-align: left; }}

  .formula-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 14px; }}
  .fbox {{
    background: rgba(15, 23, 42, 0.7); border: 1px solid var(--border);
    border-radius: 12px; padding: 14px 16px; font-size: 12.5px; color: #cbd5e1;
  }}
  .fbox h3 {{ font-size: 13px; color: #7dd3fc; margin-bottom: 6px; }}
  .fbox code {{
    display: block; background: rgba(2, 6, 23, 0.75); padding: 7px 10px;
    border-radius: 8px; margin: 6px 0; color: #e2e8f0; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px;
  }}
  #tooltip {{
    position: fixed; pointer-events: none; z-index: 99; opacity: 0;
    background: rgba(15, 23, 42, 0.95); border: 1px solid rgba(56, 189, 248, 0.45);
    padding: 8px 12px; border-radius: 10px; font-size: 12px; color: #f8fafc;
    box-shadow: 0 12px 30px rgba(0,0,0,0.45); transition: opacity 0.12s;
  }}
</style>
</head>
<body>
<div id="tooltip"></div>
<div class="wrap">
  <header>
    <div>
      <div class="eyebrow">Quantitative Portfolio &amp; FRM Risk Analytics Lab</div>
      <h1>Global Multi-Asset Allocation Tearsheet</h1>
      <div class="sub">Prepared by Xinming Zhao &middot; Real 5-Year Market Data ({meta['start_date']} &rarr; {meta['end_date']}, {meta['trading_days']} trading days)</div>
    </div>
    <div class="pill-row">
      <div class="pill">Universe: {", ".join(tickers)}</div>
      <div class="pill">Risk-Free Rate: {meta['rf_annual']*100:.1f}%</div>
      <div class="pill">OOS Walk-Forward &middot; 10 bps Cost</div>
    </div>
  </header>

  <section class="kpi-grid">
    <div class="kpi">
      <div class="kpi-label">Best OOS Sharpe Strategy</div>
      <div class="kpi-val" style="color:var(--accent)">{best_m['sharpe']:.2f}</div>
      <div class="kpi-note">{best_sr_name} &middot; CAGR {best_m['cagr']*100:.2f}%</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Risk Parity (ERC) OOS CAGR</div>
      <div class="kpi-val" style="color:var(--pos)">{rp_m['cagr']*100:.2f}%</div>
      <div class="kpi-note">Vol {rp_m['ann_vol']*100:.2f}% &middot; MaxDD {rp_m['max_drawdown']*100:.2f}%</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Risk Parity Daily 95% VaR / CVaR</div>
      <div class="kpi-val" style="color:var(--warn)">{rp_m['hist_var_95']*100:.2f}% / {rp_m['cvar_95']*100:.2f}%</div>
      <div class="kpi-note">99% Tail CVaR: {rp_m['cvar_99']*100:.2f}% daily</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Lowest Volatility (GMVP)</div>
      <div class="kpi-val" style="color:#a78bfa">{gmvp_m['ann_vol']*100:.2f}%</div>
      <div class="kpi-note">OOS MaxDD {gmvp_m['max_drawdown']*100:.2f}% &middot; Sharpe {gmvp_m['sharpe']:.2f}</div>
    </div>
  </section>

  <div class="grid-2">
    <div class="card">
      <h2>1. Markowitz Efficient Frontier &amp; Monte Carlo Cloud</h2>
      <div class="desc">3,500 random long-only portfolios vs. exact SLSQP Efficient Frontier and 4 optimal models (hover points to inspect).</div>
      <svg id="svg-ef" class="chart" viewBox="0 0 600 350"></svg>
      <div class="legend" id="legend-ef"></div>
    </div>
    <div class="card">
      <h2>2. Out-of-Sample Walk-Forward Equity Curves ($1 Invested)</h2>
      <div class="desc">Zero look-ahead bias: 252-day trailing covariance shrinkage + quarterly rebalancing with 10 bps transaction cost ({wf['dates'][0]} &rarr; {wf['dates'][-1]}).</div>
      <svg id="svg-nav" class="chart" viewBox="0 0 600 350"></svg>
      <div class="legend" id="legend-nav"></div>
    </div>
  </div>

  <div class="card">
    <h2>3. FRM Risk &amp; Performance Attribution Table (Out-of-Sample)</h2>
    <div class="desc">Compares Historical vs. Parametric (Gaussian) VaR to expose fat-tail risk, alongside Expected Shortfall (CVaR), Sortino, and Max Drawdown.</div>
    <div style="overflow-x:auto">
      <table>
        <thead>
          <tr>
            <th class="left">Strategy</th>
            <th>CAGR</th><th>Ann. Vol</th><th>Sharpe</th><th>Sortino</th><th>Max DD</th>
            <th>Hist VaR 95%</th><th>Norm VaR 95%</th><th>CVaR 95%</th><th>Hist VaR 99%</th><th>CVaR 99%</th>
          </tr>
        </thead>
        <tbody>{"".join(table_rows)}</tbody>
      </table>
    </div>
  </div>

  <div class="grid-2">
    <div class="card">
      <h2>4. Out-of-Sample Underwater Drawdown Curves</h2>
      <div class="desc">Peak-to-trough percentage declines over the walk-forward evaluation window.</div>
      <svg id="svg-dd" class="chart" viewBox="0 0 600 310"></svg>
    </div>
    <div class="card">
      <h2>5. Cross-Asset Return Correlation Matrix</h2>
      <div class="desc">Low/negative correlation between Equities, US Long Treasuries (TLT), and Gold (GLD) drives diversification benefit.</div>
      <table class="corr-table">
        <thead><tr>{corr_head}</tr></thead>
        <tbody>{"".join(corr_rows)}</tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <h2>6. Optimal Portfolio Weights &amp; Euler Risk Contribution</h2>
    <div class="desc">Notice how Equal-Weight (1/N) lets high-volatility equities dominate risk, while Risk Parity equalizes risk at exactly {100/len(tickers):.1f}% per asset.</div>
    <div style="overflow-x:auto; margin-bottom:18px;">
      <table>
        <thead>
          <tr><th class="left">Strategy (Full-Sample Weights)</th>{"".join(f"<th>{t}</th>" for t in tickers)}</tr>
        </thead>
        <tbody>{"".join(weight_rows)}</tbody>
      </table>
    </div>
    <svg id="svg-rc" class="chart" viewBox="0 0 1100 250"></svg>
  </div>

  <div class="card">
    <h2>7. Core Financial Engineering &amp; FRM Methodology Notes</h2>
    <div class="formula-grid">
      <div class="fbox">
        <h3>Portfolio Mean &amp; Variance</h3>
        <code>R_p = w^T * mu  |  sigma_p = sqrt(w^T * Sigma * w)</code>
        Simple daily returns ensure exact linear cross-sectional aggregation across assets. Covariance is annualized by 252 trading days.
      </div>
      <div class="fbox">
        <h3>Euler Risk Parity (ERC)</h3>
        <code>RC_i = w_i * (Sigma * w)_i / sigma_p</code>
        Minimizes sum((RC_i / sigma_p - 1/N)^2) so every asset class carries identical marginal risk budget instead of equal capital weight.
      </div>
      <div class="fbox">
        <h3>VaR vs. Expected Shortfall (CVaR)</h3>
        <code>CVaR_alpha = -E[R_p | R_p &lt;= -VaR_alpha]</code>
        Unlike VaR, CVaR is a coherent risk measure (satisfies sub-additivity) and captures tail severity beyond the 95% / 99% quantile.
      </div>
    </div>
  </div>
</div>

<script>
const DATA = {json.dumps(data)};
const COLORS = {json.dumps(STRAT_COLORS)};
const tip = document.getElementById('tooltip');

function showTip(e, html) {{
  tip.innerHTML = html;
  tip.style.opacity = '1';
  tip.style.left = (e.clientX + 14) + 'px';
  tip.style.top = (e.clientY - 12) + 'px';
}}
function hideTip() {{ tip.style.opacity = '0'; }}

function el(tag, attrs, text) {{
  const n = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(attrs || {{}})) n.setAttribute(k, v);
  if (text !== undefined) n.textContent = text;
  return n;
}}

// 1. Efficient Frontier SVG
(function() {{
  const svg = document.getElementById('svg-ef');
  const W = 600, H = 350, pad = {{ l: 54, r: 22, t: 18, b: 42 }};
  const allV = DATA.monte_carlo.map(p => p.vol).concat(DATA.efficient_frontier.map(p => p.vol)).concat(DATA.assets.map(a => a.ann_vol));
  const allR = DATA.monte_carlo.map(p => p.ret).concat(DATA.efficient_frontier.map(p => p.ret)).concat(DATA.assets.map(a => a.ann_return));
  const minV = Math.max(0, Math.min(...allV) - 0.015), maxV = Math.max(...allV) + 0.015;
  const minR = Math.min(...allR) - 0.02, maxR = Math.max(...allR) + 0.02;
  const sx = v => pad.l + (v - minV) / (maxV - minV) * (W - pad.l - pad.r);
  const sy = r => H - pad.b - (r - minR) / (maxR - minR) * (H - pad.t - pad.b);

  for (let i = 0; i <= 4; i++) {{
    const r = minR + (maxR - minR) * i / 4;
    const y = sy(r);
    svg.appendChild(el('line', {{ x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: '#1e293b' }}));
    svg.appendChild(el('text', {{ x: pad.l - 8, y: y + 4, 'text-anchor': 'end', fill: '#94a3b8', 'font-size': 11 }}, (r * 100).toFixed(0) + '%'));
  }}
  for (let i = 0; i <= 4; i++) {{
    const v = minV + (maxV - minV) * i / 4;
    const x = sx(v);
    svg.appendChild(el('line', {{ x1: x, y1: pad.t, x2: x, y2: H - pad.b, stroke: '#1e293b' }}));
    svg.appendChild(el('text', {{ x: x, y: H - pad.b + 16, 'text-anchor': 'middle', fill: '#94a3b8', 'font-size': 11 }}, (v * 100).toFixed(0) + '%'));
  }}
  svg.appendChild(el('text', {{ x: W / 2, y: H - 6, 'text-anchor': 'middle', fill: '#94a3b8', 'font-size': 11 }}, 'Annualized Volatility'));

  // Monte Carlo dots
  DATA.monte_carlo.forEach(p => {{
    const u = Math.max(0, Math.min(1, (p.sharpe + 0.2) / 1.4));
    const col = `hsl(${{220 - u * 120}}, 80%, 58%)`;
    svg.appendChild(el('circle', {{ cx: sx(p.vol).toFixed(1), cy: sy(p.ret).toFixed(1), r: 2.1, fill: col, opacity: 0.42 }}));
  }});

  // Efficient frontier curve
  const d = DATA.efficient_frontier.map((p, i) => (i ? 'L' : 'M') + sx(p.vol).toFixed(1) + ' ' + sy(p.ret).toFixed(1)).join(' ');
  svg.appendChild(el('path', {{ d, fill: 'none', stroke: '#38bdf8', 'stroke-width': 2.6 }}));

  // Individual ETFs
  DATA.assets.forEach(a => {{
    const cx = sx(a.ann_vol), cy = sy(a.ann_return);
    const dot = el('circle', {{ cx, cy, r: 4.5, fill: a.color, opacity: 0.9, style: 'cursor:pointer' }});
    dot.addEventListener('mousemove', e => showTip(e, `<strong>${{a.ticker}}</strong> (${{a.name}})<br>Return: ${{(a.ann_return*100).toFixed(2)}}% &middot; Vol: ${{(a.ann_vol*100).toFixed(2)}}%`));
    dot.addEventListener('mouseleave', hideTip);
    svg.appendChild(dot);
    svg.appendChild(el('text', {{ x: cx + 7, y: cy + 4, fill: '#cbd5e1', 'font-size': 10 }}, a.ticker));
  }});

  // Optimal portfolios
  const leg = document.getElementById('legend-ef');
  Object.entries(DATA.full_sample).forEach(([name, p]) => {{
    const cx = sx(p.volatility), cy = sy(p.expected_return);
    const c = el('circle', {{ cx, cy, r: 7, fill: COLORS[name], stroke: '#ffffff', 'stroke-width': 2, style: 'cursor:pointer' }});
    c.addEventListener('mousemove', e => showTip(e, `<strong>${{name}}</strong><br>Return: ${{(p.expected_return*100).toFixed(2)}}% &middot; Vol: ${{(p.volatility*100).toFixed(2)}}%<br>Sharpe: ${{p.sharpe.toFixed(2)}}`));
    c.addEventListener('mouseleave', hideTip);
    svg.appendChild(c);
    leg.innerHTML += `<span><span class="dot" style="background:${{COLORS[name]}}"></span>${{name}}</span>`;
  }});
}})();

// 2. Out-of-Sample NAV Curves
(function() {{
  const svg = document.getElementById('svg-nav');
  const W = 600, H = 350, pad = {{ l: 50, r: 36, t: 18, b: 38 }};
  const wf = DATA.walk_forward;
  const N = wf.plot_dates.length;
  const allVals = Object.values(wf.strategies).flatMap(s => s.nav_curve);
  const minY = Math.min(...allVals) * 0.97, maxY = Math.max(...allVals) * 1.03;
  const sx = i => pad.l + (i / (N - 1)) * (W - pad.l - pad.r);
  const sy = v => H - pad.b - (v - minY) / (maxY - minY) * (H - pad.t - pad.b);

  for (let i = 0; i <= 4; i++) {{
    const v = minY + (maxY - minY) * i / 4;
    const y = sy(v);
    svg.appendChild(el('line', {{ x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: '#1e293b' }}));
    svg.appendChild(el('text', {{ x: pad.l - 8, y: y + 4, 'text-anchor': 'end', fill: '#94a3b8', 'font-size': 11 }}, '$' + v.toFixed(2)));
  }}
  for (let i = 0; i < 5; i++) {{
    const idx = Math.round(i * (N - 1) / 4);
    svg.appendChild(el('text', {{ x: sx(idx), y: H - pad.b + 18, 'text-anchor': 'middle', fill: '#94a3b8', 'font-size': 11 }}, wf.plot_dates[idx].slice(0, 7)));
  }}

  const leg = document.getElementById('legend-nav');
  Object.entries(wf.strategies).forEach(([name, s]) => {{
    const d = s.nav_curve.map((v, i) => (i ? 'L' : 'M') + sx(i).toFixed(1) + ' ' + sy(v).toFixed(1)).join(' ');
    svg.appendChild(el('path', {{ d, fill: 'none', stroke: COLORS[name], 'stroke-width': name.includes('Risk Parity') || name.includes('Max Sharpe') ? 2.6 : 1.9 }}));
    const lastV = s.nav_curve[s.nav_curve.length - 1];
    leg.innerHTML += `<span><span class="dot" style="background:${{COLORS[name]}}"></span>${{name}} ($${{lastV.toFixed(2)}})</span>`;
  }});
}})();

// 3. Drawdown Curves
(function() {{
  const svg = document.getElementById('svg-dd');
  const W = 600, H = 310, pad = {{ l: 50, r: 36, t: 16, b: 36 }};
  const wf = DATA.walk_forward;
  const N = wf.plot_dates.length;
  const minDD = Math.min(...Object.values(wf.strategies).flatMap(s => s.dd_curve)) * 1.12;
  const sx = i => pad.l + (i / (N - 1)) * (W - pad.l - pad.r);
  const sy = v => pad.t + (0 - v) / (0 - minDD) * (H - pad.t - pad.b);

  for (let i = 0; i <= 4; i++) {{
    const v = minDD * i / 4;
    const y = sy(v);
    svg.appendChild(el('line', {{ x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: '#1e293b' }}));
    svg.appendChild(el('text', {{ x: pad.l - 8, y: y + 4, 'text-anchor': 'end', fill: '#94a3b8', 'font-size': 11 }}, (v * 100).toFixed(0) + '%'));
  }}
  for (let i = 0; i < 5; i++) {{
    const idx = Math.round(i * (N - 1) / 4);
    svg.appendChild(el('text', {{ x: sx(idx), y: H - pad.b + 18, 'text-anchor': 'middle', fill: '#94a3b8', 'font-size': 11 }}, wf.plot_dates[idx].slice(0, 7)));
  }}

  Object.entries(wf.strategies).forEach(([name, s]) => {{
    const d = s.dd_curve.map((v, i) => (i ? 'L' : 'M') + sx(i).toFixed(1) + ' ' + sy(v).toFixed(1)).join(' ');
    if (name.includes('Risk Parity')) {{
      const area = d + ` L ${{sx(N-1).toFixed(1)}} ${{sy(0).toFixed(1)}} L ${{sx(0).toFixed(1)}} ${{sy(0).toFixed(1)}} Z`;
      svg.appendChild(el('path', {{ d: area, fill: COLORS[name], opacity: 0.14 }}));
    }}
    svg.appendChild(el('path', {{ d, fill: 'none', stroke: COLORS[name], 'stroke-width': 2.0 }}));
  }});
}})();

// 4. Risk Contribution Bar Chart
(function() {{
  const svg = document.getElementById('svg-rc');
  const W = 1100, H = 250, pad = {{ l: 55, r: 20, t: 22, b: 36 }};
  const tickers = DATA.meta.tickers;
  const strats = ['Equal Weight (1/N)', 'Max Sharpe (Tangency)', 'Risk Parity (ERC)'];
  const maxRC = Math.max(0.45, ...strats.flatMap(s => tickers.map(t => DATA.full_sample[s].risk_contrib[t]))) * 1.1;
  const sy = v => H - pad.b - (v / maxRC) * (H - pad.t - pad.b);

  for (let i = 0; i <= 4; i++) {{
    const v = maxRC * i / 4;
    const y = sy(v);
    svg.appendChild(el('line', {{ x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: '#1e293b' }}));
    svg.appendChild(el('text', {{ x: pad.l - 8, y: y + 4, 'text-anchor': 'end', fill: '#94a3b8', 'font-size': 11 }}, (v * 100).toFixed(0) + '%'));
  }}

  // Equal Risk line (1/N)
  const eqY = sy(1 / tickers.length);
  svg.appendChild(el('line', {{ x1: pad.l, y1: eqY, x2: W - pad.r, y2: eqY, stroke: '#38bdf8', 'stroke-dasharray': '5 5', opacity: 0.7 }}));

  const groupW = (W - pad.l - pad.r) / tickers.length;
  const barW = 28;
  tickers.forEach((t, ti) => {{
    const gx = pad.l + ti * groupW + groupW / 2;
    svg.appendChild(el('text', {{ x: gx, y: H - 10, 'text-anchor': 'middle', fill: '#e2e8f0', 'font-size': 13, 'font-weight': 600 }}, t));
    strats.forEach((s, si) => {{
      const val = DATA.full_sample[s].risk_contrib[t];
      const bx = gx + (si - 1) * (barW + 5) - barW / 2;
      const by = sy(val);
      const bh = Math.max(1, sy(0) - by);
      const rect = el('rect', {{ x: bx, y: by, width: barW, height: bh, rx: 4, fill: COLORS[s], opacity: 0.9, style: 'cursor:pointer' }});
      rect.addEventListener('mousemove', e => showTip(e, `<strong>${{t}} &middot; ${{s}}</strong><br>Risk Contribution: ${{(val*100).toFixed(1)}}%`));
      rect.addEventListener('mouseleave', hideTip);
      svg.appendChild(rect);
    }});
  }});
}})();
</script>
</body>
</html>
"""

    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Saved interactive Wall Street HTML tearsheet: {OUT_HTML}")


def main():
    data = json.loads(IN_JSON.read_text(encoding="utf-8"))
    build_matplotlib_preview(data)
    build_html_report(data)


if __name__ == "__main__":
    main()
