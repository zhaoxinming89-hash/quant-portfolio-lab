#!/usr/bin/env python3
"""
Step 3 (V2.0): Institutional Interactive HTML Sandbox Tearsheet & 6-Panel README Preview
----------------------------------------------------------------------------------------
Produces:
  1. output/portfolio_report.html  — Self-contained Bloomberg/Quant dark terminal HTML app
  2. docs/index.html               — Identical synced build for GitHub Pages live hosting
  3. output/dashboard_preview.png  — High-DPI 2x3 matplotlib dashboard for GitHub README.md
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
DOCS_HTML = ROOT / "docs" / "index.html"
OUT_PNG = ROOT / "output" / "dashboard_preview.png"

STRAT_COLORS = {
    "Equal Weight (1/N)":             "#94a3b8",
    "Min Variance (GMVP)":            "#34d399",
    "Max Sharpe (Tangency)":          "#f59e0b",
    "Risk Parity (ERC)":              "#38bdf8",
    "Hierarchical Risk Parity (HRP)": "#a78bfa",
    "Black-Litterman (BL)":           "#f472b6",
}

STRAT_SHORT = {
    "Equal Weight (1/N)":             "Equal Weight",
    "Min Variance (GMVP)":            "GMVP",
    "Max Sharpe (Tangency)":          "Max Sharpe",
    "Risk Parity (ERC)":              "Risk Parity",
    "Hierarchical Risk Parity (HRP)": "HRP",
    "Black-Litterman (BL)":           "Black-Litterman",
}


def build_matplotlib_preview(data: dict):
    """Render a crisp 2x3 publication-grade PNG dashboard for GitHub README embedding."""
    plt.rcParams.update({
        "figure.facecolor": "#070d1a",
        "axes.facecolor": "#0f172a",
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#cbd5e1",
        "xtick.color": "#94a3b8",
        "ytick.color": "#94a3b8",
        "text.color": "#f1f5f9",
        "grid.color": "#1e293b",
        "font.size": 9.5,
    })

    fig, axes = plt.subplots(2, 3, figsize=(17.5, 9.8), dpi=180)
    fig.suptitle(
        f"Global Multi-Asset Quant & FRM Risk Lab v2.0  |  Real Market Data ({data['meta']['start_date']} to {data['meta']['end_date']})",
        fontsize=15, fontweight="bold", y=0.975, color="#f8fafc"
    )

    # Panel 1: Efficient Frontier + 6 Models
    ax = axes[0, 0]
    mc_v = [p["vol"] * 100 for p in data["monte_carlo"]]
    mc_r = [p["ret"] * 100 for p in data["monte_carlo"]]
    mc_s = [p["sharpe"] for p in data["monte_carlo"]]
    ax.scatter(mc_v, mc_r, c=mc_s, cmap="viridis", s=10, alpha=0.5, edgecolors="none")
    ef_v = [p["vol"] * 100 for p in data["efficient_frontier"]]
    ef_r = [p["ret"] * 100 for p in data["efficient_frontier"]]
    ax.plot(ef_v, ef_r, color="#38bdf8", lw=2.2, label="Efficient Frontier")
    for sname in data["meta"]["strategies"]:
        sd = data["full_sample"][sname]
        ax.scatter(sd["volatility"] * 100, sd["expected_return"] * 100,
                   s=95, color=STRAT_COLORS[sname], edgecolors="#ffffff", linewidths=1.2, zorder=6,
                   label=STRAT_SHORT[sname])
    ax.set_title("1. Efficient Frontier & 6 Allocation Models", fontweight="bold", pad=8)
    ax.set_xlabel("Annualized Volatility (%)")
    ax.set_ylabel("Annualized Return (%)")
    ax.grid(True, alpha=0.55)
    ax.legend(fontsize=7.5, loc="lower right", ncol=2, facecolor="#0b1120", edgecolor="#334155")

    # Panel 2: OOS Walk-Forward Equity Curves (6 Models)
    ax = axes[0, 1]
    wf = data["walk_forward"]
    x_idx = np.arange(len(wf["plot_dates"]))
    for sname in data["meta"]["strategies"]:
        sd = wf["strategies"][sname]
        lw = 2.4 if sname in ("Black-Litterman (BL)", "Hierarchical Risk Parity (HRP)", "Risk Parity (ERC)") else 1.5
        ax.plot(x_idx, sd["nav_curve"], color=STRAT_COLORS[sname], lw=lw,
                label=f"{STRAT_SHORT[sname]} (SR {sd['metrics']['sharpe']:.2f})")
    tick_pos = np.linspace(0, len(x_idx) - 1, 5, dtype=int)
    ax.set_xticks(tick_pos)
    ax.set_xticklabels([wf["plot_dates"][i][:7] for i in tick_pos])
    ax.set_title("2. OOS Walk-Forward NAV ($1, 10bps Cost)", fontweight="bold", pad=8)
    ax.set_ylabel("Portfolio NAV ($)")
    ax.grid(True, alpha=0.55)
    ax.legend(fontsize=7.5, loc="upper left", facecolor="#0b1120", edgecolor="#334155")

    # Panel 3: OOS Underwater Drawdown Profile
    ax = axes[0, 2]
    for sname in data["meta"]["strategies"]:
        sd = wf["strategies"][sname]
        dd_pct = [v * 100 for v in sd["dd_curve"]]
        lw = 2.2 if sname in ("Hierarchical Risk Parity (HRP)", "Black-Litterman (BL)") else 1.4
        ax.plot(x_idx, dd_pct, color=STRAT_COLORS[sname], lw=lw,
                label=f"{STRAT_SHORT[sname]} ({sd['metrics']['max_drawdown']*100:.1f}%)")
        if sname == "Hierarchical Risk Parity (HRP)":
            ax.fill_between(x_idx, dd_pct, 0, color=STRAT_COLORS[sname], alpha=0.14)
    ax.set_xticks(tick_pos)
    ax.set_xticklabels([wf["plot_dates"][i][:7] for i in tick_pos])
    ax.set_title("3. OOS Underwater Drawdown Profile (%)", fontweight="bold", pad=8)
    ax.set_ylabel("Drawdown (%)")
    ax.grid(True, alpha=0.55)
    ax.legend(fontsize=7.5, loc="lower left", facecolor="#0b1120", edgecolor="#334155")

    # Panel 4: 10,000-Path Student-t Monte Carlo Fan Chart (HRP)
    ax = axes[1, 0]
    mc_sim = data["mc_simulation"]
    days = mc_sim["milestone_days"]
    hrp_t = mc_sim["strategies"]["Hierarchical Risk Parity (HRP)"]["student_t"]
    hrp_g = mc_sim["strategies"]["Hierarchical Risk Parity (HRP)"]["gaussian"]
    ax.fill_between(days, hrp_t["p5"], hrp_t["p95"], color="#a78bfa", alpha=0.18, label="Student-t P5–P95")
    ax.fill_between(days, hrp_t["p25"], hrp_t["p75"], color="#a78bfa", alpha=0.35, label="Student-t P25–P75")
    ax.plot(days, hrp_t["p50"], color="#f8fafc", lw=2.3, label=f"Median (${hrp_t['median_wealth']:.2f})")
    ax.plot(days, hrp_g["p5"], color="#f59e0b", lw=1.4, ls="--", label="Gaussian P5")
    ax.axhline(1.0, color="#64748b", ls=":", lw=1.1)
    ax.set_title(f"4. 10k-Path Student-t (df={mc_sim['student_t_df']}) MC Cone (HRP)", fontweight="bold", pad=8)
    ax.set_xlabel("Forward Trading Days (1 Year)")
    ax.set_ylabel("Simulated Wealth ($1)")
    ax.grid(True, alpha=0.55)
    ax.legend(fontsize=7.5, loc="upper left", facecolor="#0b1120", edgecolor="#334155")

    # Panel 5: Causal 99% VaR Backtest (HRP)
    ax = axes[1, 1]
    vb_s = data["var_backtest"]["chart_series"]["Hierarchical Risk Parity (HRP)"]
    vb_m = data["var_backtest"]["strategies"]["Hierarchical Risk Parity (HRP)"]
    xv = np.arange(len(vb_s["dates"]))
    rets_pct = [r * 100 for r in vb_s["ret"]]
    h99_pct = [v * 100 for v in vb_s["neg_h99"]]
    p99_pct = [v * 100 for v in vb_s["neg_p99"]]
    ax.bar(xv, rets_pct, width=1.0, color=["#34d399" if r >= 0 else "#475569" for r in rets_pct], alpha=0.7)
    ax.plot(xv, h99_pct, color="#38bdf8", lw=1.6, label=f"Hist 99% VaR (p={vb_m['hist_99']['p_value']:.2f})")
    ax.plot(xv, p99_pct, color="#f59e0b", lw=1.3, ls="--", label=f"Gauss 99% VaR (Exc={vb_m['param_99']['exceptions']})")
    bx = [i for i, b in enumerate(vb_s["breach_h99"]) if b == 1]
    by = [rets_pct[i] for i in bx]
    ax.scatter(bx, by, color="#fb7185", s=26, zorder=6, label=f"Hist Breach ({vb_m['hist_99']['exceptions']})")
    vticks = np.linspace(0, len(xv) - 1, 5, dtype=int)
    ax.set_xticks(vticks)
    ax.set_xticklabels([vb_s["dates"][i][:7] for i in vticks])
    ax.set_title("5. Causal 99% VaR Backtest (HRP — Kupiec PASS)", fontweight="bold", pad=8)
    ax.set_ylabel("Daily Return (%)")
    ax.grid(True, alpha=0.55)
    ax.legend(fontsize=7.4, loc="lower left", facecolor="#0b1120", edgecolor="#334155")

    # Panel 6: Dynamic 60-Day Rolling Correlations (SPY-TLT vs SPY-GLD)
    ax = axes[1, 2]
    reg = data["dynamic_regimes"]
    xr = np.arange(len(reg["dates"]))
    ax.axhline(0.0, color="#64748b", ls="--", lw=1.1)
    ax.plot(xr, reg["corr_spy_tlt"], color="#34d399", lw=2.0, label="Corr(SPY, TLT) — Equity/Bond")
    ax.plot(xr, reg["corr_spy_gld"], color="#fbbf24", lw=2.0, label="Corr(SPY, GLD) — Equity/Gold")
    ax.fill_between(xr, reg["corr_spy_tlt"], 0, where=[c > 0 for c in reg["corr_spy_tlt"]], color="#fb7185", alpha=0.14)
    ax.fill_between(xr, reg["corr_spy_tlt"], 0, where=[c <= 0 for c in reg["corr_spy_tlt"]], color="#34d399", alpha=0.12)
    rticks = np.linspace(0, len(xr) - 1, 5, dtype=int)
    ax.set_xticks(rticks)
    ax.set_xticklabels([reg["dates"][i][:7] for i in rticks])
    ax.set_ylim(-0.75, 0.75)
    ax.set_title("6. Rolling 60D Diversification Correlation Regimes", fontweight="bold", pad=8)
    ax.set_ylabel("60-Day Correlation")
    ax.grid(True, alpha=0.55)
    ax.legend(fontsize=7.6, loc="upper right", facecolor="#0b1120", edgecolor="#334155")

    plt.tight_layout(rect=[0.005, 0.01, 0.995, 0.945])
    fig.savefig(OUT_PNG, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved V2.0 6-panel GitHub dashboard preview: {OUT_PNG}")


def build_html_report(data: dict):
    """Build a self-contained, bilingual interactive Wall Street HTML terminal."""
    meta = data["meta"]
    wf = data["walk_forward"]
    vb = data["var_backtest"]
    mc = data["mc_simulation"]
    bl = data["black_litterman"]
    st = data["stress_tests"]
    tickers = meta["tickers"]
    strategies = meta["strategies"]

    best_sr_name = max(strategies, key=lambda s: wf["strategies"][s]["metrics"]["sharpe"])
    best_sr_m = wf["strategies"][best_sr_name]["metrics"]
    best_dd_name = max(strategies, key=lambda s: wf["strategies"][s]["metrics"]["max_drawdown"])
    best_dd_m = wf["strategies"][best_dd_name]["metrics"]
    hrp_t10 = mc["strategies"]["Hierarchical Risk Parity (HRP)"]["student_t"]["cvar_99_10d"]
    hrp_g10 = mc["strategies"]["Hierarchical Risk Parity (HRP)"]["gaussian"]["cvar_99_10d"]
    tail_gap_bps = round((hrp_t10 - hrp_g10) * 10000)
    rp_to = wf["strategies"]["Risk Parity (ERC)"]["avg_qtr_turnover"]

    # 1. OOS Performance & FRM Table Rows
    perf_rows = []
    for name in strategies:
        d = wf["strategies"][name]
        m = d["metrics"]
        dot = f'<span class="dot" style="background:{STRAT_COLORS[name]}"></span>'
        badges = ""
        if name == best_sr_name:
            badges += ' <span class="badge badge-pink">TOP SHARPE</span>'
        if name == best_dd_name:
            badges += ' <span class="badge badge-purple">LOWEST DD</span>'
        perf_rows.append(f"""
        <tr>
          <td class="left">{dot}<strong>{name}</strong>{badges}</td>
          <td class="pos">{m['cagr']*100:.2f}%</td>
          <td>{m['ann_vol']*100:.2f}%</td>
          <td class="accent">{m['sharpe']:.2f}</td>
          <td>{m['sortino']:.2f}</td>
          <td>{m['calmar']:.2f}</td>
          <td class="neg">{m['max_drawdown']*100:.2f}%</td>
          <td>{m['hist_var_95']*100:.2f}%</td>
          <td class="warn">{m['cvar_95']*100:.2f}%</td>
          <td class="neg">{m['hist_var_99']*100:.2f}%</td>
          <td class="neg">{m['cvar_99']*100:.2f}%</td>
          <td class="muted">{d['avg_qtr_turnover']*100:.1f}%</td>
        </tr>""")

    # 2. Basel III / Kupiec VaR Backtest Table Rows
    vb_rows = []
    for name in strategies:
        s_vb = vb["strategies"][name]
        h99 = s_vb["hist_99"]
        p99 = s_vb["param_99"]
        bas = s_vb["basel_hist_99"]
        dot = f'<span class="dot" style="background:{STRAT_COLORS[name]}"></span>'
        h_pass = '<span class="pill-ok">PASS</span>' if h99["pass_5pct"] else '<span class="pill-fail">REJECT</span>'
        p_pass = '<span class="pill-ok">PASS</span>' if p99["pass_5pct"] else '<span class="pill-fail">REJECT</span>'
        z_cls = "zone-green" if bas["zone"] == "GREEN" else ("zone-yellow" if bas["zone"] == "YELLOW" else "zone-red")
        vb_rows.append(f"""
        <tr>
          <td class="left">{dot}<strong>{name}</strong></td>
          <td>{h99['exceptions']} / {h99['expected']:.1f}</td>
          <td>{h99['lr_pof']:.2f}</td>
          <td class="{'pos' if h99['pass_5pct'] else 'neg'}">{h99['p_value']:.3f} {h_pass}</td>
          <td>{h99['p_cc']:.3f}</td>
          <td><span class="zone-badge {z_cls}">{bas['zone']} ({bas['exceptions_250d']}/250) &middot; {bas['multiplier']:.2f}x</span></td>
          <td class="neg">{p99['exceptions']} / {p99['expected']:.1f}</td>
          <td class="{'pos' if p99['pass_5pct'] else 'neg'}">{p99['p_value']:.3f} {p_pass}</td>
        </tr>""")

    # 3. Historical Stress Test Rows
    hist_stress_rows = []
    for ep in st["historical"]:
        cells = []
        for s in strategies:
            val = ep["strategies"][s]["cum_return"]
            cls = "pos" if val >= 0 else ("warn" if val > -0.10 else "neg")
            cells.append(f'<td class="{cls}">{val*100:+.1f}%</td>')
        hist_stress_rows.append(f"""
        <tr>
          <td class="left">
            <strong data-en="{ep['name']}" data-zh="{ep['name_zh']}">{ep['name']}</strong>
            <div class="subcell" data-en="{ep['start']} → {ep['end']} ({ep['trading_days']}d) · {ep['regime']}"
                 data-zh="{ep['start']} → {ep['end']} ({ep['trading_days']}交易日) · {ep['regime_zh']}">{ep['start']} &rarr; {ep['end']} ({ep['trading_days']}d) &middot; {ep['regime']}</div>
          </td>
          <td class="muted">{ep['spy_return']*100:+.1f}%</td>
          <td class="{'pos' if ep['tlt_return']>=0 else 'muted'}">{ep['tlt_return']*100:+.1f}%</td>
          <td class="{'pos' if ep['gld_return']>=0 else 'muted'}">{ep['gld_return']*100:+.1f}%</td>
          {"".join(cells)}
        </tr>""")

    # 4. Hypothetical FRM Shock Rows
    hypo_stress_rows = []
    for sh in st["hypothetical"]:
        cells = []
        for s in strategies:
            val = sh["strategies"][s]
            cls = "pos" if val >= 0 else ("warn" if val > -0.10 else "neg")
            cells.append(f'<td class="{cls}">{val*100:+.1f}%</td>')
        shock_desc = " · ".join(f"{k} {v*100:+.0f}%" for k, v in sh["asset_shocks"].items())
        hypo_stress_rows.append(f"""
        <tr>
          <td class="left">
            <strong data-en="{sh['name']}" data-zh="{sh['name_zh']}">{sh['name']}</strong>
            <div class="subcell">{shock_desc}</div>
          </td>
          {"".join(cells)}
        </tr>""")

    # 5. Black-Litterman Prior vs Posterior Table Rows
    bl_rows = []
    for a in bl["assets"]:
        sc = "pos" if a["shift_bps"] >= 0 else "neg"
        bl_rows.append(f"""
        <tr>
          <td class="left"><strong>{a['ticker']}</strong></td>
          <td>{a['mkt_weight']*100:.1f}%</td>
          <td class="muted">{a['prior_total']*100:.2f}%</td>
          <td class="accent">{a['posterior_total']*100:.2f}%</td>
          <td class="{sc}">{a['shift_bps']:+.1f} bps</td>
          <td><strong>{a['bl_weight']*100:.1f}%</strong></td>
        </tr>""")

    # 6. Full-Sample Weights Table Rows
    weight_rows = []
    for name in strategies:
        d = data["full_sample"][name]
        dot = f'<span class="dot" style="background:{STRAT_COLORS[name]}"></span>'
        cells = "".join(
            f'<td><div class="wbar-wrap"><span>{d["weights"][t]*100:.1f}%</span>'
            f'<div class="wbar"><div style="width:{min(100, d["weights"][t]*100):.1f}%;background:{STRAT_COLORS[name]}"></div></div></div></td>'
            for t in tickers
        )
        weight_rows.append(f'<tr><td class="left">{dot}<strong>{name}</strong></td>{cells}</tr>')

    # 7. Correlation Heatmap Rows
    corr = data["correlation"]
    corr_head = "<th></th>" + "".join(f"<th>{t}</th>" for t in tickers)
    corr_rows = []
    for i, t in enumerate(tickers):
        cells = []
        for j in range(len(tickers)):
            v = corr[i][j]
            bg = f"rgba(56, 189, 248, {0.10 + 0.65 * v:.2f})" if v >= 0 else f"rgba(244, 114, 182, {0.12 + 0.70 * abs(v):.2f})"
            cells.append(f'<td style="background:{bg}">{v:+.2f}</td>')
        corr_rows.append(f'<tr><th class="left">{t}</th>{"".join(cells)}</tr>')

    strat_options_html = "".join(
        f'<option value="{s}" {"selected" if s == "Hierarchical Risk Parity (HRP)" else ""}>{s}</option>'
        for s in strategies
    )
    wf_weight_options_html = "".join(
        f'<option value="{s}" {"selected" if s == "Black-Litterman (BL)" else ""}>{s}</option>'
        for s in strategies
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Quant Portfolio &amp; FRM Risk Terminal v2.0 — Xinming Zhao</title>
<style>
  :root {{
    --bg: #060b16;
    --card: #0d1526;
    --card2: #121e36;
    --border: rgba(148, 163, 184, 0.16);
    --text: #f1f5f9;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --pos: #34d399;
    --neg: #fb7185;
    --warn: #fbbf24;
    --purple: #a78bfa;
    --pink: #f472b6;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html {{ scroll-behavior: smooth; }}
  body {{
    background: radial-gradient(circle at 12% 0%, #152546 0%, var(--bg) 48%);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Inter", "PingFang SC", sans-serif;
    line-height: 1.5;
    padding: 26px clamp(14px, 3.5vw, 44px) 64px;
  }}
  .wrap {{ max-width: 1380px; margin: 0 auto; }}
  header {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end;
    gap: 16px; border-bottom: 1px solid var(--border); padding-bottom: 18px; margin-bottom: 16px;
  }}
  .eyebrow {{
    font-size: 11px; letter-spacing: 0.22em; text-transform: uppercase;
    color: var(--accent); font-weight: 700; margin-bottom: 6px;
  }}
  h1 {{ font-size: clamp(23px, 3vw, 34px); font-weight: 750; letter-spacing: -0.02em; }}
  .sub {{ color: var(--muted); font-size: 13.5px; margin-top: 4px; }}
  .header-right {{ display: flex; flex-direction: column; align-items: flex-end; gap: 10px; }}
  .pill-row {{ display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }}
  .pill {{
    background: rgba(56, 189, 248, 0.10); border: 1px solid rgba(56, 189, 248, 0.28);
    color: #bae6fd; padding: 5px 11px; border-radius: 999px; font-size: 12px; font-weight: 500;
    text-decoration: none;
  }}
  .lang-btn {{
    background: linear-gradient(135deg, rgba(56,189,248,0.22), rgba(167,139,250,0.22));
    border: 1px solid rgba(125,211,252,0.45); color: #f8fafc; padding: 6px 14px;
    border-radius: 999px; font-size: 12px; font-weight: 600; cursor: pointer;
    transition: transform 0.15s, border-color 0.15s;
  }}
  .lang-btn:hover {{ transform: translateY(-1px); border-color: #7dd3fc; }}

  .nav-bar {{
    display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 22px;
  }}
  .nav-pill {{
    background: rgba(15, 23, 42, 0.85); border: 1px solid var(--border); color: #cbd5e1;
    padding: 6px 12px; border-radius: 999px; font-size: 12px; font-weight: 500;
    text-decoration: none; transition: all 0.15s;
  }}
  .nav-pill:hover {{ border-color: var(--accent); color: #fff; background: rgba(56,189,248,0.12); }}

  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
    gap: 14px; margin-bottom: 22px;
  }}
  .kpi {{
    background: linear-gradient(180deg, var(--card2), var(--card));
    border: 1px solid var(--border); border-radius: 14px; padding: 16px 18px;
  }}
  .kpi-label {{ font-size: 11.5px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.07em; font-weight: 600; }}
  .kpi-val {{ font-size: 27px; font-weight: 750; margin: 5px 0 3px; letter-spacing: -0.02em; }}
  .kpi-note {{ font-size: 12px; color: var(--muted); }}

  .grid-2 {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(520px, 1fr));
    gap: 18px; margin-bottom: 20px;
  }}
  .card {{
    background: var(--card); border: 1px solid var(--border);
    border-radius: 16px; padding: 20px 22px; margin-bottom: 20px;
  }}
  .grid-2 .card {{ margin-bottom: 0; }}
  .card-head {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-start;
    gap: 12px; margin-bottom: 10px;
  }}
  .card h2 {{ font-size: 16px; font-weight: 650; margin-bottom: 3px; }}
  .card .desc {{ font-size: 12.5px; color: var(--muted); margin-bottom: 12px; }}
  .card-head .desc {{ margin-bottom: 0; }}

  select, input[type="number"] {{
    background: #081020; color: #e2e8f0; border: 1px solid rgba(148,163,184,0.3);
    border-radius: 8px; padding: 6px 10px; font-size: 12.5px; outline: none;
  }}
  select:focus, input[type="number"]:focus {{ border-color: var(--accent); }}

  svg.chart {{ width: 100%; height: auto; display: block; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 10px 14px; margin-top: 10px; font-size: 12px; color: #cbd5e1; }}
  .leg-item {{ cursor: pointer; user-select: none; padding: 2px 6px; border-radius: 6px; transition: opacity 0.15s, background 0.15s; }}
  .leg-item:hover {{ background: rgba(148,163,184,0.12); }}
  .leg-item.off {{ opacity: 0.35; text-decoration: line-through; }}
  .dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 6px; vertical-align: middle; }}

  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ padding: 10px 9px; text-align: right; border-bottom: 1px solid var(--border); font-variant-numeric: tabular-nums; }}
  th {{ color: var(--muted); font-weight: 600; font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; }}
  .left {{ text-align: left; }}
  .subcell {{ font-size: 11px; color: var(--muted); font-weight: 400; margin-top: 2px; }}
  .pos {{ color: var(--pos); font-weight: 600; }}
  .neg {{ color: var(--neg); font-weight: 600; }}
  .warn {{ color: var(--warn); font-weight: 600; }}
  .accent {{ color: var(--accent); font-weight: 700; }}
  .muted {{ color: var(--muted); }}

  .badge {{
    font-size: 9.5px; border-radius: 999px; padding: 2px 7px; margin-left: 5px; font-weight: 700; vertical-align: middle;
  }}
  .badge-pink {{ background: rgba(244,114,182,0.16); color: #f9a8d4; border: 1px solid rgba(244,114,182,0.4); }}
  .badge-purple {{ background: rgba(167,139,250,0.16); color: #c4b5fd; border: 1px solid rgba(167,139,250,0.4); }}
  .pill-ok {{ background: rgba(52,211,153,0.15); color: #6ee7b7; border: 1px solid rgba(52,211,153,0.35); padding: 1px 6px; border-radius: 999px; font-size: 10px; font-weight: 700; margin-left: 4px; }}
  .pill-fail {{ background: rgba(251,113,133,0.15); color: #fda4af; border: 1px solid rgba(251,113,133,0.35); padding: 1px 6px; border-radius: 999px; font-size: 10px; font-weight: 700; margin-left: 4px; }}
  .zone-badge {{ padding: 3px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; white-space: nowrap; }}
  .zone-green {{ background: rgba(52,211,153,0.16); color: #6ee7b7; border: 1px solid rgba(52,211,153,0.35); }}
  .zone-yellow {{ background: rgba(251,191,36,0.16); color: #fde68a; border: 1px solid rgba(251,191,36,0.35); }}
  .zone-red {{ background: rgba(251,113,133,0.18); color: #fda4af; border: 1px solid rgba(251,113,133,0.4); }}

  /* Sandbox styling */
  .sandbox-card {{
    background: linear-gradient(145deg, #0f1b33 0%, #0b1324 100%);
    border: 1px solid rgba(56, 189, 248, 0.32);
  }}
  .sandbox-grid {{
    display: grid; grid-template-columns: minmax(300px, 1.05fr) minmax(320px, 1.25fr);
    gap: 22px; margin-top: 12px;
  }}
  @media (max-width: 860px) {{
    .sandbox-grid {{ grid-template-columns: 1fr; }}
    .grid-2 {{ grid-template-columns: 1fr; }}
  }}
  .preset-row {{ display: flex; flex-wrap: wrap; gap: 7px; margin-bottom: 14px; }}
  .preset-btn {{
    background: rgba(15,23,42,0.9); border: 1px solid var(--border); color: #cbd5e1;
    padding: 5px 10px; border-radius: 8px; font-size: 11.5px; font-weight: 600; cursor: pointer;
    transition: all 0.15s;
  }}
  .preset-btn:hover, .preset-btn.active {{
    border-color: var(--accent); background: rgba(56,189,248,0.16); color: #fff;
  }}
  .slider-row {{
    display: grid; grid-template-columns: 52px 1fr 56px; align-items: center; gap: 10px;
    margin-bottom: 10px;
  }}
  .slider-row label {{ font-weight: 700; font-size: 13px; }}
  .slider-row input[type="range"] {{ width: 100%; accent-color: #38bdf8; cursor: pointer; }}
  .slider-val {{ text-align: right; font-variant-numeric: tabular-nums; font-size: 13px; font-weight: 600; color: #e2e8f0; }}
  .sb-controls {{ display: flex; flex-wrap: wrap; gap: 12px; align-items: center; margin-top: 14px; padding-top: 12px; border-top: 1px solid var(--border); font-size: 12.5px; color: var(--muted); }}
  .sb-kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 10px; margin-bottom: 14px; }}
  .sb-kpi {{ background: rgba(6,11,22,0.65); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; }}
  .sb-kpi .l {{ font-size: 10.5px; text-transform: uppercase; color: var(--muted); letter-spacing: 0.05em; }}
  .sb-kpi .v {{ font-size: 19px; font-weight: 750; margin-top: 2px; font-variant-numeric: tabular-nums; }}
  .sb-kpi .s {{ font-size: 11px; color: var(--muted); }}
  .rc-mini-row {{ display: grid; grid-template-columns: 44px 1fr 110px; gap: 8px; align-items: center; margin-bottom: 7px; font-size: 12px; }}
  .rc-track {{ height: 8px; background: rgba(148,163,184,0.14); border-radius: 999px; position: relative; overflow: hidden; }}
  .rc-fill-w {{ height: 4px; background: #38bdf8; border-radius: 999px; }}
  .rc-fill-r {{ height: 4px; background: #f472b6; border-radius: 999px; margin-top: 1px; }}

  .wbar-wrap {{ display: flex; flex-direction: column; align-items: flex-end; gap: 4px; }}
  .wbar {{ width: 70px; height: 5px; background: rgba(148, 163, 184, 0.16); border-radius: 999px; overflow: hidden; }}
  .wbar > div {{ height: 100%; border-radius: 999px; }}
  .corr-table th, .corr-table td {{ text-align: center; padding: 9px; font-weight: 600; }}
  .corr-table th.left {{ text-align: left; }}

  .mc-stats-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin-top: 12px; }}
  .mc-box {{ background: rgba(6,11,22,0.6); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; }}
  .mc-box .l {{ font-size: 11px; color: var(--muted); }}
  .mc-box .v {{ font-size: 18px; font-weight: 700; margin-top: 2px; }}

  .formula-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 12px; }}
  .fbox {{
    background: rgba(6, 11, 22, 0.65); border: 1px solid var(--border);
    border-radius: 12px; padding: 14px 16px; font-size: 12.5px; color: #cbd5e1;
  }}
  .fbox h3 {{ font-size: 13px; color: #7dd3fc; margin-bottom: 6px; }}
  .fbox code {{
    display: block; background: rgba(2, 6, 23, 0.85); padding: 7px 10px;
    border-radius: 8px; margin: 6px 0; color: #e2e8f0; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11.5px;
    overflow-x: auto;
  }}
  #tooltip {{
    position: fixed; pointer-events: none; z-index: 999; opacity: 0;
    background: rgba(8, 14, 28, 0.96); border: 1px solid rgba(56, 189, 248, 0.5);
    padding: 9px 12px; border-radius: 10px; font-size: 12px; color: #f8fafc;
    box-shadow: 0 12px 32px rgba(0,0,0,0.55); transition: opacity 0.1s; max-width: 280px;
  }}
</style>
</head>
<body>
<div id="tooltip"></div>
<div class="wrap">
  <header>
    <div>
      <div class="eyebrow" data-en="Quantitative Portfolio &amp; FRM Risk Analytics Terminal · v2.0"
           data-zh="量化组合优化与 FRM 机构风控实验室 · V2.0">Quantitative Portfolio &amp; FRM Risk Analytics Terminal &middot; v2.0</div>
      <h1 data-en="Global Multi-Asset Allocation &amp; Risk Lab"
          data-zh="全球跨资产组合优化与 FRM 风险终端">Global Multi-Asset Allocation &amp; Risk Lab</h1>
      <div class="sub" data-en="Prepared by Xinming Zhao (Financial Engineering, NAU) · Real 5Y Data ({meta['start_date']} → {meta['end_date']}, {meta['trading_days']} trading days)"
           data-zh="作者：赵新明（南京审计大学金融工程）· 近 5 年真实跨资产行情（{meta['start_date']} → {meta['end_date']}，共 {meta['trading_days']} 个交易日）">Prepared by Xinming Zhao (Financial Engineering, NAU) &middot; Real 5Y Data ({meta['start_date']} &rarr; {meta['end_date']}, {meta['trading_days']} trading days)</div>
    </div>
    <div class="header-right">
      <div class="pill-row">
        <button id="lang-toggle" class="lang-btn" onclick="toggleLang()">中文 / EN</button>
        <a class="pill" href="https://github.com/zhaoxinming89-hash/quant-portfolio-lab" target="_blank" rel="noopener">GitHub Repo &nearr;</a>
        <div class="pill">Rf: {meta['rf_annual']*100:.1f}% &middot; 10 bps Cost</div>
      </div>
    </div>
  </header>

  <nav class="nav-bar">
    <a class="nav-pill" href="#sec-frontier" data-en="1. Frontier &amp; Backtest" data-zh="1. 有效前沿与样本外回测">1. Frontier &amp; Backtest</a>
    <a class="nav-pill" href="#sec-sandbox" data-en="2. Live Portfolio Sandbox" data-zh="2. 实时调权量化沙盒">2. Live Portfolio Sandbox</a>
    <a class="nav-pill" href="#sec-table" data-en="3. FRM Attribution" data-zh="3. FRM 绩效归因表">3. FRM Attribution</a>
    <a class="nav-pill" href="#sec-basel" data-en="4. Basel III VaR Backtest" data-zh="4. 巴塞尔 VaR 回测">4. Basel III VaR Backtest</a>
    <a class="nav-pill" href="#sec-mc" data-en="5. Student-t Monte Carlo" data-zh="5. 厚尾蒙特卡洛">5. Student-t Monte Carlo</a>
    <a class="nav-pill" href="#sec-stress" data-en="6. Stress Tests &amp; Regimes" data-zh="6. 危机压力测试">6. Stress Tests &amp; Regimes</a>
    <a class="nav-pill" href="#sec-bl" data-en="7. Black-Litterman &amp; HRP" data-zh="7. BL 均衡与动态调仓">7. Black-Litterman &amp; HRP</a>
    <a class="nav-pill" href="#sec-math" data-en="8. Methodology" data-zh="8. 公式速查">8. Methodology</a>
  </nav>

  <section class="kpi-grid">
    <div class="kpi">
      <div class="kpi-label" data-en="Best OOS Sharpe Model" data-zh="样本外最强夏普模型">Best OOS Sharpe Model</div>
      <div class="kpi-val" style="color:var(--pink)">{best_sr_m['sharpe']:.2f}</div>
      <div class="kpi-note">{best_sr_name} &middot; CAGR {best_sr_m['cagr']*100:.2f}% &middot; Sortino {best_sr_m['sortino']:.2f}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label" data-en="Shallowest OOS Max Drawdown" data-zh="样本外最浅最大回撤">Shallowest OOS Max Drawdown</div>
      <div class="kpi-val" style="color:var(--purple)">{best_dd_m['max_drawdown']*100:.2f}%</div>
      <div class="kpi-note">{best_dd_name} &middot; Vol {best_dd_m['ann_vol']*100:.2f}% &middot; Kupiec p={vb['strategies'][best_dd_name]['hist_99']['p_value']:.2f}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label" data-en="10D Basel Fat-Tail CVaR Gap" data-zh="10日巴塞尔厚尾 CVaR 缺口">10D Basel Fat-Tail CVaR Gap</div>
      <div class="kpi-val" style="color:var(--warn)">+{tail_gap_bps} bps</div>
      <div class="kpi-note">Student-t (df={mc['student_t_df']}) {hrp_t10*100:.2f}% vs Gaussian {hrp_g10*100:.2f}% (HRP)</div>
    </div>
    <div class="kpi">
      <div class="kpi-label" data-en="Ultra-Low Turnover Diversifier" data-zh="极低换手均衡配置">Ultra-Low Turnover Diversifier</div>
      <div class="kpi-val" style="color:var(--accent)">{rp_to*100:.1f}% / qtr</div>
      <div class="kpi-note">Risk Parity (ERC) &middot; Exact {100/len(tickers):.1f}% Euler Risk Budget</div>
    </div>
  </section>

  <!-- Section 1 & 2: Frontier + Walk-Forward NAV -->
  <div id="sec-frontier" class="grid-2">
    <div class="card">
      <h2 data-en="1. Markowitz Efficient Frontier &amp; 6 Allocation Models"
          data-zh="1. 马科维茨有效前沿与六大机构配置模型">1. Markowitz Efficient Frontier &amp; 6 Allocation Models</h2>
      <div class="desc" data-en="3,500 random long-only portfolios vs. exact SLSQP frontier, 6 models, and your live Sandbox portfolio crosshair (white pulse)."
           data-zh="3,500 个随机组合散点、精确 SLSQP 有效前沿、6 大策略与下方沙盒自定义组合的实时坐标点（白色脉冲点）。">3,500 random long-only portfolios vs. exact SLSQP frontier, 6 models, and your live Sandbox portfolio crosshair (white pulse).</div>
      <svg id="svg-ef" class="chart" viewBox="0 0 600 355"></svg>
      <div class="legend" id="legend-ef"></div>
    </div>
    <div class="card">
      <h2 data-en="2. Out-of-Sample Walk-Forward Equity Curves ($1 Invested)"
          data-zh="2. 样本外滚动回测净值曲线（起始 $1，零未来函数）">2. Out-of-Sample Walk-Forward Equity Curves ($1 Invested)</h2>
      <div class="desc" data-en="Quarterly rebalanced (252d lookback + 10% shrinkage + 10 bps turnover cost). Click legend pills to toggle strategies."
           data-zh="每 63 个交易日按过去 252 日历史数据重算权重并扣除双边 10bps 交易成本；点击图例可单独显隐曲线。">Quarterly rebalanced (252d lookback + 10% shrinkage + 10 bps turnover cost). Click legend pills to toggle strategies.</div>
      <svg id="svg-nav" class="chart" viewBox="0 0 600 355"></svg>
      <div class="legend" id="legend-nav"></div>
    </div>
  </div>

  <!-- Section 3: LIVE INTERACTIVE SANDBOX -->
  <div id="sec-sandbox" class="card sandbox-card">
    <div class="card-head">
      <div>
        <h2 data-en="⚡ Live Interactive Portfolio &amp; FRM Risk Sandbox (Real-Time Client Engine)"
            data-zh="⚡ 实时交互式组合调权与 FRM 风险沙盒（浏览器本地实时引擎）">&#9889; Live Interactive Portfolio &amp; FRM Risk Sandbox (Real-Time Client Engine)</h2>
        <div class="desc" data-en="Drag any slider or load an optimal preset to compute exact Historical VaR, Parametric VaR, Expected Shortfall (CVaR), Beta, and Euler Risk Contribution across all 1,254 real trading days instantaneously."
             data-zh="拖动滑块或一键载入任意模型预设，基于全部 1,254 个真实交易日行情实时计算历史 VaR、正态 VaR、尾部 CVaR、Beta 与欧拉风险贡献，并同步映射至上方有效前沿图！">Drag any slider or load an optimal preset to compute exact Historical VaR, Parametric VaR, Expected Shortfall (CVaR), Beta, and Euler Risk Contribution across all 1,254 real trading days instantaneously.</div>
      </div>
    </div>
    <div class="preset-row" id="sandbox-presets"></div>
    <div class="sandbox-grid">
      <div>
        <div id="sandbox-sliders"></div>
        <div class="sb-controls">
          <label><span data-en="Capital ($):" data-zh="模拟本金 ($):">Capital ($):</span>
            <input type="number" id="sb-capital" value="100000" min="1000" step="10000" style="width:110px;margin-left:4px" oninput="updateSandbox()" />
          </label>
          <label><span data-en="Confidence:" data-zh="置信度:">Confidence:</span>
            <select id="sb-conf" onchange="updateSandbox()" style="margin-left:4px">
              <option value="0.95">95% (α=5%)</option>
              <option value="0.99" selected>99% (Basel III, α=1%)</option>
            </select>
          </label>
          <button class="preset-btn" onclick="normalizeSliders()" data-en="Normalize 100%" data-zh="归一化至 100%">Normalize 100%</button>
        </div>
      </div>
      <div>
        <div class="sb-kpi-grid" id="sb-kpis"></div>
        <div style="font-size:12px;color:var(--muted);margin-bottom:8px;" data-en="Capital Weight (Cyan) vs. Euler Risk Contribution (Pink)"
             data-zh="资金权重（蓝色） vs. 欧拉风险贡献（粉色）实时对比">Capital Weight (Cyan) vs. Euler Risk Contribution (Pink)</div>
        <div id="sb-rc-bars"></div>
      </div>
    </div>
  </div>

  <!-- Section 4: FRM Performance Table & Drawdown -->
  <div id="sec-table" class="card">
    <h2 data-en="3. Six-Model FRM Risk &amp; Performance Attribution (Out-of-Sample)"
        data-zh="3. 六大策略样本外 FRM 绩效与尾部风险全维度归因表">3. Six-Model FRM Risk &amp; Performance Attribution (Out-of-Sample)</h2>
    <div class="desc" data-en="Anti-look-ahead walk-forward results ({wf['dates'][0]} → {wf['dates'][-1]}). Compare Markowitz Max Sharpe's -20.4% drawdown &amp; 57.6% turnover against Black-Litterman and HRP."
         data-zh="严格零未来函数样本外结果（{wf['dates'][0]} → {wf['dates'][-1]}）。直观对比传统最大夏普的高换手/高回撤与 Black-Litterman、HRP 的稳健优势。">Anti-look-ahead walk-forward results ({wf['dates'][0]} &rarr; {wf['dates'][-1]}). Compare Markowitz Max Sharpe's -20.4% drawdown &amp; 57.6% turnover against Black-Litterman and HRP.</div>
    <div style="overflow-x:auto">
      <table>
        <thead>
          <tr>
            <th class="left">Strategy</th>
            <th>CAGR</th><th>Ann. Vol</th><th>Sharpe</th><th>Sortino</th><th>Calmar</th><th>Max DD</th>
            <th>VaR 95%</th><th>CVaR 95%</th><th>VaR 99%</th><th>CVaR 99%</th><th>Qtr TO</th>
          </tr>
        </thead>
        <tbody>{"".join(perf_rows)}</tbody>
      </table>
    </div>
  </div>

  <div class="grid-2">
    <div class="card">
      <h2 data-en="4. Out-of-Sample Underwater Drawdown Profile"
          data-zh="4. 样本外水下回撤曲线（Peak-to-Trough）">4. Out-of-Sample Underwater Drawdown Profile</h2>
      <div class="desc" data-en="HRP achieves single-digit maximum drawdown (-9.76%) while Black-Litterman cuts Max Sharpe's drawdown by 747 bps."
           data-zh="HRP 是全场唯一将最大回撤控制在个位数（-9.76%）的策略；Black-Litterman 较最大夏普缩减回撤 747 bps。">HRP achieves single-digit maximum drawdown (-9.76%) while Black-Litterman cuts Max Sharpe's drawdown by 747 bps.</div>
      <svg id="svg-dd" class="chart" viewBox="0 0 600 300"></svg>
    </div>
    <div class="card">
      <h2 data-en="5. Dynamic 60-Day Rolling Diversification Correlations"
          data-zh="5. 动态 60 日股债 / 股金相关性演化（体制切换诊断）">5. Dynamic 60-Day Rolling Diversification Correlations</h2>
      <div class="desc" data-en="Positive SPY–TLT correlation in 2022–2023 broke traditional 60/40 portfolios; Gold (GLD) &amp; 2024–2026 Treasury rebounds alternated as crisis hedges."
           data-zh="2022–2023 股债正相关（红色阴影）导致传统 60/40 失灵，而黄金与 2024–2026 美债轮番接力对冲。">Positive SPY&ndash;TLT correlation in 2022&ndash;2023 broke traditional 60/40 portfolios; Gold (GLD) &amp; 2024&ndash;2026 Treasury rebounds alternated as crisis hedges.</div>
      <svg id="svg-regime" class="chart" viewBox="0 0 600 300"></svg>
      <div class="legend">
        <span><span class="dot" style="background:#34d399"></span>Corr(SPY, TLT) &mdash; Equities vs. Long Bonds</span>
        <span><span class="dot" style="background:#fbbf24"></span>Corr(SPY, GLD) &mdash; Equities vs. Gold</span>
      </div>
    </div>
  </div>

  <!-- Section 5: Basel III / Kupiec VaR Backtest -->
  <div id="sec-basel" class="card">
    <div class="card-head">
      <div>
        <h2 data-en="6. Causal Basel III / Kupiec POF &amp; Christoffersen 99% VaR Backtesting Lab"
            data-zh="6. 巴塞尔协议 III / Kupiec POF 与 Christoffersen 99% VaR 严格因果回测实验室">6. Causal Basel III / Kupiec POF &amp; Christoffersen 99% VaR Backtesting Lab</h2>
        <div class="desc" data-en="Pre-market causal 1-day VaR forecast ({vb['total_oos_days']} OOS days). Notice how Parametric Gaussian 99% VaR fails Kupiec POF across ALL 6 strategies (p ≤ 0.002), while Historical VaR passes for HRP &amp; Risk Parity."
             data-zh="每日盘前仅用过去 252 日历史数据预测当日 99% VaR（共 {vb['total_oos_days']} 个样本外交易日）。正态参数法在全部 6 个策略下均被 Kupiec 检验拒绝（p ≤ 0.002），印证厚尾风险。">Pre-market causal 1-day VaR forecast ({vb['total_oos_days']} OOS days). Notice how Parametric Gaussian 99% VaR fails Kupiec POF across ALL 6 strategies (p &le; 0.002), while Historical VaR passes for HRP &amp; Risk Parity.</div>
      </div>
      <div>
        <select id="vb-select" onchange="renderVaRChart()">{strat_options_html}</select>
      </div>
    </div>
    <svg id="svg-var" class="chart" viewBox="0 0 1180 285"></svg>
    <div class="legend" style="margin-bottom:16px">
      <span><span class="dot" style="background:#34d399"></span>Positive Daily P&amp;L</span>
      <span><span class="dot" style="background:#64748b"></span>Negative Daily P&amp;L</span>
      <span><span class="dot" style="background:#38bdf8"></span>Causal 99% Historical VaR</span>
      <span><span class="dot" style="background:#f59e0b"></span>Causal 99% Gaussian VaR</span>
      <span><span class="dot" style="background:#fb7185"></span>99% Historical Breach</span>
    </div>
    <div style="overflow-x:auto">
      <table>
        <thead>
          <tr>
            <th class="left">Strategy</th>
            <th>Hist 99% Exc / Exp</th><th>Kupiec LR</th><th>Kupiec p-val (5%)</th><th>Christoff. CC p</th>
            <th>Basel III Traffic Light (250d)</th><th>Gauss 99% Exc</th><th>Gauss p-val</th>
          </tr>
        </thead>
        <tbody>{"".join(vb_rows)}</tbody>
      </table>
    </div>
  </div>

  <!-- Section 6: 10,000-Path Student-t vs Gaussian Monte Carlo -->
  <div id="sec-mc" class="card">
    <div class="card-head">
      <div>
        <h2 data-en="7. 10,000-Path Correlated Student-t (df={mc['student_t_df']}) vs. Gaussian Monte Carlo (1-Year)"
            data-zh="7. 10,000 条相关多元 Student-t（自由度 {mc['student_t_df']}）厚尾 vs. 正态蒙特卡洛 1 年模拟">7. 10,000-Path Correlated Student-t (df={mc['student_t_df']}) vs. Gaussian Monte Carlo (1-Year)</h2>
        <div class="desc" data-en="Variance-matched correlated paths expose short-horizon Basel 10-day tail severity (+76 to +90 bps higher 99% CVaR under fat tails) alongside 1-year CLT wealth cones."
             data-zh="在完全相同的均值与协方差矩阵下对比厚尾 Student-t 与高斯模拟：10 日巴塞尔监管期下厚尾 99% CVaR 显著高出 76–90 bps，而 1 年期受中心极限定理影响收敛。">Variance-matched correlated paths expose short-horizon Basel 10-day tail severity (+76 to +90 bps higher 99% CVaR under fat tails) alongside 1-year CLT wealth cones.</div>
      </div>
      <div style="display:flex;gap:8px;align-items:center">
        <select id="mc-select" onchange="renderMCChart()">{strat_options_html}</select>
      </div>
    </div>
    <svg id="svg-mc" class="chart" viewBox="0 0 1180 295"></svg>
    <div class="mc-stats-grid" id="mc-stats"></div>
  </div>

  <!-- Section 7: Historical Crisis Replay & Hypothetical Factor Shocks -->
  <div id="sec-stress" class="card">
    <h2 data-en="8. Historical Crisis Stress-Test Replay (2022–2026) &amp; Hypothetical FRM Shocks"
        data-zh="8. 真实历史极端危机压力测试（2022–2026）与假设宏观因子冲击">8. Historical Crisis Stress-Test Replay (2022&ndash;2026) &amp; Hypothetical FRM Shocks</h2>
    <div class="desc" data-en="Evaluates structural resilience across five distinct real market drawdowns (rate hikes, yield surge, yen carry unwind, tariff shock, Q4 2026 pullback) plus forward-looking macro scenarios."
         data-zh="在近五年 5 轮不同性质的真实崩盘窗口（加息股债双杀、美债破 5%、日元平仓、关税冲击、2026 Q4 股金共振回调）及 3 个前瞻压力场景下检验 6 大模型韧性。">Evaluates structural resilience across five distinct real market drawdowns (rate hikes, yield surge, yen carry unwind, tariff shock, Q4 2026 pullback) plus forward-looking macro scenarios.</div>
    <div style="overflow-x:auto;margin-bottom:18px">
      <table>
        <thead>
          <tr>
            <th class="left">Real Historical Stress Episode</th>
            <th>SPY</th><th>TLT</th><th>GLD</th>
            <th>1/N</th><th>GMVP</th><th>MaxSR</th><th>ERC</th><th>HRP</th><th>BL</th>
          </tr>
        </thead>
        <tbody>{"".join(hist_stress_rows)}</tbody>
      </table>
    </div>
    <div style="overflow-x:auto">
      <table>
        <thead>
          <tr>
            <th class="left">Hypothetical FRM Instantaneous Factor Shock</th>
            <th>1/N</th><th>GMVP</th><th>MaxSR</th><th>ERC</th><th>HRP</th><th>BL</th>
          </tr>
        </thead>
        <tbody>{"".join(hypo_stress_rows)}</tbody>
      </table>
    </div>
  </div>

  <!-- Section 8: Black-Litterman + Dynamic Weight Evolution + Correlation & Risk Contrib -->
  <div id="sec-bl" class="grid-2">
    <div class="card">
      <h2 data-en="9. Black-Litterman Equilibrium Prior vs. Bayesian Posterior"
          data-zh="9. Black-Litterman 市场均衡先验 vs. 贝叶斯后验收益拆解">9. Black-Litterman Equilibrium Prior vs. Bayesian Posterior</h2>
      <div class="desc" data-en="δ = {bl['risk_aversion']}, τ = {bl['tau']}. Blends global multi-asset cap-weight equilibrium with explicit macro views without Markowitz corner blowups."
           data-zh="风险厌恶系数 δ = {bl['risk_aversion']}、先验不确定性 τ = {bl['tau']}。将市场均衡隐含收益与宏观主观观点贝叶斯融合，彻底消除马科维茨极端集中仓位。">&delta; = {bl['risk_aversion']}, &tau; = {bl['tau']}. Blends global multi-asset cap-weight equilibrium with explicit macro views without Markowitz corner blowups.</div>
      <table>
        <thead>
          <tr><th class="left">Asset</th><th>Mkt Prior W</th><th>Equil. Return</th><th>BL Posterior</th><th>Shift</th><th>BL Weight</th></tr>
        </thead>
        <tbody>{"".join(bl_rows)}</tbody>
      </table>
      <div style="margin-top:12px;font-size:11.5px;color:var(--muted);line-height:1.6">
        <strong style="color:#cbd5e1">Active Views (P, Q):</strong><br>
        {"<br>".join(f"&bull; {v['label']} (conf={v['confidence']:.0%})" for v in bl["views"])}
      </div>
      <div style="margin-top:10px;font-size:11.5px;color:var(--muted)">
        <strong style="color:#c4b5fd">HRP Quasi-Diagonal Cluster Leaf Order:</strong>
        {" &rarr; ".join(data["hrp_tree"]["leaf_order_tickers"])}
      </div>
    </div>
    <div class="card">
      <div class="card-head">
        <div>
          <h2 data-en="10. Walk-Forward Quarterly Weight Evolution"
              data-zh="10. 样本外季度动态调仓权重演变图">10. Walk-Forward Quarterly Weight Evolution</h2>
          <div class="desc" data-en="Inspect how each model dynamically rotates across asset classes over 16 out-of-sample quarters."
               data-zh="切换模型查看 2022–2026 共 16 个季度样本外滚动再平衡的真实资产轮动轨迹。">Inspect how each model dynamically rotates across asset classes over 16 out-of-sample quarters.</div>
        </div>
        <select id="wf-w-select" onchange="renderWeightHistory()">{wf_weight_options_html}</select>
      </div>
      <svg id="svg-whist" class="chart" viewBox="0 0 600 280"></svg>
      <div class="legend" id="legend-whist"></div>
    </div>
  </div>

  <div class="grid-2">
    <div class="card">
      <h2 data-en="11. Full-Sample Weights &amp; Euler Risk Contributions"
          data-zh="11. 全样本静态最优权重与欧拉风险贡献分解">11. Full-Sample Weights &amp; Euler Risk Contributions</h2>
      <div class="desc" data-en="Compare capital weights across all 6 strategies (hover bars below for exact risk budget share)."
           data-zh="对比六大模型的资金配置权重与各资产的边际风险贡献占比。">Compare capital weights across all 6 strategies (hover bars below for exact risk budget share).</div>
      <div style="overflow-x:auto;margin-bottom:14px">
        <table>
          <thead><tr><th class="left">Strategy</th>{"".join(f"<th>{t}</th>" for t in tickers)}</tr></thead>
          <tbody>{"".join(weight_rows)}</tbody>
        </table>
      </div>
      <svg id="svg-rc" class="chart" viewBox="0 0 600 210"></svg>
    </div>
    <div class="card">
      <h2 data-en="12. Cross-Asset 5-Year Correlation Matrix"
          data-zh="12. 跨资产五年收益率相关性热力矩阵">12. Cross-Asset 5-Year Correlation Matrix</h2>
      <div class="desc" data-en="Low correlation between Equities, US Treasuries (TLT), and Gold (GLD) underpins both Risk Parity &amp; HRP clustering."
           data-zh="美股/欧股/新兴市场内部高相关，而与长债 TLT 及黄金 GLD 相关性极低，构成 HRP 层次聚类与风险平价分散化的数学基础。">Low correlation between Equities, US Treasuries (TLT), and Gold (GLD) underpins both Risk Parity &amp; HRP clustering.</div>
      <table class="corr-table">
        <thead><tr>{corr_head}</tr></thead>
        <tbody>{"".join(corr_rows)}</tbody>
      </table>
    </div>
  </div>

  <!-- Section 9: Methodology & Interview Cheatsheet -->
  <div id="sec-math" class="card">
    <h2 data-en="13. Core Financial Engineering &amp; FRM Interview Methodology Reference"
        data-zh="13. 核心金融工程与 FRM 面试数学公式速查">13. Core Financial Engineering &amp; FRM Interview Methodology Reference</h2>
    <div class="formula-grid">
      <div class="fbox">
        <h3>Black-Litterman Posterior (He &amp; Litterman, 1999)</h3>
        <code>Pi = delta * Sigma * w_mkt
mu_BL = [(tau*Sigma)^-1 + P^T Omega^-1 P]^-1 * [(tau*Sigma)^-1 Pi + P^T Omega^-1 Q]</code>
        Reverse-optimizes market equilibrium prior Pi, then updates via Bayes' rule with investor views (P, Q) weighted by precision Omega^-1.
      </div>
      <div class="fbox">
        <h3>Hierarchical Risk Parity (López de Prado, 2016)</h3>
        <code>d_ij = sqrt(0.5 * (1 - rho_ij))
alpha = 1 - V_left / (V_left + V_right)</code>
        Uses Ward hierarchical clustering + quasi-diagonalization + recursive inverse-variance bisection — completely avoids unstable covariance inversion.
      </div>
      <div class="fbox">
        <h3>Euler Risk Parity (ERC)</h3>
        <code>RC_i = w_i * (Sigma * w)_i / sigma_p
min sum_i (RC_i / sigma_p - 1/N)^2</code>
        By Euler's theorem for homogeneous degree-1 functions, sum(RC_i) = sigma_p exactly; equalizes risk budget rather than dollar weight.
      </div>
      <div class="fbox">
        <h3>Kupiec POF &amp; Basel III Traffic Light</h3>
        <code>LR_POF = -2 ln[(1-p)^(T-x) p^x / ((1-p_hat)^(T-x) p_hat^x)] ~ Chi2(1)</code>
        Tests if observed VaR exceptions match nominal tail rate p. Basel III maps 250-day 99% exceptions to Green (&le;4), Yellow (5&ndash;9), or Red (&ge;10).
      </div>
      <div class="fbox">
        <h3>Multivariate Student-t Fat-Tail Simulation</h3>
        <code>r_t = mu + (Z * L_t^T) / sqrt(W),  W ~ Chi2(nu)/nu
L_t * L_t^T = ((nu - 2) / nu) * Sigma</code>
        Shared chi-square mixing factor W induces simultaneous cross-asset tail co-movements while preserving the exact daily covariance matrix Sigma.
      </div>
      <div class="fbox">
        <h3>Coherent Tail Risk (CVaR / Expected Shortfall)</h3>
        <code>CVaR_alpha = -E[R_p | R_p &lt;= -VaR_alpha]</code>
        Satisfies sub-additivity (diversification never increases risk) and captures extreme tail severity mandated by Basel III FRTB.
      </div>
    </div>
  </div>
</div>

<script>
const DATA = {json.dumps(data, separators=(",", ":"))};
const COLORS = {json.dumps(STRAT_COLORS)};
const SHORT = {json.dumps(STRAT_SHORT)};
const ASSET_COLORS = Object.fromEntries(DATA.assets.map(a => [a.ticker, a.color]));
const tip = document.getElementById('tooltip');
let currentLang = 'en';
let hiddenNavStrats = new Set();

function toggleLang() {{
  currentLang = currentLang === 'en' ? 'zh' : 'en';
  document.querySelectorAll('[data-en]').forEach(node => {{
    node.textContent = node.getAttribute('data-' + currentLang);
  }});
}}

function showTip(e, html) {{
  tip.innerHTML = html;
  tip.style.opacity = '1';
  const x = Math.min(window.innerWidth - 290, e.clientX + 14);
  const y = Math.max(12, e.clientY - 14);
  tip.style.left = x + 'px';
  tip.style.top = y + 'px';
}}
function hideTip() {{ tip.style.opacity = '0'; }}

function el(tag, attrs, text) {{
  const n = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(attrs || {{}})) n.setAttribute(k, v);
  if (text !== undefined) n.textContent = text;
  return n;
}}

// =========================================================================
// 1. Efficient Frontier + Live Sandbox Crosshair
// =========================================================================
let efScaler = null;
function renderFrontier() {{
  const svg = document.getElementById('svg-ef');
  svg.innerHTML = '';
  const W = 600, H = 355, pad = {{ l: 52, r: 22, t: 18, b: 40 }};
  const allV = DATA.monte_carlo.map(p => p.vol).concat(DATA.efficient_frontier.map(p => p.vol)).concat(DATA.assets.map(a => a.ann_vol));
  const allR = DATA.monte_carlo.map(p => p.ret).concat(DATA.efficient_frontier.map(p => p.ret)).concat(DATA.assets.map(a => a.ann_return));
  const minV = Math.max(0, Math.min(...allV) - 0.015), maxV = Math.max(...allV) + 0.018;
  const minR = Math.min(...allR) - 0.02, maxR = Math.max(...allR) + 0.02;
  const sx = v => pad.l + (v - minV) / (maxV - minV) * (W - pad.l - pad.r);
  const sy = r => H - pad.b - (r - minR) / (maxR - minR) * (H - pad.t - pad.b);
  efScaler = {{ sx, sy, minV, maxV, minR, maxR }};

  for (let i = 0; i <= 4; i++) {{
    const r = minR + (maxR - minR) * i / 4, y = sy(r);
    svg.appendChild(el('line', {{ x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: '#1e293b' }}));
    svg.appendChild(el('text', {{ x: pad.l - 8, y: y + 4, 'text-anchor': 'end', fill: '#94a3b8', 'font-size': 11 }}, (r * 100).toFixed(0) + '%'));
  }}
  for (let i = 0; i <= 4; i++) {{
    const v = minV + (maxV - minV) * i / 4, x = sx(v);
    svg.appendChild(el('line', {{ x1: x, y1: pad.t, x2: x, y2: H - pad.b, stroke: '#1e293b' }}));
    svg.appendChild(el('text', {{ x: x, y: H - pad.b + 16, 'text-anchor': 'middle', fill: '#94a3b8', 'font-size': 11 }}, (v * 100).toFixed(0) + '%'));
  }}
  svg.appendChild(el('text', {{ x: W / 2, y: H - 6, 'text-anchor': 'middle', fill: '#94a3b8', 'font-size': 11 }}, 'Annualized Volatility'));

  DATA.monte_carlo.forEach(p => {{
    const u = Math.max(0, Math.min(1, (p.sharpe + 0.2) / 1.4));
    const col = `hsl(${{220 - u * 120}}, 80%, 58%)`;
    svg.appendChild(el('circle', {{ cx: sx(p.vol).toFixed(1), cy: sy(p.ret).toFixed(1), r: 2.0, fill: col, opacity: 0.4 }}));
  }});

  const d = DATA.efficient_frontier.map((p, i) => (i ? 'L' : 'M') + sx(p.vol).toFixed(1) + ' ' + sy(p.ret).toFixed(1)).join(' ');
  svg.appendChild(el('path', {{ d, fill: 'none', stroke: '#38bdf8', 'stroke-width': 2.5 }}));

  DATA.assets.forEach(a => {{
    const cx = sx(a.ann_vol), cy = sy(a.ann_return);
    const dot = el('circle', {{ cx, cy, r: 4.2, fill: a.color, opacity: 0.9, style: 'cursor:pointer' }});
    dot.addEventListener('mousemove', e => showTip(e, `<strong>${{a.ticker}}</strong> (${{a.name}})<br>Return: ${{(a.ann_return*100).toFixed(2)}}% &middot; Vol: ${{(a.ann_vol*100).toFixed(2)}}%`));
    dot.addEventListener('mouseleave', hideTip);
    svg.appendChild(dot);
    svg.appendChild(el('text', {{ x: cx + 6, y: cy + 4, fill: '#cbd5e1', 'font-size': 10 }}, a.ticker));
  }});

  const leg = document.getElementById('legend-ef');
  leg.innerHTML = '';
  DATA.meta.strategies.forEach(name => {{
    const p = DATA.full_sample[name];
    const cx = sx(p.volatility), cy = sy(p.expected_return);
    const c = el('circle', {{ cx, cy, r: 6.5, fill: COLORS[name], stroke: '#ffffff', 'stroke-width': 1.8, style: 'cursor:pointer' }});
    c.addEventListener('mousemove', e => showTip(e, `<strong>${{name}}</strong><br>Return: ${{(p.expected_return*100).toFixed(2)}}% &middot; Vol: ${{(p.volatility*100).toFixed(2)}}%<br>Sharpe: ${{p.sharpe.toFixed(2)}}`));
    c.addEventListener('mouseleave', hideTip);
    svg.appendChild(c);
    leg.innerHTML += `<span><span class="dot" style="background:${{COLORS[name]}}"></span>${{SHORT[name]}}</span>`;
  }});

  // Sandbox live marker group
  const gSb = el('g', {{ id: 'ef-sandbox-marker' }});
  gSb.appendChild(el('circle', {{ id: 'ef-sb-ring', r: 12, fill: 'none', stroke: '#ffffff', 'stroke-width': 1.5, 'stroke-dasharray': '3 3', opacity: 0.85 }}));
  gSb.appendChild(el('circle', {{ id: 'ef-sb-dot', r: 5.5, fill: '#ffffff', stroke: '#0ea5e9', 'stroke-width': 2.2 }}));
  svg.appendChild(gSb);
  leg.innerHTML += `<span><span class="dot" style="background:#fff;border:1.5px solid #0ea5e9"></span>Sandbox</span>`;
}}

function moveSandboxMarker(vol, ret) {{
  if (!efScaler) return;
  const cx = Math.max(54, Math.min(578, efScaler.sx(vol)));
  const cy = Math.max(18, Math.min(315, efScaler.sy(ret)));
  document.getElementById('ef-sb-ring').setAttribute('cx', cx.toFixed(1));
  document.getElementById('ef-sb-ring').setAttribute('cy', cy.toFixed(1));
  document.getElementById('ef-sb-dot').setAttribute('cx', cx.toFixed(1));
  document.getElementById('ef-sb-dot').setAttribute('cy', cy.toFixed(1));
}}

// =========================================================================
// 2. Out-of-Sample NAV Curves (Interactive Toggle + Crosshair Hover)
// =========================================================================
function renderNav() {{
  const svg = document.getElementById('svg-nav');
  svg.innerHTML = '';
  const W = 600, H = 355, pad = {{ l: 50, r: 28, t: 18, b: 38 }};
  const wf = DATA.walk_forward;
  const N = wf.plot_dates.length;
  const activeStrats = DATA.meta.strategies.filter(s => !hiddenNavStrats.has(s));
  const useStrats = activeStrats.length ? activeStrats : DATA.meta.strategies;
  const allVals = useStrats.flatMap(s => wf.strategies[s].nav_curve);
  const minY = Math.min(...allVals) * 0.97, maxY = Math.max(...allVals) * 1.03;
  const sx = i => pad.l + (i / (N - 1)) * (W - pad.l - pad.r);
  const sy = v => H - pad.b - (v - minY) / (maxY - minY) * (H - pad.t - pad.b);

  for (let i = 0; i <= 4; i++) {{
    const v = minY + (maxY - minY) * i / 4, y = sy(v);
    svg.appendChild(el('line', {{ x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: '#1e293b' }}));
    svg.appendChild(el('text', {{ x: pad.l - 8, y: y + 4, 'text-anchor': 'end', fill: '#94a3b8', 'font-size': 11 }}, '$' + v.toFixed(2)));
  }}
  for (let i = 0; i < 5; i++) {{
    const idx = Math.round(i * (N - 1) / 4);
    svg.appendChild(el('text', {{ x: sx(idx), y: H - pad.b + 18, 'text-anchor': 'middle', fill: '#94a3b8', 'font-size': 11 }}, wf.plot_dates[idx].slice(0, 7)));
  }}

  useStrats.forEach(name => {{
    const s = wf.strategies[name];
    const d = s.nav_curve.map((v, i) => (i ? 'L' : 'M') + sx(i).toFixed(1) + ' ' + sy(v).toFixed(1)).join(' ');
    const lw = (name.includes('Black-Litterman') || name.includes('HRP') || name.includes('Risk Parity')) ? 2.5 : 1.7;
    svg.appendChild(el('path', {{ d, fill: 'none', stroke: COLORS[name], 'stroke-width': lw }}));
  }});

  // Hover crosshair overlay
  const vline = el('line', {{ x1: pad.l, y1: pad.t, x2: pad.l, y2: H - pad.b, stroke: '#64748b', 'stroke-dasharray': '4 3', opacity: 0 }});
  svg.appendChild(vline);
  const overlay = el('rect', {{ x: pad.l, y: pad.t, width: W - pad.l - pad.r, height: H - pad.t - pad.b, fill: 'transparent', style: 'cursor:crosshair' }});
  overlay.addEventListener('mousemove', e => {{
    const rect = svg.getBoundingClientRect();
    const relX = (e.clientX - rect.left) / rect.width * W;
    const idx = Math.max(0, Math.min(N - 1, Math.round((relX - pad.l) / (W - pad.l - pad.r) * (N - 1))));
    vline.setAttribute('x1', sx(idx)); vline.setAttribute('x2', sx(idx)); vline.setAttribute('opacity', '0.8');
    let html = `<strong>${{wf.plot_dates[idx]}}</strong><br>`;
    useStrats.forEach(name => {{
      const v = wf.strategies[name].nav_curve[idx];
      html += `<span style="color:${{COLORS[name]}}">&#9679;</span> ${{SHORT[name]}}: <strong>$${{v.toFixed(3)}}</strong><br>`;
    }});
    showTip(e, html);
  }});
  overlay.addEventListener('mouseleave', () => {{ vline.setAttribute('opacity', '0'); hideTip(); }});
  svg.appendChild(overlay);

  const leg = document.getElementById('legend-nav');
  leg.innerHTML = '';
  DATA.meta.strategies.forEach(name => {{
    const lastV = wf.strategies[name].nav_curve.slice(-1)[0];
    const span = document.createElement('span');
    span.className = 'leg-item' + (hiddenNavStrats.has(name) ? ' off' : '');
    span.innerHTML = `<span class="dot" style="background:${{COLORS[name]}}"></span>${{SHORT[name]}} ($${{lastV.toFixed(2)}})`;
    span.onclick = () => {{
      if (hiddenNavStrats.has(name)) hiddenNavStrats.delete(name);
      else hiddenNavStrats.add(name);
      renderNav();
    }};
    leg.appendChild(span);
  }});
}}

// =========================================================================
// 3. LIVE CLIENT-SIDE QUANT PORTFOLIO SANDBOX
// =========================================================================
const SB = DATA.sandbox;
const sbWeights = [1/6, 1/6, 1/6, 1/6, 1/6, 1/6];

function initSandbox() {{
  const pRow = document.getElementById('sandbox-presets');
  DATA.meta.strategies.forEach(name => {{
    const btn = document.createElement('button');
    btn.className = 'preset-btn' + (name === 'Black-Litterman (BL)' ? ' active' : '');
    btn.textContent = SHORT[name];
    btn.onclick = () => {{
      document.querySelectorAll('#sandbox-presets .preset-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      const wObj = DATA.full_sample[name].weights;
      SB.tickers.forEach((t, i) => {{ sbWeights[i] = wObj[t]; }});
      syncSlidersFromWeights();
      updateSandbox();
    }};
    pRow.appendChild(btn);
  }});

  const sDiv = document.getElementById('sandbox-sliders');
  SB.tickers.forEach((t, i) => {{
    const row = document.createElement('div');
    row.className = 'slider-row';
    row.innerHTML = `
      <label style="color:${{ASSET_COLORS[t]}}">${{t}}</label>
      <input type="range" id="sl-${{i}}" min="0" max="100" step="0.5" value="16.7" oninput="onSliderChange(${{i}}, this.value)" />
      <div class="slider-val" id="slv-${{i}}">16.7%</div>`;
    sDiv.appendChild(row);
  }});

  // Default to Black-Litterman preset
  const blW = DATA.full_sample['Black-Litterman (BL)'].weights;
  SB.tickers.forEach((t, i) => {{ sbWeights[i] = blW[t]; }});
  syncSlidersFromWeights();
  updateSandbox();
}}

function syncSlidersFromWeights() {{
  const sum = sbWeights.reduce((a, b) => a + b, 0) || 1;
  SB.tickers.forEach((_, i) => {{
    const pct = (sbWeights[i] / sum) * 100;
    document.getElementById('sl-' + i).value = pct.toFixed(1);
    document.getElementById('slv-' + i).textContent = pct.toFixed(1) + '%';
  }});
}}

function onSliderChange(idx, val) {{
  sbWeights[idx] = Math.max(0, parseFloat(val) / 100.0);
  document.querySelectorAll('#sandbox-presets .preset-btn').forEach(b => b.classList.remove('active'));
  updateSandbox();
}}

function normalizeSliders() {{
  const sum = sbWeights.reduce((a, b) => a + b, 0);
  if (sum <= 0) SB.tickers.forEach((_, i) => sbWeights[i] = 1 / SB.tickers.length);
  else SB.tickers.forEach((_, i) => sbWeights[i] /= sum);
  syncSlidersFromWeights();
  updateSandbox();
}}

function updateSandbox() {{
  const sum = sbWeights.reduce((a, b) => a + b, 0);
  const w = sum > 1e-9 ? sbWeights.map(x => x / sum) : SB.tickers.map(() => 1 / SB.tickers.length);
  SB.tickers.forEach((_, i) => {{
    document.getElementById('slv-' + i).textContent = (w[i] * 100).toFixed(1) + '%';
  }});

  const cap = Math.max(1000, parseFloat(document.getElementById('sb-capital').value) || 100000);
  const conf = parseFloat(document.getElementById('sb-conf').value);
  const alpha = 1 - conf;
  const zVal = conf > 0.97 ? -2.32635 : -1.64485;

  // Expected Return, Ann Volatility, Euler Risk Contribution
  let annRet = 0;
  for (let i = 0; i < w.length; i++) annRet += w[i] * SB.mu_ann[i];
  const covW = w.map((_, i) => SB.cov_ann[i].reduce((acc, c, j) => acc + c * w[j], 0));
  const portVar = Math.max(1e-12, w.reduce((acc, wi, i) => acc + wi * covW[i], 0));
  const annVol = Math.sqrt(portVar);
  const sharpe = (annRet - DATA.meta.rf_annual) / annVol;
  const rcPct = w.map((wi, i) => (wi * covW[i]) / portVar);

  // Beta vs SPY (ticker 0)
  const covWithSpy = SB.cov_ann[0].reduce((acc, c, j) => acc + c * w[j], 0);
  const betaSpy = covWithSpy / Math.max(1e-12, SB.cov_ann[0][0]);

  // Exact Historical VaR & CVaR across all 1,254 real daily returns
  const mat = SB.daily_returns;
  const nDays = mat.length;
  const pRets = new Float64Array(nDays);
  let meanD = 0;
  for (let d = 0; d < nDays; d++) {{
    const row = mat[d];
    let r = 0;
    for (let j = 0; j < w.length; j++) r += row[j] * w[j];
    pRets[d] = r;
    meanD += r;
  }}
  meanD /= nDays;
  let varD = 0;
  for (let d = 0; d < nDays; d++) varD += (pRets[d] - meanD) ** 2;
  const stdD = Math.sqrt(varD / (nDays - 1));
  const paramVaR = -(meanD + zVal * stdD);

  const sorted = Array.from(pRets).sort((a, b) => a - b);
  const qIdx = Math.max(0, Math.floor(alpha * nDays));
  const histVaR = -sorted[qIdx];
  let tailSum = 0;
  for (let k = 0; k <= qIdx; k++) tailSum += sorted[k];
  const histCVaR = -(tailSum / (qIdx + 1));
  const basel10dCVaR = histCVaR * Math.sqrt(10);

  const fmtUSD = x => '$' + Math.round(x).toLocaleString('en-US');
  document.getElementById('sb-kpis').innerHTML = `
    <div class="sb-kpi"><div class="l">Exp. Return</div><div class="v pos">${{(annRet*100).toFixed(2)}}%</div><div class="s">Beta vs SPY: ${{betaSpy.toFixed(2)}}</div></div>
    <div class="sb-kpi"><div class="l">Ann. Volatility</div><div class="v">${{(annVol*100).toFixed(2)}}%</div><div class="s">Sharpe: <strong style="color:var(--accent)">${{sharpe.toFixed(2)}}</strong></div></div>
    <div class="sb-kpi"><div class="l">1D Hist VaR (${{(conf*100).toFixed(0)}}%)</div><div class="v warn">${{(histVaR*100).toFixed(2)}}%</div><div class="s">${{fmtUSD(cap * histVaR)}} / day</div></div>
    <div class="sb-kpi"><div class="l">1D Norm VaR (${{(conf*100).toFixed(0)}}%)</div><div class="v muted">${{(paramVaR*100).toFixed(2)}}%</div><div class="s">Fat-tail gap: ${{((histVaR-paramVaR)*10000).toFixed(0)}} bps</div></div>
    <div class="sb-kpi"><div class="l">1D Tail CVaR (${{(conf*100).toFixed(0)}}%)</div><div class="v neg">${{(histCVaR*100).toFixed(2)}}%</div><div class="s">${{fmtUSD(cap * histCVaR)}} expected loss</div></div>
    <div class="sb-kpi"><div class="l">10D Basel Scale CVaR</div><div class="v neg">${{(basel10dCVaR*100).toFixed(2)}}%</div><div class="s">${{fmtUSD(cap * basel10dCVaR)}} (&#8730;10 horizon)</div></div>
  `;

  document.getElementById('sb-rc-bars').innerHTML = SB.tickers.map((t, i) => `
    <div class="rc-mini-row">
      <strong style="color:${{ASSET_COLORS[t]}}">${{t}}</strong>
      <div class="rc-track">
        <div class="rc-fill-w" style="width:${{Math.min(100, w[i]*100).toFixed(1)}}%"></div>
        <div class="rc-fill-r" style="width:${{Math.min(100, Math.max(0, rcPct[i]*100)).toFixed(1)}}%"></div>
      </div>
      <span style="text-align:right;font-variant-numeric:tabular-nums">W ${{(w[i]*100).toFixed(0)}}% &middot; <span style="color:#f472b6">RC ${{(rcPct[i]*100).toFixed(0)}}%</span></span>
    </div>
  `).join('');

  moveSandboxMarker(annVol, annRet);
}}

// =========================================================================
// 4. Drawdown Curves
// =========================================================================
(function() {{
  const svg = document.getElementById('svg-dd');
  const W = 600, H = 300, pad = {{ l: 50, r: 24, t: 16, b: 34 }};
  const wf = DATA.walk_forward, N = wf.plot_dates.length;
  const minDD = Math.min(...DATA.meta.strategies.flatMap(s => wf.strategies[s].dd_curve)) * 1.1;
  const sx = i => pad.l + (i / (N - 1)) * (W - pad.l - pad.r);
  const sy = v => pad.t + (0 - v) / (0 - minDD) * (H - pad.t - pad.b);

  for (let i = 0; i <= 4; i++) {{
    const v = minDD * i / 4, y = sy(v);
    svg.appendChild(el('line', {{ x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: '#1e293b' }}));
    svg.appendChild(el('text', {{ x: pad.l - 8, y: y + 4, 'text-anchor': 'end', fill: '#94a3b8', 'font-size': 11 }}, (v * 100).toFixed(0) + '%'));
  }}
  for (let i = 0; i < 5; i++) {{
    const idx = Math.round(i * (N - 1) / 4);
    svg.appendChild(el('text', {{ x: sx(idx), y: H - pad.b + 18, 'text-anchor': 'middle', fill: '#94a3b8', 'font-size': 11 }}, wf.plot_dates[idx].slice(0, 7)));
  }}
  DATA.meta.strategies.forEach(name => {{
    const s = wf.strategies[name];
    const d = s.dd_curve.map((v, i) => (i ? 'L' : 'M') + sx(i).toFixed(1) + ' ' + sy(v).toFixed(1)).join(' ');
    if (name.includes('HRP')) {{
      const area = d + ` L ${{sx(N-1).toFixed(1)}} ${{sy(0).toFixed(1)}} L ${{sx(0).toFixed(1)}} ${{sy(0).toFixed(1)}} Z`;
      svg.appendChild(el('path', {{ d: area, fill: COLORS[name], opacity: 0.14 }}));
    }}
    svg.appendChild(el('path', {{ d, fill: 'none', stroke: COLORS[name], 'stroke-width': name.includes('HRP') || name.includes('Black-Litterman') ? 2.2 : 1.5 }}));
  }});
}})();

// =========================================================================
// 5. Dynamic 60D Rolling Correlations
// =========================================================================
(function() {{
  const svg = document.getElementById('svg-regime');
  const W = 600, H = 300, pad = {{ l: 50, r: 22, t: 16, b: 34 }};
  const reg = DATA.dynamic_regimes, N = reg.dates.length;
  const sx = i => pad.l + (i / (N - 1)) * (W - pad.l - pad.r);
  const sy = v => H - pad.b - (v - (-0.8)) / 1.6 * (H - pad.t - pad.b);

  [-0.8, -0.4, 0, 0.4, 0.8].forEach(v => {{
    const y = sy(v);
    svg.appendChild(el('line', {{ x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: v === 0 ? '#64748b' : '#1e293b', 'stroke-dasharray': v === 0 ? '4 4' : '' }}));
    svg.appendChild(el('text', {{ x: pad.l - 8, y: y + 4, 'text-anchor': 'end', fill: '#94a3b8', 'font-size': 11 }}, v.toFixed(1)));
  }});
  for (let i = 0; i < 5; i++) {{
    const idx = Math.round(i * (N - 1) / 4);
    svg.appendChild(el('text', {{ x: sx(idx), y: H - pad.b + 18, 'text-anchor': 'middle', fill: '#94a3b8', 'font-size': 11 }}, reg.dates[idx].slice(0, 7)));
  }}
  const dTlt = reg.corr_spy_tlt.map((v, i) => (i ? 'L' : 'M') + sx(i).toFixed(1) + ' ' + sy(v).toFixed(1)).join(' ');
  const dGld = reg.corr_spy_gld.map((v, i) => (i ? 'L' : 'M') + sx(i).toFixed(1) + ' ' + sy(v).toFixed(1)).join(' ');
  svg.appendChild(el('path', {{ d: dTlt, fill: 'none', stroke: '#34d399', 'stroke-width': 2.2 }}));
  svg.appendChild(el('path', {{ d: dGld, fill: 'none', stroke: '#fbbf24', 'stroke-width': 2.2 }}));

  const overlay = el('rect', {{ x: pad.l, y: pad.t, width: W - pad.l - pad.r, height: H - pad.t - pad.b, fill: 'transparent', style: 'cursor:crosshair' }});
  overlay.addEventListener('mousemove', e => {{
    const rect = svg.getBoundingClientRect();
    const relX = (e.clientX - rect.left) / rect.width * W;
    const idx = Math.max(0, Math.min(N - 1, Math.round((relX - pad.l) / (W - pad.l - pad.r) * (N - 1))));
    showTip(e, `<strong>${{reg.dates[idx]}} (60D Rolling)</strong><br>Corr(SPY, TLT): <strong>${{reg.corr_spy_tlt[idx].toFixed(2)}}</strong><br>Corr(SPY, GLD): <strong>${{reg.corr_spy_gld[idx].toFixed(2)}}</strong><br>SPY Vol: ${{(reg.vol_spy[idx]*100).toFixed(1)}}% &middot; HRP Vol: ${{(reg.vol_hrp[idx]*100).toFixed(1)}}%`);
  }});
  overlay.addEventListener('mouseleave', hideTip);
  svg.appendChild(overlay);
}})();

// =========================================================================
// 6. Causal 99% VaR Backtest Chart
// =========================================================================
function renderVaRChart() {{
  const sname = document.getElementById('vb-select').value;
  const ser = DATA.var_backtest.chart_series[sname];
  const svg = document.getElementById('svg-var');
  svg.innerHTML = '';
  const W = 1180, H = 285, pad = {{ l: 54, r: 24, t: 18, b: 34 }};
  const N = ser.dates.length;
  const allY = ser.ret.concat(ser.neg_h99).concat(ser.neg_p99);
  const minY = Math.min(...allY) * 1.12, maxY = Math.max(...allY) * 1.12;
  const sx = i => pad.l + (i / (N - 1)) * (W - pad.l - pad.r);
  const sy = v => H - pad.b - (v - minY) / (maxY - minY) * (H - pad.t - pad.b);

  for (let i = 0; i <= 4; i++) {{
    const v = minY + (maxY - minY) * i / 4, y = sy(v);
    svg.appendChild(el('line', {{ x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: '#1e293b' }}));
    svg.appendChild(el('text', {{ x: pad.l - 8, y: y + 4, 'text-anchor': 'end', fill: '#94a3b8', 'font-size': 11 }}, (v * 100).toFixed(1) + '%'));
  }}
  svg.appendChild(el('line', {{ x1: pad.l, y1: sy(0), x2: W - pad.r, y2: sy(0), stroke: '#475569' }}));
  for (let i = 0; i < 6; i++) {{
    const idx = Math.round(i * (N - 1) / 5);
    svg.appendChild(el('text', {{ x: sx(idx), y: H - pad.b + 18, 'text-anchor': 'middle', fill: '#94a3b8', 'font-size': 11 }}, ser.dates[idx].slice(0, 7)));
  }}

  const barW = Math.max(1.2, (W - pad.l - pad.r) / N * 0.78);
  const y0 = sy(0);
  ser.ret.forEach((r, i) => {{
    const x = sx(i) - barW / 2, y = sy(r);
    const h = Math.max(0.8, Math.abs(y - y0));
    svg.appendChild(el('rect', {{ x: x.toFixed(1), y: Math.min(y, y0).toFixed(1), width: barW.toFixed(1), height: h.toFixed(1), fill: r >= 0 ? '#34d399' : '#64748b', opacity: 0.7 }}));
  }});

  const dH = ser.neg_h99.map((v, i) => (i ? 'L' : 'M') + sx(i).toFixed(1) + ' ' + sy(v).toFixed(1)).join(' ');
  const dP = ser.neg_p99.map((v, i) => (i ? 'L' : 'M') + sx(i).toFixed(1) + ' ' + sy(v).toFixed(1)).join(' ');
  svg.appendChild(el('path', {{ d: dH, fill: 'none', stroke: '#38bdf8', 'stroke-width': 2.0 }}));
  svg.appendChild(el('path', {{ d: dP, fill: 'none', stroke: '#f59e0b', 'stroke-width': 1.5, 'stroke-dasharray': '5 4' }}));

  ser.breach_h99.forEach((b, i) => {{
    if (b === 1) {{
      const dot = el('circle', {{ cx: sx(i).toFixed(1), cy: sy(ser.ret[i]).toFixed(1), r: 4.5, fill: '#fb7185', stroke: '#fff', 'stroke-width': 1.2, style: 'cursor:pointer' }});
      dot.addEventListener('mousemove', e => showTip(e, `<strong>VaR 99% Breach &middot; ${{ser.dates[i]}}</strong><br>Actual Daily Return: <strong style="color:#fb7185">${{(ser.ret[i]*100).toFixed(2)}}%</strong><br>Forecast Hist 99% VaR: ${{(ser.neg_h99[i]*100).toFixed(2)}}%<br>Forecast Gauss 99% VaR: ${{(ser.neg_p99[i]*100).toFixed(2)}}%`));
      dot.addEventListener('mouseleave', hideTip);
      svg.appendChild(dot);
    }}
  }});
}}

// =========================================================================
// 7. 10,000-Path Student-t vs Gaussian Monte Carlo Fan Chart
// =========================================================================
function renderMCChart() {{
  const sname = document.getElementById('mc-select').value;
  const st = DATA.mc_simulation.strategies[sname].student_t;
  const sg = DATA.mc_simulation.strategies[sname].gaussian;
  const days = DATA.mc_simulation.milestone_days;
  const svg = document.getElementById('svg-mc');
  svg.innerHTML = '';
  const W = 1180, H = 295, pad = {{ l: 56, r: 28, t: 18, b: 36 }};
  const N = days.length;
  const minY = Math.min(...st.p5, ...sg.p5) * 0.96, maxY = Math.max(...st.p95, ...sg.p95) * 1.03;
  const sx = i => pad.l + (days[i] / 252) * (W - pad.l - pad.r);
  const sy = v => H - pad.b - (v - minY) / (maxY - minY) * (H - pad.t - pad.b);

  for (let i = 0; i <= 4; i++) {{
    const v = minY + (maxY - minY) * i / 4, y = sy(v);
    svg.appendChild(el('line', {{ x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: '#1e293b' }}));
    svg.appendChild(el('text', {{ x: pad.l - 8, y: y + 4, 'text-anchor': 'end', fill: '#94a3b8', 'font-size': 11 }}, '$' + v.toFixed(2)));
  }}
  [0, 63, 126, 189, 252].forEach(d => {{
    const x = pad.l + (d / 252) * (W - pad.l - pad.r);
    svg.appendChild(el('text', {{ x, y: H - pad.b + 18, 'text-anchor': 'middle', fill: '#94a3b8', 'font-size': 11 }}, 'Day ' + d));
  }});

  const bandPath = (hi, lo) =>
    hi.map((v, i) => (i ? 'L' : 'M') + sx(i).toFixed(1) + ' ' + sy(v).toFixed(1)).join(' ') + ' ' +
    lo.map((v, i) => 'L' + sx(N - 1 - i).toFixed(1) + ' ' + sy(lo[N - 1 - i]).toFixed(1)).join(' ') + ' Z';

  const col = COLORS[sname];
  svg.appendChild(el('path', {{ d: bandPath(st.p95, st.p5), fill: col, opacity: 0.16 }}));
  svg.appendChild(el('path', {{ d: bandPath(st.p75, st.p25), fill: col, opacity: 0.30 }}));
  svg.appendChild(el('line', {{ x1: pad.l, y1: sy(1.0), x2: W - pad.r, y2: sy(1.0), stroke: '#64748b', 'stroke-dasharray': '4 4' }}));

  const dMed = st.p50.map((v, i) => (i ? 'L' : 'M') + sx(i).toFixed(1) + ' ' + sy(v).toFixed(1)).join(' ');
  const dGP5 = sg.p5.map((v, i) => (i ? 'L' : 'M') + sx(i).toFixed(1) + ' ' + sy(v).toFixed(1)).join(' ');
  svg.appendChild(el('path', {{ d: dMed, fill: 'none', stroke: '#f8fafc', 'stroke-width': 2.6 }}));
  svg.appendChild(el('path', {{ d: dGP5, fill: 'none', stroke: '#f59e0b', 'stroke-width': 1.6, 'stroke-dasharray': '6 4' }}));

  const overlay = el('rect', {{ x: pad.l, y: pad.t, width: W - pad.l - pad.r, height: H - pad.t - pad.b, fill: 'transparent', style: 'cursor:crosshair' }});
  overlay.addEventListener('mousemove', e => {{
    const rect = svg.getBoundingClientRect();
    const relX = (e.clientX - rect.left) / rect.width * W;
    const frac = Math.max(0, Math.min(1, (relX - pad.l) / (W - pad.l - pad.r)));
    const idx = Math.round(frac * (N - 1));
    showTip(e, `<strong>${{SHORT[sname]}} &middot; Day ${{days[idx]}} (Student-t)</strong><br>P95 (Bull): $${{st.p95[idx].toFixed(3)}}<br>P50 (Median): <strong>$${{st.p50[idx].toFixed(3)}}</strong><br>P5 (Stress): <strong style="color:#fb7185">$${{st.p5[idx].toFixed(3)}}</strong><br>Gaussian P5: $${{sg.p5[idx].toFixed(3)}}`);
  }});
  overlay.addEventListener('mouseleave', hideTip);
  svg.appendChild(overlay);

  const gap10 = (st.cvar_99_10d - sg.cvar_99_10d) * 10000;
  document.getElementById('mc-stats').innerHTML = `
    <div class="mc-box"><div class="l">1Y Median Wealth (t)</div><div class="v pos">$${{st.median_wealth.toFixed(3)}}</div></div>
    <div class="mc-box"><div class="l">1Y Prob. of Loss</div><div class="v warn">${{(st.prob_loss*100).toFixed(1)}}%</div></div>
    <div class="mc-box"><div class="l">10D Basel 99% CVaR (t)</div><div class="v neg">${{(st.cvar_99_10d*100).toFixed(2)}}%</div></div>
    <div class="mc-box"><div class="l">10D Basel 99% CVaR (Gauss)</div><div class="v muted">${{(sg.cvar_99_10d*100).toFixed(2)}}%</div></div>
    <div class="mc-box"><div class="l">10D Fat-Tail Capital Gap</div><div class="v warn">+${{gap10.toFixed(0)}} bps</div></div>
    <div class="mc-box"><div class="l">1Y 99% Tail CVaR (t)</div><div class="v neg">${{(st.cvar_99_1y*100).toFixed(2)}}%</div></div>
  `;
}}

// =========================================================================
// 8. Quarterly Walk-Forward Weight Evolution Stacked Bar Chart
// =========================================================================
function renderWeightHistory() {{
  const sname = document.getElementById('wf-w-select').value;
  const svg = document.getElementById('svg-whist');
  svg.innerHTML = '';
  const W = 600, H = 280, pad = {{ l: 42, r: 16, t: 14, b: 36 }};
  const dates = DATA.walk_forward.rebal_dates;
  const hist = DATA.walk_forward.strategies[sname].weight_history;
  const tickers = DATA.meta.tickers;
  const N = dates.length;
  const barSlot = (W - pad.l - pad.r) / N;
  const barW = Math.max(10, barSlot * 0.72);
  const sy = v => H - pad.b - v * (H - pad.t - pad.b);

  [0, 0.25, 0.5, 0.75, 1.0].forEach(v => {{
    const y = sy(v);
    svg.appendChild(el('line', {{ x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: '#1e293b' }}));
    svg.appendChild(el('text', {{ x: pad.l - 6, y: y + 4, 'text-anchor': 'end', fill: '#94a3b8', 'font-size': 10 }}, (v * 100).toFixed(0) + '%'));
  }});

  hist.forEach((wVec, qi) => {{
    const x = pad.l + qi * barSlot + (barSlot - barW) / 2;
    let cum = 0;
    wVec.forEach((w, ti) => {{
      const yTop = sy(cum + w), yBot = sy(cum);
      const r = el('rect', {{ x: x.toFixed(1), y: yTop.toFixed(1), width: barW.toFixed(1), height: Math.max(0.5, yBot - yTop).toFixed(1), fill: ASSET_COLORS[tickers[ti]], opacity: 0.9, style: 'cursor:pointer' }});
      r.addEventListener('mousemove', e => {{
        const detail = tickers.map((tk, k) => `<span style="color:${{ASSET_COLORS[tk]}}">&#9679;</span> ${{tk}}: <strong>${{(wVec[k]*100).toFixed(1)}}%</strong>`).join('<br>');
        showTip(e, `<strong>${{SHORT[sname]}} &middot; ${{dates[qi]}}</strong><br>${{detail}}`);
      }});
      r.addEventListener('mouseleave', hideTip);
      svg.appendChild(r);
      cum += w;
    }});
    if (qi % 3 === 0 || qi === N - 1) {{
      svg.appendChild(el('text', {{ x: x + barW / 2, y: H - pad.b + 16, 'text-anchor': 'middle', fill: '#94a3b8', 'font-size': 9.5 }}, dates[qi].slice(2, 7)));
    }}
  }});

  document.getElementById('legend-whist').innerHTML = tickers.map(t => `<span><span class="dot" style="background:${{ASSET_COLORS[t]}}"></span>${{t}}</span>`).join('');
}}

// =========================================================================
// 9. Euler Risk Contribution Grouped Bar Chart
// =========================================================================
(function() {{
  const svg = document.getElementById('svg-rc');
  const W = 600, H = 210, pad = {{ l: 42, r: 14, t: 16, b: 30 }};
  const tickers = DATA.meta.tickers;
  const strats = ['Equal Weight (1/N)', 'Risk Parity (ERC)', 'Hierarchical Risk Parity (HRP)', 'Black-Litterman (BL)'];
  const maxRC = Math.max(0.45, ...strats.flatMap(s => tickers.map(t => DATA.full_sample[s].risk_contrib[t]))) * 1.1;
  const sy = v => H - pad.b - (v / maxRC) * (H - pad.t - pad.b);

  for (let i = 0; i <= 4; i++) {{
    const v = maxRC * i / 4, y = sy(v);
    svg.appendChild(el('line', {{ x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: '#1e293b' }}));
    svg.appendChild(el('text', {{ x: pad.l - 6, y: y + 4, 'text-anchor': 'end', fill: '#94a3b8', 'font-size': 10 }}, (v * 100).toFixed(0) + '%'));
  }}
  const eqY = sy(1 / tickers.length);
  svg.appendChild(el('line', {{ x1: pad.l, y1: eqY, x2: W - pad.r, y2: eqY, stroke: '#38bdf8', 'stroke-dasharray': '4 4', opacity: 0.7 }}));

  const groupW = (W - pad.l - pad.r) / tickers.length;
  const barW = 14;
  tickers.forEach((t, ti) => {{
    const gx = pad.l + ti * groupW + groupW / 2;
    svg.appendChild(el('text', {{ x: gx, y: H - 8, 'text-anchor': 'middle', fill: '#e2e8f0', 'font-size': 11, 'font-weight': 600 }}, t));
    strats.forEach((s, si) => {{
      const val = DATA.full_sample[s].risk_contrib[t];
      const bx = gx + (si - 1.5) * (barW + 2) - barW / 2;
      const by = sy(val), bh = Math.max(1, sy(0) - by);
      const rect = el('rect', {{ x: bx.toFixed(1), y: by.toFixed(1), width: barW, height: bh.toFixed(1), rx: 3, fill: COLORS[s], opacity: 0.9, style: 'cursor:pointer' }});
      rect.addEventListener('mousemove', e => showTip(e, `<strong>${{t}} &middot; ${{SHORT[s]}}</strong><br>Risk Contribution: ${{(val*100).toFixed(1)}}%`));
      rect.addEventListener('mouseleave', hideTip);
      svg.appendChild(rect);
    }});
  }});
}})();

// Bootstrap all dynamic charts
renderFrontier();
renderNav();
initSandbox();
renderVaRChart();
renderMCChart();
renderWeightHistory();
</script>
</body>
</html>
"""

    OUT_HTML.write_text(html, encoding="utf-8")
    DOCS_HTML.parent.mkdir(parents=True, exist_ok=True)
    DOCS_HTML.write_text(html, encoding="utf-8")
    print(f"Saved interactive V2.0 HTML terminal: {OUT_HTML} & {DOCS_HTML} ({len(html)//1024} KB)")


def main():
    data = json.loads(IN_JSON.read_text(encoding="utf-8"))
    build_matplotlib_preview(data)
    build_html_report(data)


if __name__ == "__main__":
    main()
