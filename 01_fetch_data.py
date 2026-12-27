#!/usr/bin/env python3
"""
Step 1: Fetch 5-Year Real Multi-Asset ETF Market Data
-----------------------------------------------------
Assets (Global Cross-Asset Universe):
  - SPY : US Equities (S&P 500)
  - QQQ : US Tech / Growth (Nasdaq-100)
  - VGK : European Equities (FTSE Europe)
  - EEM : Emerging Markets Equities
  - TLT : US 20+ Year Treasury Bonds (Duration Hedge)
  - GLD : Physical Gold (Inflation & Crisis Hedge)
"""

from pathlib import Path
import os
import pandas as pd
import yfinance as yf

# Asset universe with human-readable labels
ASSETS = {
    "SPY": "US Large Cap (S&P 500)",
    "QQQ": "US Tech (Nasdaq-100)",
    "VGK": "European Equities",
    "EEM": "Emerging Markets",
    "TLT": "US 20Y+ Treasury Bonds",
    "GLD": "Gold",
}

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "prices.csv"


def fetch_prices(tickers: list[str], period: str = "5y") -> pd.DataFrame:
    """Download dividend- and split-adjusted closing prices from Yahoo Finance."""
    print(f"Downloading {period} daily adjusted close prices for: {', '.join(tickers)} ...")
    raw = yf.download(
        tickers=tickers,
        period=period,
        interval="1d",
        auto_adjust=True,   # Automatically adjusts for splits & dividends (Total Return proxy)
        progress=False,
    )

    # Extract Close prices cleanly whether MultiIndex or single-level
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"].copy()
    else:
        prices = raw.copy()

    # Keep exact column order and drop rows with missing trading days
    prices = prices[tickers].dropna(how="any")
    prices.index.name = "Date"
    return prices


def main():
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    tickers = list(ASSETS.keys())
    prices = fetch_prices(tickers, period="5y")
    prices.to_csv(DATA_FILE)

    # Quick sanity-check summary for each asset
    returns = prices.pct_change().dropna()
    n_days = len(returns)
    years = n_days / 252.0

    print(f"\nSaved {len(prices)} trading days ({prices.index[0].date()} -> {prices.index[-1].date()}) to:")
    print(f"  {DATA_FILE}\n")
    print(f"{'Ticker':<7} {'Asset':<24} {'CAGR':>8} {'Ann.Vol':>9} {'Sharpe(4%)':>11}")
    print("-" * 64)
    for t in tickers:
        cagr = (prices[t].iloc[-1] / prices[t].iloc[0]) ** (1.0 / years) - 1.0
        vol = returns[t].std() * (252.0 ** 0.5)
        sharpe = (returns[t].mean() * 252.0 - 0.04) / vol
        print(f"{t:<7} {ASSETS[t]:<24} {cagr:>7.2%} {vol:>8.2%} {sharpe:>11.2f}")


if __name__ == "__main__":
    main()
