"""
data_pipeline.py
Fetch stock data, compute returns, covariance matrices, and expected returns.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from typing import List, Dict, Tuple

# ─── Stock Universe ───────────────────────────────────────────────────────────

INDIAN_STOCKS: Dict[str, str] = {
    "RELIANCE":    "RELIANCE.NS",
    "TCS":         "TCS.NS",
    "INFY":        "INFY.NS",
    "HDFCBANK":    "HDFCBANK.NS",
    "ICICIBANK":   "ICICIBANK.NS",
    "HINDUNILVR":  "HINDUNILVR.NS",
    "SBIN":        "SBIN.NS",
    "BAJFINANCE":  "BAJFINANCE.NS",
    "BHARTIARTL":  "BHARTIARTL.NS",
    "KOTAKBANK":   "KOTAKBANK.NS",
    "LT":          "LT.NS",
    "WIPRO":       "WIPRO.NS",
    "AXISBANK":    "AXISBANK.NS",
    "ASIANPAINT":  "ASIANPAINT.NS",
    "MARUTI":      "MARUTI.NS",
    "SUNPHARMA":   "SUNPHARMA.NS",
    "TITAN":       "TITAN.NS",
    "ULTRACEMCO":  "ULTRACEMCO.NS",
    "NESTLEIND":   "NESTLEIND.NS",
    "POWERGRID":   "POWERGRID.NS",
}

US_STOCKS: Dict[str, str] = {
    "AAPL":  "AAPL",
    "GOOGL": "GOOGL",
    "MSFT":  "MSFT",
    "AMZN":  "AMZN",
    "META":  "META",
    "TSLA":  "TSLA",
    "NVDA":  "NVDA",
    "JPM":   "JPM",
    "V":     "V",
    "JNJ":   "JNJ",
    "WMT":   "WMT",
    "PG":    "PG",
    "UNH":   "UNH",
    "HD":    "HD",
    "XOM":   "XOM",
}

RISK_FREE_RATES = {"IN": 0.065, "US": 0.045}


# ─── Core Functions ───────────────────────────────────────────────────────────

def fetch_stock_data(tickers: List[str], period: str = "2y") -> pd.DataFrame:
    """
    Download adjusted close prices via yfinance.
    Drops assets with >20% missing data, forward-fills gaps.
    """
    raw = yf.download(tickers, period=period, auto_adjust=True, progress=False)

    if "Close" in raw.columns.get_level_values(0):
        prices = raw["Close"]
    else:
        prices = raw  # single-ticker returns a plain DataFrame

    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=tickers[0])

    # Keep only columns with sufficient data
    min_obs = int(len(prices) * 0.80)
    prices = prices.dropna(axis=1, thresh=min_obs)
    prices = prices.ffill().bfill()

    # Rename from .NS suffix back to clean names
    prices.columns = [c.replace(".NS", "") for c in prices.columns]

    return prices


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Log returns, dropping the first NaN row."""
    return np.log(prices / prices.shift(1)).dropna()


def compute_covariance_matrix(returns: pd.DataFrame, annualize: bool = True) -> np.ndarray:
    """Annualised covariance matrix (×252 trading days)."""
    cov = returns.cov().values
    return cov * 252 if annualize else cov


def compute_expected_returns(returns: pd.DataFrame, annualize: bool = True) -> np.ndarray:
    """Historical mean returns, optionally annualised."""
    mu = returns.mean().values
    return mu * 252 if annualize else mu


def ticker_map(tickers: List[str], market: str) -> List[str]:
    """Map clean ticker symbols to yfinance format."""
    lookup = INDIAN_STOCKS if market == "IN" else US_STOCKS
    return [lookup.get(t, t + (".NS" if market == "IN" else "")) for t in tickers]


def get_risk_free_rate(market: str = "IN") -> float:
    return RISK_FREE_RATES.get(market, 0.05)


def portfolio_stats(
    weights: np.ndarray,
    expected_returns: np.ndarray,
    cov_matrix: np.ndarray,
    rf: float = 0.065,
) -> Tuple[float, float, float]:
    """Return (annualised_return, annualised_risk, sharpe_ratio)."""
    ret  = float(np.dot(weights, expected_returns))
    risk = float(np.sqrt(np.maximum(weights @ cov_matrix @ weights, 0.0)))
    sharpe = (ret - rf) / (risk + 1e-10)
    return ret, risk, sharpe