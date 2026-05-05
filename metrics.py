"""
metrics.py
Comprehensive portfolio performance metrics:
  Sharpe, Sortino, Calmar, Max Drawdown, VaR, CVaR, Win Rate, etc.
"""

import numpy as np
import pandas as pd
from typing import Dict, List


RF_DAILY = 0.065 / 252   # default daily risk-free rate


def _port_daily_returns(weights: np.ndarray, returns_df: pd.DataFrame) -> np.ndarray:
    return returns_df.values @ weights


def sharpe_ratio(ann_ret: float, ann_vol: float, rf: float = 0.065) -> float:
    return (ann_ret - rf) / (ann_vol + 1e-10)


def sortino_ratio(daily_rets: np.ndarray, rf: float = 0.065) -> float:
    excess    = daily_rets - RF_DAILY
    downside  = excess[excess < 0]
    if len(downside) == 0:
        return 99.0
    down_std  = np.std(downside) * np.sqrt(252)
    return (daily_rets.mean() * 252 - rf) / (down_std + 1e-10)


def max_drawdown(daily_rets: np.ndarray) -> float:
    cum  = np.cumprod(1 + daily_rets)
    peak = np.maximum.accumulate(cum)
    dd   = (cum - peak) / (peak + 1e-10)
    return float(np.min(dd))


def value_at_risk(daily_rets: np.ndarray, confidence: float = 0.95) -> float:
    return float(np.percentile(daily_rets, (1 - confidence) * 100))


def conditional_var(daily_rets: np.ndarray, confidence: float = 0.95) -> float:
    var   = value_at_risk(daily_rets, confidence)
    tail  = daily_rets[daily_rets <= var]
    return float(np.mean(tail)) if len(tail) > 0 else var


def compute_portfolio_metrics(
    weights: List[float],
    returns_df: pd.DataFrame,
    rf: float = 0.065,
) -> Dict:
    w  = np.array(weights, dtype=float)
    dr = _port_daily_returns(w, returns_df)

    ann_ret = float(dr.mean() * 252)
    ann_vol = float(dr.std() * np.sqrt(252))
    cum_val = np.cumprod(1 + dr)

    mdd = max_drawdown(dr)

    return {
        "annualized_return":     round(ann_ret,  4),
        "annualized_volatility": round(ann_vol,  4),
        "sharpe_ratio":          round(sharpe_ratio(ann_ret, ann_vol, rf), 4),
        "sortino_ratio":         round(sortino_ratio(dr, rf),             4),
        "max_drawdown":          round(mdd,       4),
        "calmar_ratio":          round(ann_ret / (abs(mdd) + 1e-10),      4),
        "var_95":                round(value_at_risk(dr, 0.95),           4),
        "cvar_95":               round(conditional_var(dr, 0.95),         4),
        "win_rate":              round(float(np.mean(dr > 0)),            4),
        "best_day":              round(float(dr.max()),                   4),
        "worst_day":             round(float(dr.min()),                   4),
        "total_return":          round(float(cum_val[-1] - 1),            4),
        "cumulative_values":     cum_val.tolist(),
        "dates":                 returns_df.index.strftime("%Y-%m-%d").tolist(),
    }