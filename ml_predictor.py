"""
ml_predictor.py
Predict next-period expected returns using XGBoost (primary) and
Linear Regression (baseline). Features are built from rolling windows
of past returns plus summary statistics.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from typing import Dict, Tuple


# ─── Feature Engineering ─────────────────────────────────────────────────────

def build_features(series: np.ndarray, window: int = 20) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sliding-window feature matrix for a single return series.

    Features per sample:
      - raw returns in window           (window dims)
      - mean, std, min, max             (4 dims)
      - 5-day MA, 10-day MA             (2 dims)
      - skewness, kurtosis              (2 dims)
      - cumulative return over window   (1 dim)

    Target: return at t+1
    """
    X, y = [], []
    for i in range(window, len(series) - 1):
        w = series[i - window: i]
        cum_ret = np.exp(np.sum(w)) - 1      # realised compounded return
        feat = np.concatenate([
            w,
            [np.mean(w), np.std(w) + 1e-10, np.min(w), np.max(w)],
            [np.mean(w[-5:]),  np.mean(w[-10:])],
            [float(pd.Series(w).skew()), float(pd.Series(w).kurt())],
            [cum_ret],
        ])
        X.append(feat)
        y.append(series[i + 1])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


# ─── XGBoost Predictor ────────────────────────────────────────────────────────

def predict_returns_xgboost(
    returns: pd.DataFrame,
    window: int = 20,
) -> Dict:
    """
    Train an XGBoost model per asset and predict next-period daily return.
    Returns annualised expected returns.
    """
    import xgboost as xgb

    results: Dict[str, float] = {}
    model_scores: Dict[str, float] = {}

    for ticker in returns.columns:
        series = returns[ticker].dropna().values

        if len(series) < window + 60:
            # Fallback: historical mean
            results[ticker] = float(np.mean(series) * 252)
            model_scores[ticker] = 0.0
            continue

        X, y = build_features(series, window=window)
        split = int(len(X) * 0.80)
        X_tr, X_te = X[:split], X[split:]
        y_tr, y_te = y[:split], y[split:]

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        model = xgb.XGBRegressor(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.04,
            subsample=0.75,
            colsample_bytree=0.75,
            min_child_weight=5,
            reg_lambda=1.0,
            random_state=42,
            verbosity=0,
        )
        model.fit(
            X_tr_s, y_tr,
            eval_set=[(X_te_s, y_te)],
            verbose=False,
        )

        score = float(model.score(X_te_s, y_te))   # R²
        pred_daily = float(model.predict(scaler.transform(X[-1].reshape(1, -1)))[0])

        results[ticker] = pred_daily * 252
        model_scores[ticker] = score

    return {
        "expected_returns": results,
        "model_scores":     model_scores,
        "method":           "xgboost",
    }


# ─── Ridge Regression Baseline ───────────────────────────────────────────────

def predict_returns_linear(
    returns: pd.DataFrame,
    window: int = 20,
) -> Dict:
    """Ridge regression baseline — faster and interpretable."""
    results: Dict[str, float] = {}
    model_scores: Dict[str, float] = {}

    for ticker in returns.columns:
        series = returns[ticker].dropna().values

        if len(series) < window + 40:
            results[ticker] = float(np.mean(series) * 252)
            model_scores[ticker] = 0.0
            continue

        X, y = build_features(series, window=window)
        split = int(len(X) * 0.80)

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X[:split])

        model = Ridge(alpha=1.0)
        model.fit(X_tr_s, y[:split])

        score = float(model.score(scaler.transform(X[split:]), y[split:]))
        pred_daily = float(model.predict(scaler.transform(X[-1].reshape(1, -1)))[0])

        results[ticker] = pred_daily * 252
        model_scores[ticker] = score

    return {
        "expected_returns": results,
        "model_scores":     model_scores,
        "method":           "linear",
    }