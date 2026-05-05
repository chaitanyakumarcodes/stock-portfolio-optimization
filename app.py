"""
app.py  —  Portfolio Optimiser  (Flask backend)

Routes
------
GET  /                          Serve dashboard
GET  /api/stocks                Available tickers per market
POST /api/fetch-data            Download & cache price data
POST /api/predict-returns       Predict expected returns (XGBoost / Linear)
POST /api/optimize              Run one optimisation method
POST /api/compare               Run all four methods and compare
POST /api/portfolio-metrics     Detailed backtest metrics for any weight vector
"""

from flask import Flask, jsonify, request, render_template
from flask_cors import CORS
import numpy as np
import traceback
from data_pipeline import (
    fetch_stock_data, compute_returns, compute_covariance_matrix,
    compute_expected_returns, ticker_map, get_risk_free_rate,
    INDIAN_STOCKS, US_STOCKS,
)
from ml_predictor  import predict_returns_xgboost, predict_returns_linear
from optimizer     import run_nsga2, run_genetic_algorithm, run_mean_variance, run_random_sampling
from metrics       import compute_portfolio_metrics

app  = Flask(__name__, template_folder='template')
CORS(app)

# Simple in-memory cache (keyed by sorted ticker list)
_CACHE: dict = {}


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _cache_key(tickers: list) -> str:
    return "__".join(sorted(tickers))


def _get_cache(cache_key: str):
    entry = _CACHE.get(cache_key)
    if entry is None:
        return None, "Data not found. Please fetch data first."
    return entry, None


def _best_by_sharpe(portfolios: list) -> dict:
    return max(portfolios, key=lambda p: p.get("sharpe", -999))


# ─── Routes ──────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/stocks", methods=["GET"])
def get_stocks():
    return jsonify({
        "indian": list(INDIAN_STOCKS.keys()),
        "us":     list(US_STOCKS.keys()),
    })


@app.route("/api/fetch-data", methods=["POST"])
def fetch_data():
    try:
        body    = request.json
        tickers = body.get("tickers", [])
        market  = body.get("market", "IN")
        period  = body.get("period", "2y")

        if len(tickers) < 2:
            return jsonify({"error": "Select at least 2 assets."}), 400

        mapped = ticker_map(tickers, market)
        prices = fetch_stock_data(mapped, period=period)

        if prices.empty or len(prices.columns) < 2:
            return jsonify({"error": "Could not fetch sufficient price data."}), 400

        returns  = compute_returns(prices)
        cov      = compute_covariance_matrix(returns)
        hist_ret = compute_expected_returns(returns)
        clean_tickers = prices.columns.tolist()
        rf = get_risk_free_rate(market)

        ck = _cache_key(clean_tickers)
        _CACHE[ck] = {
            "prices":    prices,
            "returns":   returns,
            "cov":       cov,
            "hist_ret":  hist_ret,
            "tickers":   clean_tickers,
            "rf":        rf,
        }

        # Build response
        price_hist = {}
        for col in prices.columns:
            price_hist[col] = {
                "dates":  prices.index.strftime("%Y-%m-%d").tolist(),
                "values": prices[col].round(2).tolist(),
            }

        return jsonify({
            "cache_key":   ck,
            "tickers":     clean_tickers,
            "n_assets":    len(clean_tickers),
            "n_days":      len(returns),
            "hist_returns": {t: round(float(r), 4) for t, r in zip(clean_tickers, hist_ret)},
            "volatilities": {t: round(float(v), 4) for t, v in
                             zip(clean_tickers, np.sqrt(np.diag(cov)))},
            "correlation":  returns.corr().round(3).to_dict(),
            "price_history": price_hist,
            "rf":           rf,
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/predict-returns", methods=["POST"])
def predict_returns():
    try:
        body      = request.json
        ck        = body.get("cache_key")
        method    = body.get("method", "xgboost")

        entry, err = _get_cache(ck)
        if err:
            return jsonify({"error": err}), 400

        returns = entry["returns"]

        if method == "xgboost":
            res = predict_returns_xgboost(returns)
        else:
            res = predict_returns_linear(returns)

        tickers = entry["tickers"]
        pred    = np.array([res["expected_returns"].get(t, entry["hist_ret"][i])
                            for i, t in enumerate(tickers)])
        entry["pred_ret"]  = pred
        entry["pred_method"] = method

        return jsonify({
            "method":           method,
            "predicted_returns": {t: round(float(v), 4) for t, v in res["expected_returns"].items()},
            "model_scores":      {t: round(float(v), 4) for t, v in res.get("model_scores", {}).items()},
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/optimize", methods=["POST"])
def optimize():
    try:
        body      = request.json
        ck        = body.get("cache_key")
        algorithm = body.get("algorithm", "nsga2")
        use_pred  = body.get("use_predicted", True)
        pop_size  = int(body.get("pop_size", 100))
        n_gen     = int(body.get("n_gen", 150))

        entry, err = _get_cache(ck)
        if err:
            return jsonify({"error": err}), 400

        mu      = entry["pred_ret"] if (use_pred and "pred_ret" in entry) else entry["hist_ret"]
        cov     = entry["cov"]
        tickers = entry["tickers"]
        rf      = entry["rf"]

        if algorithm == "nsga2":
            result = run_nsga2(mu, cov, pop_size=pop_size, n_gen=n_gen, tickers=tickers)
        elif algorithm == "ga":
            result = run_genetic_algorithm(mu, cov, pop_size=pop_size, n_gen=n_gen, tickers=tickers)
        elif algorithm == "mvo":
            result = run_mean_variance(mu, cov, tickers=tickers)
        elif algorithm == "random":
            result = run_random_sampling(mu, cov, n_samples=3000, tickers=tickers)
        else:
            return jsonify({"error": f"Unknown algorithm: {algorithm}"}), 400

        result["tickers"] = tickers
        result["rf"]      = rf
        return jsonify(result)

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/compare", methods=["POST"])
def compare():
    """Run all four methods and return side-by-side metrics."""
    try:
        body = request.json
        ck   = body.get("cache_key")

        entry, err = _get_cache(ck)
        if err:
            return jsonify({"error": err}), 400

        mu      = entry.get("pred_ret", entry["hist_ret"])
        cov     = entry["cov"]
        tickers = entry["tickers"]
        returns = entry["returns"]
        rf      = entry["rf"]

        comparison = {}

        # NSGA-II
        try:
            r = run_nsga2(mu, cov, pop_size=80, n_gen=100, tickers=tickers)
            best = _best_by_sharpe(r["portfolios"])
            m    = compute_portfolio_metrics(best["weights"], returns, rf)
            comparison["nsga2"] = {**best, **m, "method": "NSGA-II",
                                   "pareto_returns": r["pareto_returns"],
                                   "pareto_risks":   r["pareto_risks"]}
        except Exception as e:
            comparison["nsga2"] = {"error": str(e), "method": "NSGA-II"}

        # Genetic Algorithm
        try:
            r = run_genetic_algorithm(mu, cov, pop_size=120, n_gen=100, tickers=tickers)
            m = compute_portfolio_metrics(r["weights"], returns, rf)
            comparison["ga"] = {**r, **m}
        except Exception as e:
            comparison["ga"] = {"error": str(e), "method": "Genetic Algorithm"}

        # MVO
        try:
            r    = run_mean_variance(mu, cov, tickers=tickers)
            best = r["max_sharpe"]
            m    = compute_portfolio_metrics(best["weights"], returns, rf)
            comparison["mvo"] = {**best, **m, "method": "MVO (Max Sharpe)",
                                 "frontier_risks":   [p["risk"]   for p in r["portfolios"]],
                                 "frontier_returns": [p["return"] for p in r["portfolios"]]}
        except Exception as e:
            comparison["mvo"] = {"error": str(e), "method": "MVO"}

        # Random
        try:
            r    = run_random_sampling(mu, cov, n_samples=2000, tickers=tickers)
            best = _best_by_sharpe(r["portfolios"])
            m    = compute_portfolio_metrics(best["weights"], returns, rf)
            comparison["random"] = {**best, **m, "method": "Random (Best)",
                                    "all_risks":   [p["risk"]   for p in r["portfolios"]],
                                    "all_returns": [p["return"] for p in r["portfolios"]]}
        except Exception as e:
            comparison["random"] = {"error": str(e), "method": "Random"}

        comparison["tickers"] = tickers
        return jsonify(comparison)

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/portfolio-metrics", methods=["POST"])
def portfolio_metrics():
    try:
        body    = request.json
        ck      = body.get("cache_key")
        weights = body.get("weights")

        entry, err = _get_cache(ck)
        if err:
            return jsonify({"error": err}), 400

        m = compute_portfolio_metrics(weights, entry["returns"], entry["rf"])
        return jsonify(m)

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000, use_reloader=False)