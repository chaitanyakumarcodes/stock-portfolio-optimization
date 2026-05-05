# PortfolioAI — Evolutionary Portfolio Optimiser

A Flask-based web application for portfolio construction and optimisation. It combines machine learning return forecasting with four distinct optimisation algorithms — NSGA-II, Genetic Algorithm, Mean-Variance Optimisation, and Monte Carlo Random Sampling — and presents results through an interactive dark-themed dashboard.

---

## Features

- **Market data ingestion** via yfinance for Indian (NSE) and US (NYSE) equities, with configurable lookback periods
- **Return prediction** using XGBoost or Ridge Regression, with rolling-window feature engineering including momentum, volatility, skewness, and kurtosis
- **Four optimisation methods** run independently or side-by-side:
  - NSGA-II multi-objective genetic algorithm via pymoo (Pareto front output)
  - Single-objective Genetic Algorithm via DEAP (Sharpe maximisation with concentration penalty)
  - Classical Mean-Variance Optimisation via scipy (efficient frontier + max-Sharpe + min-variance)
  - Monte Carlo random sampling (Dirichlet baseline)
- **Comprehensive risk metrics**: Sharpe, Sortino, Calmar, Max Drawdown, VaR 95%, CVaR 95%, Win Rate, Total Return
- **Interactive dashboard** with Plotly charts: normalised price history, correlation heatmap, efficient frontier, cumulative backtest returns, return distribution, and GA evolution curve
- **In-memory caching** keyed by asset selection to avoid redundant downloads across pipeline steps

<img width="1440" height="1224" alt="image" src="https://github.com/user-attachments/assets/0d8ce742-230e-462a-bb74-67e23ca14824" />

## Overview

<img width="1901" height="864" alt="image" src="https://github.com/user-attachments/assets/9b09bdbd-c7bb-4c31-8093-394733106306" />

---

## Market Data

<img width="1902" height="861" alt="image" src="https://github.com/user-attachments/assets/70d79ee4-6d73-40ab-a04f-58110a3747f8" />

---

## Optimizer

<img width="1892" height="863" alt="image" src="https://github.com/user-attachments/assets/6bfa96b6-4dc4-4a33-aa44-521bfc359383" />

---

## Comparision

<img width="1888" height="861" alt="image" src="https://github.com/user-attachments/assets/a567f6e8-b61d-4628-aa01-a12777fe1ee0" />

---

## Risk Analysis

<img width="1888" height="864" alt="image" src="https://github.com/user-attachments/assets/a696003f-7bdb-403a-9571-0aac667a33f6" />

---

## Project Structure

```
.
├── app.py                  # Flask application and API routes
├── application.py          # WSGI entry point for Gunicorn
├── data_pipeline.py        # Data fetching, returns, covariance, ticker mapping
├── ml_predictor.py         # XGBoost and Ridge Regression return forecasting
├── optimizer.py            # NSGA-II, GA, MVO, and random sampling implementations
├── metrics.py              # Portfolio performance and risk metric calculations
├── template/
│   └── index.html          # Single-page frontend dashboard
├── requirements.txt
└── Procfile
```

---

## Prerequisites

- Python 3.9 or higher
- pip

---

## Installation

Clone the repository and install dependencies:

```bash
git clone https://github.com/your-username/portfolio-ai.git
cd portfolio-ai
pip install -r requirements.txt
```

---

## Running Locally

```bash
python app.py
```

The application starts on `http://localhost:5000` by default.

For production-style local testing with Gunicorn:

```bash
gunicorn application:application --workers 2 --threads 2 --timeout 300 --bind 0.0.0.0:8000
```

---

## Usage

The dashboard follows a four-step pipeline:

**1. Select Assets and Fetch Data**

Choose a market (NSE or NYSE), select at least two tickers, configure the lookback period, and click "Fetch Market Data". This downloads adjusted close prices, computes log returns, and caches the covariance matrix and historical expected returns.

**2. Predict Returns**

Choose a prediction method (XGBoost, Ridge Regression, or Historical Mean) and click "Predict Returns". XGBoost and Ridge models are trained per asset on a rolling-window feature matrix, and predicted annualised returns are stored for use in optimisation.

**3. Run Optimiser**

Select an algorithm, configure population size and number of generations, and click "Run Optimiser". Results are plotted on the efficient frontier with conservative, balanced, and aggressive portfolio suggestions derived from the output.

**4. Full Comparison**

Click "Full Comparison" to run all four methods sequentially and render a side-by-side comparison of metrics, overlaid frontier plots, and a ranked results table.

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/stocks` | Returns available tickers for Indian and US markets |
| POST | `/api/fetch-data` | Downloads and caches price data |
| POST | `/api/predict-returns` | Runs ML return prediction on cached data |
| POST | `/api/optimize` | Runs a single optimisation algorithm |
| POST | `/api/compare` | Runs all four algorithms and returns comparison metrics |
| POST | `/api/portfolio-metrics` | Computes detailed backtest metrics for a given weight vector |

### Example: Fetch Data

```bash
curl -X POST http://localhost:5000/api/fetch-data \
  -H "Content-Type: application/json" \
  -d '{"tickers": ["RELIANCE", "TCS", "INFY"], "market": "IN", "period": "2y"}'
```

### Example: Run Optimiser

```bash
curl -X POST http://localhost:5000/api/optimize \
  -H "Content-Type: application/json" \
  -d '{"cache_key": "<key>", "algorithm": "nsga2", "use_predicted": true, "pop_size": 100, "n_gen": 150}'
```

---

## Stock Universe

**Indian (NSE):** RELIANCE, TCS, INFY, HDFCBANK, ICICIBANK, HINDUNILVR, SBIN, BAJFINANCE, BHARTIARTL, KOTAKBANK, LT, WIPRO, AXISBANK, ASIANPAINT, MARUTI, SUNPHARMA, TITAN, ULTRACEMCO, NESTLEIND, POWERGRID

**US (NYSE/NASDAQ):** AAPL, GOOGL, MSFT, AMZN, META, TSLA, NVDA, JPM, V, JNJ, WMT, PG, UNH, HD, XOM

---

## Configuration

Risk-free rates are set per market in `data_pipeline.py`:

```python
RISK_FREE_RATES = {"IN": 0.065, "US": 0.045}
```

To add assets, extend the `INDIAN_STOCKS` or `US_STOCKS` dictionaries with the ticker symbol mapped to its yfinance identifier.

---

## Dependencies

| Package | Purpose |
|---------|---------|
| Flask | Web framework |
| flask-cors | Cross-origin request handling |
| yfinance | Market data download |
| numpy / pandas | Numerical computation |
| scikit-learn | Feature scaling and Ridge Regression |
| xgboost | Gradient boosting return predictor |
| pymoo | NSGA-II multi-objective optimisation |
| deap | Genetic algorithm framework |
| scipy | Mean-variance optimisation (SLSQP) |
| plotly | Frontend charting (CDN) |
| gunicorn | Production WSGI server |

---

## Deployment

The application is configured for deployment on any platform that supports a Procfile and Python buildpacks (Heroku, Render, Railway, etc.).

The `Procfile` specifies:

```
web: gunicorn application:application --workers 2 --threads 2 --timeout 300 --bind 0.0.0.0:8000
```

The timeout is set to 300 seconds to accommodate the computational cost of running NSGA-II or a full four-method comparison on larger asset sets.

---
