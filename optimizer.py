"""
optimizer.py
Four portfolio optimization methods:
  1. NSGA-II   — true multi-objective, outputs full Pareto front (pymoo)
  2. GA        — single-objective weighted sum (DEAP)
  3. MVO       — classical mean-variance / efficient frontier (scipy)
  4. Random    — Monte-Carlo baseline (Dirichlet sampling)
"""

import numpy as np
from scipy.optimize import minimize as scipy_minimize
from typing import Dict, List, Tuple
import warnings

warnings.filterwarnings("ignore")

RF = 0.065   # default annualised risk-free rate (India)


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _normalize(x: np.ndarray) -> np.ndarray:
    """Clip negatives, normalise rows to sum-1."""
    x = np.clip(x, 0, None)
    s = x.sum(axis=-1, keepdims=True)
    s = np.where(s < 1e-10, 1.0, s)
    return x / s


def _port_stats(w: np.ndarray, mu: np.ndarray, cov: np.ndarray) -> Tuple[float, float, float]:
    ret  = float(np.dot(w, mu))
    risk = float(np.sqrt(np.maximum(w @ cov @ w, 0.0)))
    sharpe = (ret - RF) / (risk + 1e-10)
    return ret, risk, sharpe


def _w2alloc(w: np.ndarray, tickers: List[str]) -> Dict[str, float]:
    return {t: float(v) for t, v in zip(tickers, w)}


# ─── 1. NSGA-II (pymoo) ───────────────────────────────────────────────────────

def run_nsga2(
    mu: np.ndarray,
    cov: np.ndarray,
    pop_size: int = 100,
    n_gen: int = 200,
    seed: int = 42,
    tickers: List[str] = None,
) -> Dict:
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.problem import Problem
    from pymoo.optimize import minimize as pymoo_min
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm  import PM
    from pymoo.operators.sampling.rnd import FloatRandomSampling

    n = len(mu)

    class _PortfolioProblem(Problem):
        def __init__(self):
            super().__init__(n_var=n, n_obj=2, xl=0.0, xu=1.0)

        def _evaluate(self, X, out, *args, **kwargs):
            W = _normalize(X)
            neg_ret = -np.dot(W, mu)
            risk    = np.array([np.sqrt(np.maximum(w @ cov @ w, 0.0)) for w in W])
            out["F"] = np.column_stack([neg_ret, risk])

    res = pymoo_min(
        _PortfolioProblem(),
        NSGA2(
            pop_size=pop_size,
            sampling=FloatRandomSampling(),
            crossover=SBX(prob=0.9, eta=15),
            mutation=PM(eta=20),
            eliminate_duplicates=True,
        ),
        ("n_gen", n_gen),
        seed=seed,
        verbose=False,
    )

    W = _normalize(res.X)
    F = res.F    # [neg_ret, risk]

    rets   = -F[:, 0]
    risks  =  F[:, 1]
    sharps = (rets - RF) / (risks + 1e-10)

    order = np.argsort(risks)
    portfolios = []
    for i in order:
        p = {
            "weights": W[i].tolist(),
            "return":  float(rets[i]),
            "risk":    float(risks[i]),
            "sharpe":  float(sharps[i]),
        }
        if tickers:
            p["allocation"] = _w2alloc(W[i], tickers)
        portfolios.append(p)

    return {
        "method":      "NSGA-II",
        "portfolios":  portfolios,
        "pareto_returns": rets.tolist(),
        "pareto_risks":   risks.tolist(),
    }


# ─── 2. Genetic Algorithm (DEAP) ─────────────────────────────────────────────

def run_genetic_algorithm(
    mu: np.ndarray,
    cov: np.ndarray,
    pop_size: int = 200,
    n_gen: int = 150,
    seed: int = 42,
    tickers: List[str] = None,
) -> Dict:
    import random
    from deap import base, creator, tools, algorithms

    random.seed(seed)
    np.random.seed(seed)
    n = len(mu)

    # Guard against re-registration in the same process
    for cls in ("FitnessMaxGA", "IndividualGA"):
        if hasattr(creator, cls):
            delattr(creator, cls)

    creator.create("FitnessMaxGA", base.Fitness, weights=(1.0,))
    creator.create("IndividualGA", list, fitness=creator.FitnessMaxGA)

    tb = base.Toolbox()
    tb.register("gene",       random.random)
    tb.register("individual", tools.initRepeat, creator.IndividualGA, tb.gene, n=n)
    tb.register("population", tools.initRepeat, list, tb.individual)

    def _evaluate(ind):
        w = _normalize(np.abs(np.array(ind)))
        ret, risk, sharpe = _port_stats(w, mu, cov)
        # Penalise heavy concentration: no single weight > 40 %
        penalty = 10.0 * np.sum(np.maximum(w - 0.40, 0))
        return (sharpe - penalty,)

    tb.register("evaluate", _evaluate)
    tb.register("mate",   tools.cxBlend, alpha=0.5)
    tb.register("mutate", tools.mutGaussian, mu=0, sigma=0.15, indpb=0.25)
    tb.register("select", tools.selTournament, tournsize=3)

    stats = tools.Statistics(lambda ind: ind.fitness.values[0])
    stats.register("max", float)
    stats.register("avg", np.mean)

    pop = tb.population(n=pop_size)
    pop, log = algorithms.eaSimple(
        pop, tb,
        cxpb=0.70, mutpb=0.25,
        ngen=n_gen, stats=stats,
        verbose=False,
    )

    best = tools.selBest(pop, 1)[0]
    w = _normalize(np.abs(np.array(best)))
    ret, risk, sharpe = _port_stats(w, mu, cov)

    result = {
        "method":    "Genetic Algorithm",
        "weights":   w.tolist(),
        "return":    ret,
        "risk":      risk,
        "sharpe":    sharpe,
        "evolution": [
            {"gen": r["gen"], "max": float(r["max"]), "avg": float(r["avg"])}
            for r in log
        ],
    }
    if tickers:
        result["allocation"] = _w2alloc(w, tickers)
    return result


# ─── 3. Mean-Variance Optimization (scipy) ───────────────────────────────────

def run_mean_variance(
    mu: np.ndarray,
    cov: np.ndarray,
    n_points: int = 60,
    tickers: List[str] = None,
) -> Dict:
    n   = len(mu)
    w0  = np.ones(n) / n
    bnd = [(0.0, 1.0)] * n
    con_eq = {"type": "eq", "fun": lambda w: w.sum() - 1}

    def _neg_sharpe(w):
        r  = float(np.dot(w, mu))
        v  = float(np.sqrt(np.maximum(w @ cov @ w, 0.0)))
        return -(r - RF) / (v + 1e-10)

    def _risk(w):
        return float(np.sqrt(np.maximum(w @ cov @ w, 0.0)))

    def _ret(w):
        return float(np.dot(w, mu))

    # Max-Sharpe portfolio
    r_sharpe = scipy_minimize(_neg_sharpe, w0, method="SLSQP",
                              bounds=bnd, constraints=[con_eq],
                              options={"ftol": 1e-12, "maxiter": 2000})
    w_sharpe = r_sharpe.x

    # Min-Variance portfolio
    r_minv = scipy_minimize(_risk, w0, method="SLSQP",
                            bounds=bnd, constraints=[con_eq],
                            options={"ftol": 1e-12, "maxiter": 2000})
    w_minv = r_minv.x

    # Efficient frontier — sweep target returns
    ret_min = _ret(w_minv)
    ret_max = _ret(w_sharpe) * 1.25
    targets = np.linspace(ret_min, ret_max, n_points)

    frontier: List[Dict] = []
    for tgt in targets:
        try:
            cons = [con_eq, {"type": "eq", "fun": lambda w, t=tgt: _ret(w) - t}]
            r = scipy_minimize(_risk, w0, method="SLSQP", bounds=bnd,
                               constraints=cons, options={"ftol": 1e-12, "maxiter": 2000})
            if r.success:
                w = r.x
                ret_, risk_, sharpe_ = _port_stats(w, mu, cov)
                entry = {"weights": w.tolist(), "return": ret_,
                         "risk": risk_, "sharpe": sharpe_}
                if tickers:
                    entry["allocation"] = _w2alloc(w, tickers)
                frontier.append(entry)
        except Exception:
            continue

    def _pack(w):
        ret_, risk_, sharpe_ = _port_stats(w, mu, cov)
        p = {"weights": w.tolist(), "return": ret_, "risk": risk_, "sharpe": sharpe_}
        if tickers:
            p["allocation"] = _w2alloc(w, tickers)
        return p

    return {
        "method":       "Mean-Variance",
        "portfolios":   frontier,
        "max_sharpe":   _pack(w_sharpe),
        "min_variance": _pack(w_minv),
    }


# ─── 4. Random Monte-Carlo Baseline ──────────────────────────────────────────

def run_random_sampling(
    mu: np.ndarray,
    cov: np.ndarray,
    n_samples: int = 3000,
    seed: int = 42,
    tickers: List[str] = None,
) -> Dict:
    np.random.seed(seed)
    n = len(mu)
    W = np.random.dirichlet(np.ones(n), n_samples)

    portfolios = []
    for w in W:
        ret, risk, sharpe = _port_stats(w, mu, cov)
        p = {"weights": w.tolist(), "return": ret, "risk": risk, "sharpe": sharpe}
        if tickers:
            p["allocation"] = _w2alloc(w, tickers)
        portfolios.append(p)

    return {
        "method":     "Random Sampling",
        "portfolios": portfolios,
    }