"""
Accuracy on dummy data, against forecasts made with each customer's true parameters.

    python scripts/evaluate.py                    # all scenarios, 5 seeds
    python scripts/evaluate.py --seeds 1 --scenarios base
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.cltv_predictor import CLTVPredictor
from src.data_loader import AbeSimulator
from src.hierarchical import HierarchicalEstimator
from src.map_estimator import MAPEstimator

PARAMS = ["a", "b", "k", "mu"]


def make_data(scenario, seed, n):
    """Return customers with true parameters and true log order value."""
    rng = np.random.default_rng(seed)
    a = rng.normal(3.0, 0.3, n)
    b = np.maximum(rng.normal(0.1, 0.01, n), 0.02)
    k = rng.normal(0.5, 0.1, n)
    mu = np.maximum(rng.normal(0.003, 0.0005, n), 1e-4)
    log_m = rng.normal(4.0, 0.5, n)
    if scenario == "wide":          # much more heterogeneity
        a = rng.normal(3.0, 0.8, n)
        b = np.exp(rng.normal(np.log(0.1), 0.35, n))
        mu = rng.gamma(2.0, 0.0015, n)
    elif scenario == "two_groups":  # not a single population distribution
        heavy = rng.random(n) < 0.3
        a = np.where(heavy, 2.0, 3.5) + rng.normal(0, 0.2, n)
        mu = np.where(heavy, 0.001, 0.006)
    sim = AbeSimulator(rng)
    rows = []
    for i in range(n):
        truth = {"a": a[i], "b": b[i], "k": k[i], "mu": mu[i]}
        u = sim.simulate_one_user(i, truth, exp_log_m=log_m[i])
        u.update(truth, log_m=log_m[i])
        rows.append(u)
    return pd.DataFrame(rows)


def truth_forecasts(df):
    c = CLTVPredictor(trapz_n=64, step_days=1.0)
    prob, cltv = [], []
    for _, u in df.iterrows():
        p = [u[x] for x in PARAMS]
        prob.append(c.next_month_purchase_prob(p, u.playtime_last, u.recency))
        cltv.append(np.exp(u.log_m + 0.25) * c.expected_purchases_horizon(
            p, u.playtime_last, u.recency, discount_rate=0.15))
    return np.array(prob), np.array(cltv)


def map_forecasts(df):
    """Previous method: one MAP fit per customer."""
    c = CLTVPredictor(trapz_n=64, step_days=1.0)
    est = MAPEstimator(trapz_n=64)
    prob, cltv = [], []
    for _, u in df.iterrows():
        p, _ = est.estimate(u.intervals, u.recency, u["T"], u.playtimes, u.playtime_last)
        prob.append(c.next_month_purchase_prob(p, u.playtime_last, u.recency))
        cltv.append(c.expected_order_value(expenditures=u.expenditures) * c.expected_purchases_horizon(
            p, u.playtime_last, u.recency, discount_rate=0.15))
    return np.array(prob), np.array(cltv)


def evaluate(scenario, seed, n, warmup, samples):
    df = make_data(scenario, seed, n)
    true_prob, true_cltv = truth_forecasts(df)
    est = HierarchicalEstimator(warmup, samples, seed=seed).fit(df)
    draws = est.predict_draws(n_draws=100)
    prob, cltv = draws["next_month_purchase_prob"].mean(0), draws["cltv"].mean(0)
    map_prob, map_cltv = map_forecasts(df)

    def covered(sample, truth):
        lo, hi = np.quantile(sample, [0.05, 0.95], axis=0)
        return float(np.mean((truth >= lo) & (truth <= hi)))

    row = {"scenario": scenario, "seed": seed,
           "cltv_total_ratio": cltv.sum() / true_cltv.sum(),
           "cltv_spearman": spearmanr(cltv, true_cltv)[0],
           "prob_mae": np.mean(np.abs(prob - true_prob)),
           "map_cltv_total_ratio": map_cltv.sum() / true_cltv.sum(),
           "map_cltv_spearman": spearmanr(map_cltv, true_cltv)[0],
           "map_prob_mae": np.mean(np.abs(map_prob - true_prob)),
           "coverage_cltv": covered(draws["cltv"], true_cltv)}
    for p in PARAMS:
        row[f"ratio_{p}"] = est.samples[p].mean() / df[p].mean()
        row[f"coverage_{p}"] = covered(est.samples[p], df[p].to_numpy())
    row.update(est.diagnostics)
    return {k: (v if isinstance(v, (str, int)) else round(float(v), 4)) for k, v in row.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", nargs="+", default=["base", "wide", "two_groups"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--customers", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--samples", type=int, default=1000)
    args = ap.parse_args()
    for scenario in args.scenarios:
        for seed in range(1, args.seeds + 1):
            start = time.time()
            row = evaluate(scenario, seed, args.customers, args.warmup, args.samples)
            row["sec"] = round(time.time() - start)
            print(json.dumps(row), flush=True)
