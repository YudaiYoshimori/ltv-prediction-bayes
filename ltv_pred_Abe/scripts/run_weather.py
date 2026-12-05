"""
Time and accuracy of the lightweight weather model on dummy data.

    python scripts/run_weather.py               # 10,000 customers, 1 year, 4 cases

Each case is appended to results/weather.jsonl. "truth" is the forecast made
with each customer's true parameters and the same future weather.
"""
import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.weather_model import DailyData, WeatherModel
from src.weather_sim import TRUE_BETA, climatology, simulate

# first day of the history, as a day of the year: the forecast starts there too
CASES = {"spring": (90, TRUE_BETA), "summer": (180, TRUE_BETA), "autumn": (270, TRUE_BETA),
         "no_weather_effect": (90, np.zeros(2))}


def evaluate(name, n, seed):
    start, beta = CASES[name]
    data, future, truth, later = simulate(n, beta=beta, seed=seed, start=start)
    ahead = climatology(future, start=start)
    row = {"case": name, "seed": seed, "customers": n, "true_beta": list(map(float, beta))}

    oracle = WeatherModel()
    oracle.theta, oracle.beta = truth["theta"], truth["beta"]
    true = oracle.forecast(data, ahead, uncertainty=False)

    models = {"weather": data, "no_weather": DailyData(data.purchases, data.weather[:, :, :0], data.region)}
    for label, used in models.items():
        t0 = time.time()
        model = WeatherModel().fit(used)
        t1 = time.time()
        out = model.forecast(used, ahead[:, :, :used.weather.shape[2]])
        t2 = time.time()
        spread = model.forecast(used, ahead[:, :, :used.weather.shape[2]], uncertainty=True)
        t3 = time.time()
        res = {"fit_sec": t1 - t0, "forecast_sec": t2 - t1, "forecast_with_uncertainty_sec": t3 - t2,
               "iterations": model.n_iter, "converged": model.converged,
               "beta": model.beta.tolist()}
        for tag, f in (("", out), ("with_uncertainty_", spread)):
            res[tag + "ltv_total_ratio"] = f["discounted_purchases"].sum() / true["discounted_purchases"].sum()
            res[tag + "p30_mae"] = np.abs(f["p_buy_30d"] - true["p_buy_30d"]).mean()
        res["purchases_28d_over_actual"] = out["purchases_28d"].sum() / later[:, :28].sum()
        res["brier_30d"] = np.mean((out["p_buy_30d"] - later[:, :30].any(axis=1)) ** 2)
        row[label] = res
    row["truth_brier_30d"] = np.mean((true["p_buy_30d"] - later[:, :30].any(axis=1)) ** 2)
    row["truth_purchases_28d_over_actual"] = true["purchases_28d"].sum() / later[:, :28].sum()
    row["peak_memory_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6   # Linux: KB
    return row


def rounded(v):
    if isinstance(v, dict):
        return {k: rounded(x) for k, x in v.items()}
    if isinstance(v, list):
        return [rounded(x) for x in v]
    if isinstance(v, (float, np.floating)):
        return round(float(v), 4)
    return v


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", default=list(CASES))
    ap.add_argument("--customers", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    path = Path(__file__).resolve().parents[1] / "results" / "weather.jsonl"
    for name in args.cases:
        line = json.dumps(rounded(evaluate(name, args.customers, args.seed)))
        print(line, flush=True)
        with path.open("a") as f:
            f.write(line + "\n")
