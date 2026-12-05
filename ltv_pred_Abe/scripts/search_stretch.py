"""
Search for profitable "buy more than usual" offers (true expected profit in the simulator).

    python scripts/search_stretch.py

Runs the same grid on three populations (seeds 1-3) so that only conditions that hold
in all of them are picked. No model fit is needed.
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.beverage_sim import (MARGIN, Population, simulate_history, simulate_stretch,
                              usual_count)

REWARDS, WINDOWS, EXTRAS = [20, 30, 50, 80], [7, 14], [1, 2, 3]
RESPONSES, PULLS = [0.0, 0.5, 1.0], [0.5, 1.0]
BINS = [-0.1, 0.0, 1.0, 2.0, 4.0, np.inf]          # usual purchases per window
LABELS = ["0", "0-1", "1-2", "2-4", "4+"]


def run(seed, reps=100, n=6000):
    pop = Population(n, seed=seed)
    history, state = simulate_history(pop, seed=seed + 100)
    rows = []
    for window in WINDOWS:
        usual = usual_count(history, window)
        group = pd.cut(usual, BINS, labels=LABELS)
        zero = np.zeros(pop.n)
        # no offer: threshold that can never be reached (same random numbers)
        base_count, _ = simulate_stretch(pop, state, zero + 10_000, 0, window, reps=reps, seed=7)
        for reward, extra, response, pull in itertools.product(REWARDS, EXTRAS, RESPONSES, PULLS):
            threshold = np.floor(usual) + extra
            count, cost = simulate_stretch(pop, state, threshold, reward, window, response=response,
                                           pull_forward=pull, extra=extra, reps=reps, seed=7)
            gain = (MARGIN * (count - base_count) - cost).mean(0)
            row = dict(seed=seed, window=window, reward=reward, extra=extra, response=response,
                       pull=pull, gain_all=gain.mean(), cost_all=cost.mean())
            for g in LABELS:
                mask = np.asarray(group == g)
                row[f"gain_{g}"] = gain[mask].mean() if mask.any() else 0.0
                row[f"share_{g}"] = mask.mean()
            rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    res = pd.concat([run(s) for s in (1, 2, 3)], ignore_index=True)
    path = Path(__file__).resolve().parents[1] / "results" / "stretch_search.csv"
    res.round(4).to_csv(path, index=False)
