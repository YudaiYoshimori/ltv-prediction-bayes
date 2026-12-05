"""
Check the recommended offer: sensitivity to the assumptions, and how large a
randomized experiment must be to detect its profit.

    python scripts/check_stretch.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.beverage_sim import MARGIN, Population, simulate_history, simulate_stretch, usual_count
from src.campaign import STRETCH_OFFER, stretch_targets

SEEDS, REPS = [2, 3, 4], 200


def gains(pop, history, state, response=1.0, pull=0.5, difficulty=1.0, extra=None, reps=REPS):
    """Per eligible customer: outcomes without and with the offer, (reps, n_eligible)."""
    eligible, threshold = stretch_targets(history)
    window, reward = STRETCH_OFFER["window"], STRETCH_OFFER["reward"]
    if extra is None:
        extra = STRETCH_OFFER["extra"]
    threshold = threshold - STRETCH_OFFER["extra"] + extra
    c0, _ = simulate_stretch(pop, state, np.full(pop.n, 10_000), 0, window, reps=reps, seed=7)
    c1, s1 = simulate_stretch(pop, state, threshold, reward, window, response=response,
                              pull_forward=pull, extra=extra, difficulty=difficulty, reps=reps, seed=7)
    return (MARGIN * c0)[:, eligible], (MARGIN * c1 - s1)[:, eligible], eligible


if __name__ == "__main__":
    worlds = {}
    for seed in SEEDS:
        pop = Population(6000, seed=seed)
        worlds[seed] = (pop, *simulate_history(pop, seed=seed + 100))

    out = {"offer": STRETCH_OFFER, "sensitivity": [], "power": []}
    for response in (0.5, 1.0):
        for pull in (0.5, 1.0):
            for difficulty in (1.0, 1.5, 2.0):
                for extra in (2, 3, 4):
                    values, shares = [], []
                    for w in worlds.values():
                        y0, y1, eligible = gains(*w, response, pull, difficulty, extra, reps=100)
                        values.append(float((y1 - y0).mean()))
                        shares.append(float(eligible.mean()))
                    out["sensitivity"].append(dict(response=response, pull=pull, difficulty=difficulty,
                                                   extra=extra, gain_min=min(values), gain_max=max(values),
                                                   eligible_share=float(np.mean(shares))))

    # power: noise of one customer's outcome after regression on pre-period behaviour
    pop, history, state = worlds[SEEDS[0]]
    for response, pull in ((1.0, 0.5), (0.5, 0.5)):
        y0, y1, eligible = gains(pop, history, state, response, pull)
        X = np.column_stack([np.ones(eligible.sum()), usual_count(history, 14)[eligible],
                             history["recency"].to_numpy()[eligible]])
        beta = np.linalg.lstsq(X, y0.mean(0), rcond=None)[0]
        r0, r1 = (y0 - X @ beta).ravel(), (y1 - X @ beta).ravel()
        effect = float((y1 - y0).mean())
        rng = np.random.default_rng(0)
        for n in (1_000, 10_000, 50_000, 100_000):      # eligible customers per arm
            found = []
            for _ in range(400):
                a, b = rng.choice(r1, n), rng.choice(r0, n)
                found.append(a.mean() - b.mean() > 2 * np.sqrt(a.var() / n + b.var() / n))
            out["power"].append(dict(response=response, pull=pull, effect=effect,
                                     noise_sd=float(r0.std()), per_arm=n,
                                     detected=float(np.mean(found))))
    path = Path(__file__).resolve().parents[1] / "results" / "stretch_check.json"
    path.write_text(json.dumps(out, indent=1))
    for key in ("sensitivity", "power"):
        for row in out[key]:
            print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()})
