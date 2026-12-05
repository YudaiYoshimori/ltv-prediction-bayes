"""
Compare campaign policies on dummy beverage-app data.

    python scripts/run_campaign.py --seed 1

One model fit per seed; every response scenario reuses it. Policies are learned
on pilot customers and evaluated on other customers, using the simulator's true
expected profit (many repetitions).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.beverage_sim import (ACTIONS, MARGIN, SCENARIOS, Population, simulate_campaign,
                              simulate_history)
from src.campaign import assign, estimate_effects, score_customers
from src.hierarchical import HierarchicalEstimator

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--customers", type=int, default=6000)
    ap.add_argument("--pilot", type=int, default=4000)
    ap.add_argument("--fit-customers", type=int, default=500, help="used to learn the population")
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--samples", type=int, default=500)
    ap.add_argument("--pilot-draws", type=int, default=50, help="random pilots per scenario")
    args = ap.parse_args()

    pop = Population(args.customers, seed=args.seed)
    history, state = simulate_history(pop, seed=args.seed + 100)
    sample = history.sample(args.fit_customers, random_state=args.seed)
    est = HierarchicalEstimator(args.warmup, args.samples, seed=args.seed).fit(sample)
    scores = score_customers(history, est.score(history))
    pilot = np.arange(args.customers) < args.pilot
    target = ~pilot

    base, _ = simulate_campaign(pop, state, "none", "no_response", reps=200, seed=7)
    out = {"seed": args.seed, "diagnostics": est.diagnostics,
           "purchases_28d_predicted_over_true": float(scores.n28[target].sum() / base.mean(0)[target].sum()),
           "state_share": scores.state[target].value_counts(normalize=True).round(3).to_dict(),
           "scenarios": {}}

    for scenario in SCENARIOS:
        # true expected profit of every action for every customer
        value, spend = {}, {}
        for action in ACTIONS:
            count, cost = simulate_campaign(pop, state, action, scenario, reps=200, seed=7)
            value[action] = (MARGIN * count - cost).mean(0)
            spend[action] = cost.mean(0)
        one = {a: simulate_campaign(pop, state, a, scenario, reps=1, seed=11) for a in ACTIONS}

        def evaluate(actions):
            idx = np.flatnonzero(target)
            gain = np.mean([value[a][i] - value["none"][i] for a, i in zip(actions, idx)])
            cost = np.mean([spend[a][i] for a, i in zip(actions, idx)])
            return float(gain), float(cost), float(np.mean(actions != "none"))

        n_target = int(target.sum())
        ltv = scores.ltv[target].to_numpy()
        policies = {
            "all_coupon30": np.array(["coupon30"] * n_target, dtype=object),
            "all_coupon50": np.array(["coupon50"] * n_target, dtype=object),
            "ltv_top30_coupon30": np.where(ltv >= np.quantile(ltv, 0.7), "coupon30", "none").astype(object),
        }
        results = {name: evaluate(a) for name, a in policies.items()}

        for name, budget in [("proposed", np.inf), ("proposed_budget5", 5.0)]:
            runs, chosen = [], {}
            for draw in range(args.pilot_draws):
                rng = np.random.default_rng(1000 + draw)
                arm = rng.choice(ACTIONS, args.pilot)
                purchases = np.array([one[a][0][0, i] for i, a in enumerate(arm)])
                cost = np.array([one[a][1][0, i] for i, a in enumerate(arm)])
                # fresh outcome noise for every pilot draw
                if draw:
                    for a in ACTIONS:
                        c, s = simulate_campaign(pop, state, a, scenario, reps=1, seed=2000 + draw)
                        sel = np.flatnonzero(arm == a)
                        purchases[sel], cost[sel] = c[0, sel], s[0, sel]
                effects = estimate_effects(scores[pilot], arm, purchases, cost)
                actions = assign(scores[target].reset_index(drop=True), effects, budget)
                runs.append(evaluate(actions))
                for s, a in zip(scores.state[target], actions):
                    chosen.setdefault(s, {}).setdefault(a, 0)
                    chosen[s][a] += 1
            runs = np.array(runs)
            results[name] = tuple(float(v) for v in runs.mean(0))
            results[name + "_gain_p10"] = float(np.quantile(runs[:, 0], 0.1))
            results[name + "_loss_rate"] = float(np.mean(runs[:, 0] < -1e-9))
            if name == "proposed":
                results["chosen"] = {s: {a: round(v / sum(c.values()), 2) for a, v in c.items()}
                                     for s, c in chosen.items()}
        idx = np.flatnonzero(target)
        stacked = np.stack([value[a][idx] - value["none"][idx] for a in ACTIONS])
        results["upper_bound"] = float(stacked.max(0).mean())
        out["scenarios"][scenario] = results

    path = Path(__file__).resolve().parents[1] / "results" / f"campaign_seed{args.seed}.json"
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out))
