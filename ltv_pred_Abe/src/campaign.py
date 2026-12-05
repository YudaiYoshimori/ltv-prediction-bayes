"""
Which campaign to give to whom.

1. Describe each customer with the hierarchical model (state and baseline forecast).
2. Estimate the effect of each campaign per state from a randomized pilot.
3. Give a customer the campaign with the largest expected incremental profit,
   only if it is positive by more than two standard errors, within the budget.
"""
import numpy as np
import pandas as pd

from .beverage_sim import ACTIONS, MARGIN, MEASURE_DAYS, CAMPAIGN_DAYS, usual_count
from .cltv_predictor import CLTVPredictor

STATES = ["frequent", "occasional", "slowing", "lapsing", "likely_gone"]


def score_customers(df: pd.DataFrame, samples: dict) -> pd.DataFrame:
    """Posterior-mean parameters -> alive probability, forecasts and state."""
    c = CLTVPredictor(trapz_n=64, step_days=0.5)
    means = {p: samples[p].mean(axis=0) for p in ("a", "b", "k", "mu")}
    rows = []
    for i, u in enumerate(df.itertuples()):
        params = [means[p][i] for p in ("a", "b", "k", "mu")]
        z, r = u.playtime_last, u.recency
        alive = c.probability_alive(params, z, r)
        n7 = c.expected_purchases_horizon(params, z, r, horizon_days=CAMPAIGN_DAYS)
        n28 = c.expected_purchases_horizon(params, z, r, horizon_days=MEASURE_DAYS)
        ltv = MARGIN * CLTVPredictor(trapz_n=64, step_days=1.0).expected_purchases_horizon(
            params, z, r, horizon_days=365, discount_rate=0.15)
        usual = (params[0] - params[2] * z) / params[1]
        if alive < 0.2:
            state = "likely_gone"
        elif alive < 0.7:
            state = "lapsing"
        elif r > 1.5 * usual:
            state = "slowing"
        else:
            state = "frequent" if n7 >= 1.0 else "occasional"
        rows.append((u.user_id, alive, n7, n28, ltv, state))
    return pd.DataFrame(rows, columns=["user_id", "p_alive", "n7", "n28", "ltv", "state"])


def estimate_effects(scores: pd.DataFrame, arm, purchases, cost) -> pd.DataFrame:
    """
    Incremental 28-day profit per state and campaign from a randomized pilot.
    The model forecast is subtracted from each outcome to reduce noise; because
    arms are random, this does not bias the difference between arms.
    """
    d = scores[["state"]].copy()
    d["arm"] = np.asarray(arm)
    d["adjusted"] = MARGIN * (np.asarray(purchases) - scores["n28"].to_numpy()) - np.asarray(cost)
    d["cost"] = np.asarray(cost)
    rows = []
    for state, group in d.groupby("state"):
        control = group[group.arm == "none"]["adjusted"]
        for action in ACTIONS[1:]:
            treated = group[group.arm == action]
            if len(control) < 20 or len(treated) < 20:
                continue
            effect = treated["adjusted"].mean() - control.mean()
            se = np.sqrt(treated["adjusted"].var() / len(treated) + control.var() / len(control))
            rows.append((state, action, effect, se, treated["cost"].mean(), len(treated)))
    return pd.DataFrame(rows, columns=["state", "action", "effect", "se", "cost", "n"])


def assign(scores: pd.DataFrame, effects: pd.DataFrame, budget_per_customer: float = np.inf,
           z: float = 2.0) -> np.ndarray:
    """One action per customer. budget_per_customer is the average expected reward cost."""
    good = effects[effects.effect - z * effects.se > 0]
    best = good.sort_values("effect", ascending=False).drop_duplicates("state").set_index("state")
    actions = np.array(["none"] * len(scores), dtype=object)
    remaining = budget_per_customer * len(scores)
    # spend first where a yen of reward earns the most
    order = best.assign(roi=best.effect / best.cost.clip(lower=1e-9)).sort_values("roi", ascending=False)
    for state, row in order.iterrows():
        for i in np.flatnonzero(scores.state.to_numpy() == state):
            if row.cost > remaining:
                break
            actions[i] = row.action
            remaining -= row.cost
    return actions


# The "buy more than usual" offer that was profitable in scripts/search_stretch.py.
# A candidate for a real experiment, not a proven rule.
STRETCH_OFFER = {"window": 14, "reward": 50, "extra": 3}


def stretch_targets(history: pd.DataFrame):
    """
    Returns (eligible, threshold). Eligible: light buyers who still buy, i.e. more
    than 0 and at most 2 purchases per 14 days over the last 56 days.
    """
    usual = usual_count(history, STRETCH_OFFER["window"])
    eligible = (usual > 0) & (usual <= 2)
    return eligible, np.floor(usual) + STRETCH_OFFER["extra"]
