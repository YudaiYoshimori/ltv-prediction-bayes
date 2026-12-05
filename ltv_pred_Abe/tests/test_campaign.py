import numpy as np
import pandas as pd

from src.beverage_sim import Population, simulate_campaign, simulate_history, simulate_stretch
from src.campaign import assign, stretch_targets


def test_campaigns_increase_purchases_only_when_customers_respond():
    pop = Population(500, seed=0)
    _, state = simulate_history(pop)
    base, base_cost = simulate_campaign(pop, state, "none", "uniform", reps=100)
    coupon, cost = simulate_campaign(pop, state, "coupon50", "no_pull_forward", reps=100)
    pulled, _ = simulate_campaign(pop, state, "coupon50", "uniform", reps=100)
    ignored, _ = simulate_campaign(pop, state, "coupon50", "no_response", reps=100)
    assert base_cost.sum() == 0 and cost.sum() > 0
    assert coupon.mean() > base.mean() * 1.01
    assert pulled.mean() < coupon.mean()  # acceleration is partly paid back later
    assert abs(ignored.mean() / base.mean() - 1) < 0.01


def test_assign_requires_clear_gain_and_respects_budget():
    scores = pd.DataFrame({"state": ["occasional"] * 10 + ["frequent"] * 10})
    effects = pd.DataFrame({"state": ["occasional", "frequent"], "action": ["coupon30", "coupon30"],
                            "effect": [10.0, 1.0], "se": [1.0, 1.0], "cost": [5.0, 5.0]})
    actions = assign(scores, effects)
    assert (actions[:10] == "coupon30").all() and (actions[10:] == "none").all()
    assert np.sum(assign(scores, effects, budget_per_customer=1.0) != "none") == 4


def test_stretch_offer_pays_only_for_reaching_the_goal():
    pop = Population(500, seed=0)
    history, state = simulate_history(pop)
    eligible, threshold = stretch_targets(history)
    assert eligible.any() and (threshold[eligible] >= 3).all()
    never = np.full(pop.n, 10_000)
    base, base_cost = simulate_stretch(pop, state, never, 0, 14, reps=50)
    ignored, cost = simulate_stretch(pop, state, threshold, 50, 14, response=0.0, extra=3, reps=50)
    assert base_cost.sum() == 0
    np.testing.assert_array_equal(base, ignored)   # no response: same purchases
    assert set(np.unique(cost)) <= {0.0, 50.0} and (cost[ignored < threshold] == 0).all()
