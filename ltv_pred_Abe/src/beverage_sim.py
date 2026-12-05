"""
Dummy data for a beverage maker's own app (daily steps, at most one purchase a day).

Same structure as AbeModel, plus things the model does NOT know about:
seasonality, customer-specific response to campaigns, and purchase acceleration.
All numbers are assumptions for illustration, not measurements.
"""
import numpy as np
import pandas as pd

PRICE, MARGIN = 150, 60          # yen per bottle
CAMPAIGN_DAYS, MEASURE_DAYS = 7, 28
ACTIONS = ["none", "coupon30", "coupon50", "bundle"]
REWARD = {"none": 0, "coupon30": 30, "coupon50": 50, "bundle": 50}
SCENARIOS = ["lapsing_respond", "uniform", "no_response", "no_pull_forward"]
SEASON_AMPLITUDE, PULL_FORWARD = 0.3, 0.5


def season(day):
    return SEASON_AMPLITUDE * np.sin(2 * np.pi * day / 365.0)


class Population:
    def __init__(self, n: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.n = n
        interval = np.exp(rng.normal(np.log(7.0), 0.5, n))     # typical days between purchases
        self.b = 3.0 / interval
        self.a = rng.normal(3.0, 0.3, n)
        self.k = rng.normal(0.5, 0.1, n)                       # effect of app engagement z
        self.mu = rng.gamma(2.0, 0.0015, n)                    # churn rate per day
        self.interval = self.a / self.b
        # latent campaign response (never shown to the estimator or the policy)
        self.responder = rng.random(n) < 0.6
        self.strength = rng.gamma(2.0, 0.6, n)

    def boost(self, action: str, scenario: str):
        """Increase of the purchase logit while the campaign is open."""
        if action == "none" or scenario == "no_response":
            return np.zeros(self.n)
        base = self.responder * self.strength
        if action == "bundle":      # "buy 2, get a reward" appeals to frequent buyers
            return base * np.clip(7.0 / self.interval, 0.3, 2.0)
        if scenario in ("lapsing_respond", "no_pull_forward"):
            base = base * np.clip(self.interval / 7.0, 0.3, 3.0)
        return base * {"coupon30": 1.0, "coupon50": 1.6}[action]


def _step(pop, rng, day, since, z, alive, extra):
    """One day. Returns the boolean vector of purchases; updates alive in place."""
    alive &= rng.random(alive.shape) >= -np.expm1(-pop.mu)
    s = since + 1
    shift = pop.a - pop.k * z - season(day) - extra  # positive extra: buys sooner
    surv = lambda t: 1.0 / (1.0 + np.exp(np.clip(pop.b * t - shift, -50, 50)))
    before = np.where(s <= 1, 1.0, surv(s - 0.5))
    hazard = 1.0 - surv(s + 0.5) / np.maximum(before, 1e-300)
    return alive & (rng.random(alive.shape) < hazard)


def simulate_history(pop: Population, days: int = 180, seed: int = 1):
    """Everyone buys on day 0. Returns (estimator input, hidden state at the cutoff)."""
    rng = np.random.default_rng(seed)
    alive = np.ones(pop.n, dtype=bool)
    since = np.zeros(pop.n)
    z = rng.random(pop.n)
    intervals, playtimes = [[] for _ in range(pop.n)], [[] for _ in range(pop.n)]
    price = lambda: float(rng.choice([130, PRICE, 180]))  # product mix
    amounts = [[price()] for _ in range(pop.n)]
    for day in range(1, days + 1):
        buy = _step(pop, rng, day, since, z, alive, 0.0)
        for i in np.flatnonzero(buy):
            intervals[i].append(float(since[i] + 1))
            playtimes[i].append(float(z[i]))
            amounts[i].append(price())
        z = np.where(buy, rng.random(pop.n), z)
        since = np.where(buy, 0, since + 1)
    df = pd.DataFrame({"user_id": np.arange(pop.n), "intervals": intervals, "playtimes": playtimes,
                       "playtime_last": z, "recency": since.astype(float), "T": float(days),
                       "expenditures": amounts})
    return df, {"alive": alive, "since": since, "z": z, "day": days}


def simulate_campaign(pop: Population, state, action: str, scenario: str, reps: int = 1, seed: int = 2):
    """
    Run MEASURE_DAYS after the cutoff with one action for everyone.
    Returns (purchases, reward cost), arrays of shape (reps, n_customers).
    The same seed gives common random numbers across actions.
    """
    rng = np.random.default_rng(seed)
    shape = (reps, pop.n)
    alive = np.broadcast_to(state["alive"], shape).copy()
    since = np.broadcast_to(state["since"], shape).copy()
    z = np.broadcast_to(state["z"], shape).copy()
    count, cost = np.zeros(shape), np.zeros(shape)
    used = np.zeros(shape, dtype=bool)
    delay = np.zeros(shape)          # slows the interval after a rewarded purchase
    boost = pop.boost(action, scenario)
    needed = 2 if action == "bundle" else 1
    pull = 0.0 if scenario == "no_pull_forward" else PULL_FORWARD
    for t in range(1, MEASURE_DAYS + 1):
        open_ = (t <= CAMPAIGN_DAYS) & ~used & (action != "none")
        buy = _step(pop, rng, state["day"] + t, since, z, alive, np.where(open_, boost, 0.0) - delay)
        count += buy
        rewarded = buy & open_ & (count >= needed)
        cost += rewarded * REWARD[action]
        used |= rewarded
        new_z = rng.random(shape)
        z = np.where(buy, new_z, z)
        delay = np.where(buy, np.where(rewarded, np.minimum(boost, pull), 0.0), delay)  # payback only if accelerated
        since = np.where(buy, 0, since + 1)
    return count, cost


# ---- "buy more than usual, get a reward" ------------------------------------
def usual_count(history: pd.DataFrame, window: int, lookback: int = 56):
    """Purchases per `window` days over the last `lookback` days (observable by the app)."""
    T = history["T"].to_numpy()
    counts = [np.sum(np.cumsum(iv) > t - lookback) for iv, t in zip(history["intervals"], T)]
    return np.asarray(counts, dtype=float) * window / lookback


def simulate_stretch(pop: Population, state, threshold, reward: float, window: int,
                     response: float = 1.0, pull_forward: float = PULL_FORWARD,
                     extra: int = 1, difficulty: float = 1.0, reps: int = 1, seed: int = 2):
    """
    Customer i gets `reward` yen once if they buy `threshold[i]` times within `window` days.

    Assumptions: the response is the coupon30 response ("lapsing_respond"), scaled
    by min(reward / 30, 2), divided by extra**difficulty (a harder goal motivates less) and
    multiplied by `response`. It lasts until the goal is reached, and is zero once
    the goal can no longer be reached. Every accelerated purchase, rewarded or not,
    slows the following interval.
    Returns (purchases, reward cost) over MEASURE_DAYS, shape (reps, n_customers).
    """
    rng = np.random.default_rng(seed)
    shape = (reps, pop.n)
    alive = np.broadcast_to(state["alive"], shape).copy()
    since = np.broadcast_to(state["since"], shape).copy()
    z = np.broadcast_to(state["z"], shape).copy()
    count, cost, delay = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    done = np.zeros(shape, dtype=bool)
    boost = pop.boost("coupon30", "lapsing_respond") * min(reward / 30.0, 2.0) / extra ** difficulty * response
    for t in range(1, MEASURE_DAYS + 1):
        open_ = (t <= window) & ~done & (threshold - count <= window - t + 1)
        push = np.where(open_, boost, 0.0)
        buy = _step(pop, rng, state["day"] + t, since, z, alive, push - delay)
        count += buy
        achieved = buy & open_ & (count >= threshold)
        cost += achieved * reward
        done |= achieved
        new_z = rng.random(shape)
        z = np.where(buy, new_z, z)
        delay = np.where(buy, np.minimum(push, pull_forward), delay)
        since = np.where(buy, 0, since + 1)
    return count, cost
