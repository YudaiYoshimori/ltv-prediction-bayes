# src/simulator.py
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional

EPS = 1e-12

class AbeSimulator:
    """
    Simulator for Abe-like purchase process consistent with:
      - f(t) = -a + b * t + k * z_t  (z_t is playtime feature at time t)
      - p(t) = sigmoid(f(t))
      - survival S(t|mu) = exp(-mu * t) -> churn time ~ Exponential(mu)

    Changes in this version:
      - generate playtime BEFORE a purchase and AFTER a purchase separately
      - ensure intervals and playtimes (per-interval features) have the same length:
          playtimes_for_intervals = post_purchase_playtimes[:-1]
        i.e., the post-purchase playtime at purchase i is used as the feature
        for the subsequent inter-purchase interval i -> i+1.
    """

    def __init__(self, rng: Optional[np.random.Generator] = None):
        self.rng = rng if rng is not None else np.random.default_rng()

    @staticmethod
    def _sigmoid(x):
        x = np.asarray(x)
        # numerically stable sigmoid
        pos = x >= 0
        out = np.empty_like(x, dtype=float)
        out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
        exp_x = np.exp(x[~pos])
        out[~pos] = exp_x / (1.0 + exp_x)
        return out

    def simulate_one_user(self,
                          user_id: int,
                          true_params: Dict[str, float],
                          observation_window: int = 365,
                          base_playtime: float = 0.5,
                          playtime_decay: float = 0.98,
                          post_purchase_boost: float = 1.2,
                          exp_log_m: float = 4.0,
                          exp_omega_sq: float = 0.5,
                          min_start_day: int = 0) -> Dict[str, Any]:
        """
        Simulate a single user's purchase history and features.

        Changes summary:
         - At each day we compute playtime_feature (time-varying).
         - If a purchase occurs, we record:
             * pre_purchase_playtime (feature at decision time)
             * post_purchase_playtime = pre_purchase_playtime * post_purchase_boost
         - The playtime used for each interval (tau_i = t_{i+1}-t_i) is the
           post_purchase_playtime of the starting purchase (i).
           => Therefore len(intervals) == len(playtimes_for_intervals)
        """

        a = float(true_params["a"])
        b = float(true_params["b"])
        k = float(true_params["k"])
        mu = float(true_params["mu"])

        # churn / exit time (Exponential with rate mu)
        if mu <= 0:
            churn_time = np.inf
        else:
            churn_time = self.rng.exponential(1.0 / mu)

        purchase_days: List[int] = []
        pre_playtimes: List[float] = []
        post_playtimes: List[float] = []
        expenditures: List[float] = []

        last_purchase_day: Optional[int] = None
        days_since_last_purchase = 0

        for day in range(min_start_day, min_start_day + observation_window):
            t = day - min_start_day  # normalized time since observation start
            if t >= churn_time:
                break

            # playtime at this day (before a possible purchase)
            playtime_pre = base_playtime * (playtime_decay ** days_since_last_purchase)

            # compute purchase intensity f(t) with time-varying playtime_pre
            f_t = -a + b * t + k * playtime_pre
            p_t = self._sigmoid(f_t)

            # Bernoulli trial
            if self.rng.random() < p_t:
                # purchase occurs
                purchase_days.append(t)
                pre_playtimes.append(float(playtime_pre))
                # post-purchase playtime (user might engage more after purchase)
                playtime_post = float(playtime_pre * post_purchase_boost)
                post_playtimes.append(playtime_post)
                # expenditure
                amt = float(np.exp(self.rng.normal(loc=exp_log_m, scale=np.sqrt(exp_omega_sq))))
                expenditures.append(amt)
                # reset counter
                days_since_last_purchase = 0
                last_purchase_day = t
            else:
                days_since_last_purchase += 1

        # observation summary
        if last_purchase_day is None:
            # no purchases observed
            recency = float(observation_window)
            T = float(observation_window)
            intervals = []
            # playtimes_for_intervals must align with intervals: both empty
            playtimes_for_intervals: List[float] = []
            # playtime_last: decay from last state (no purchase) -> use base decayed by recency
            playtime_last = float(base_playtime * (playtime_decay ** recency))
        else:
            recency = float((min_start_day + observation_window - 1) - (min_start_day + last_purchase_day))
            T = float((min_start_day + observation_window - 1) - min_start_day)
            # compute intervals: differences between consecutive purchase days
            if len(purchase_days) >= 2:
                intervals = [int(j - i) for i, j in zip(purchase_days[:-1], purchase_days[1:])]
            else:
                intervals = []  # only one purchase => no intervals

            # playtimes mapping: use post_playtimes of purchase i as feature for interval i->i+1
            # post_playtimes length == number of purchases
            # thus for intervals we take post_playtimes[:-1]
            if len(post_playtimes) >= 2:
                playtimes_for_intervals = post_playtimes[:-1]
            else:
                playtimes_for_intervals = []

            # playtime_last is decay of the last post_purchase playtime across recency
            last_post = post_playtimes[-1] if len(post_playtimes) > 0 else base_playtime * (playtime_decay ** recency)
            playtime_last = float(last_post * (playtime_decay ** recency))

        return {
            "user_id": int(user_id),
            "intervals": intervals,
            "playtimes": playtimes_for_intervals,
            "playtime_last": float(playtime_last),
            "recency": float(recency),
            "T": float(T),
            "expenditures": expenditures,
            "true_params": {"a": a, "b": b, "k": k, "mu": mu},
            "purchase_days": purchase_days,
            # keep detailed playtime traces useful for debugging:
            "pre_playtimes_all": pre_playtimes,
            "post_playtimes_all": post_playtimes
        }

    def simulate_population(self,
                            n_users: int,
                            true_param_generator: Optional[callable] = None,
                            observation_window: int = 365,
                            base_playtime_scale: float = 0.5,
                            playtime_decay: float = 0.98,
                            post_purchase_boost: float = 1.2,
                            exp_log_m: float = 4.0,
                            exp_omega_sq: float = 0.5) -> pd.DataFrame:
        """
        Simulate a population of users. Returns DataFrame where each row is a user's feature dict.
        """

        rows = []
        for i in range(n_users):
            if true_param_generator is None:
                base = {"a": 0.8, "b": 0.02, "k": 0.5, "mu": 0.06}
                delta = self.rng.normal(scale=[0.1, 0.005, 0.1, 0.01])
                tp = {k: float(base[k] + delta[idx]) for idx, k in enumerate(["a", "b", "k", "mu"])}
                tp["mu"] = max(1e-4, tp["mu"])
            else:
                tp = true_param_generator(i)

            r = self.simulate_one_user(
                user_id=i,
                true_params=tp,
                observation_window=observation_window,
                base_playtime=base_playtime_scale,
                playtime_decay=playtime_decay,
                post_purchase_boost=post_purchase_boost,
                exp_log_m=exp_log_m,
                exp_omega_sq=exp_omega_sq
            )
            rows.append(r)

        # flatten for DataFrame
        df_rows = []
        for r in rows:
            df_rows.append({
                "user_id": r["user_id"],
                "intervals": r["intervals"],
                "playtimes": r["playtimes"],  # aligned with intervals
                "playtime_last": r["playtime_last"],
                "recency": r["recency"],
                "T": r["T"],
                "expenditures": r["expenditures"],
                "true_a": r["true_params"]["a"],
                "true_b": r["true_params"]["b"],
                "true_k": r["true_params"]["k"],
                "true_mu": r["true_params"]["mu"],
                "purchase_days": r["purchase_days"],
                "pre_playtimes_all": r["pre_playtimes_all"],
                "post_playtimes_all": r["post_playtimes_all"]
            })
        return pd.DataFrame(df_rows)
